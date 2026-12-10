"""
Persistent-session renderer for the insertion passes.

Building a fresh Blender scene for every (camera, pass) pair starts from
``read_factory_settings`` and re-imports the 270-450 MB scene mesh each time:
about 9 s of I/O for about 3 s of Cycles work, three times per camera.  This
module keeps ONE bpy session per scene: the mesh, all object groups and the
HDR world are loaded once; passes are switched by ``hide_render`` / holdout
flags, and the object-free receiver pass (R0) is rendered once per camera and
shared by every object group.

Output layout of EvalPassSession.run (the per-group folders also expose R0, so a
compositor can read every pass of one group from one folder):

    <out>/_scene_hdr/render_cam{j}_scene_hdr.{png,exr}          R0  (shared)
    <out>/{i}/render_cam{j}_scene_hdr.{png,exr}                  symlink -> _scene_hdr
    <out>/{i}/render_cam{j}_objects_scene_hdr.{png,exr}          R1
    <out>/{i}/render_cam{j}_object_hdr.{png,exr}                 O   (film transparent)
    <out>/{i}/render_cam{j}_object_visible_mask.png              M   (occlusion-aware mask, see _pass_mask)

PNGs carry the configured display transform; EXRs are scene-linear half float
with associated alpha, the input of the linear-space compositor
(lightharmony3d.insertion.composite.composite_v2).

CLI (run inside a subprocess so bpy stays isolated from torch):
    python -m lightharmony3d.insertion.eval_session --config session.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from lightharmony3d.insertion.blender_renderer import BlenderRenderer

logger = logging.getLogger(__name__)


class EvalPassSession(BlenderRenderer):
    """One Blender session per scene; renders R0 / R1 / O / M for every camera and object group."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        super().__init__(config=None, quiet=True)
        self.cfg = cfg
        self.mesh_path = Path(cfg["mesh_path"])
        self.objects: List[Dict] = cfg["objects"]          # one entry per group: {index, name, file_path, position, rotation, scale}
        self.cameras: List[Dict] = cfg["cameras"]          # {camera_id, c2w (opengl, 4x4), fov_y}
        self.width, self.height = int(cfg["width"]), int(cfg["height"])
        self.samples = int(cfg.get("samples", 32))
        self.mask_samples = int(cfg.get("mask_samples", 8))
        self.hdr = cfg["hdr"]                               # hdr_path, strength, rotation, colorspace, alpha_mode
        self.out_dir = Path(cfg["output_dir"])
        self.write_exr = bool(cfg.get("write_exr", True))
        self.view_transform = cfg.get("view_transform", "AgX")
        self.look = cfg.get("look", "None")
        self.groups: Optional[List[int]] = cfg.get("groups")   # subset of object indices, None = all
        self._mesh_obj = None
        self._mesh_mat = None
        self._obj_roots: List[List[Any]] = []               # per group: all imported objects (roots + leaves)
        self._obj_meshes: List[List[Any]] = []              # per group: mesh leaves
        self._cam_obj = None
        self.timings: Dict[str, float] = {}

    # ------------------------------------------------------------------ setup
    def initialize(self) -> None:
        self._ensure_bpy()
        bpy = self.bpy
        t0 = time.time()
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        engine = self._setup_render_engine(scene, "CYCLES")
        self._setup_gpu_rendering(scene, engine)

        # scene mesh with the ray-decoupled (light path) shader, no shadow catcher
        before = set(bpy.data.objects)
        self._load_scene_mesh(scene, self.mesh_path, enable_shadow_catcher=False, use_sdf_shader=True)
        new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
        if not new:
            raise RuntimeError(f"scene mesh failed to load: {self.mesh_path}")
        self._mesh_obj = new[0]
        self._mesh_mat = list(self._mesh_obj.data.materials)
        self.timings["load_mesh_s"] = time.time() - t0

        # all object groups, hidden until needed
        t0 = time.time()
        for i, obj in enumerate(self.objects):
            before = set(bpy.data.objects)
            self._load_glb_object(scene, obj, i)
            imported = [o for o in bpy.data.objects if o not in before]
            meshes = [o for o in imported if o.type == "MESH"]
            for o in imported:
                o.hide_render = True
            self._obj_roots.append(imported)
            self._obj_meshes.append(meshes)
        self.timings["load_objects_s"] = time.time() - t0

        # world + render settings (display transform from the config, AgX by default)
        self._setup_hdr_environment(scene, self.hdr.get("hdr_path", ""), float(self.hdr.get("strength", 1.0)),
                                    float(self.hdr.get("rotation", 0.0)), self.hdr.get("colorspace", "Linear Rec.709"),
                                    self.hdr.get("alpha_mode", "STRAIGHT"))
        self._world_hdr = scene.world
        self._setup_render_settings(scene, self.width, self.height, str(self.out_dir / "_tmp.png"), self.samples, "CYCLES")
        scene.view_settings.view_transform = self.view_transform
        scene.view_settings.look = self.look
        logger.info("session ready: mesh %s, %d object groups, %d cameras (%.1f s)",
                    self._mesh_obj.name, len(self.objects), len(self.cameras), sum(self.timings.values()))

    # ------------------------------------------------------------------ helpers
    def _set_camera(self, cam: Dict) -> None:
        """Create the camera once, then only update pose / FOV (OpenGL c2w -> Blender)."""
        bpy = self.bpy
        import mathutils
        scene = bpy.context.scene
        if self._cam_obj is None:
            cam_data = bpy.data.cameras.new(name="EvalCamera")
            self._cam_obj = bpy.data.objects.new("EvalCamera", cam_data)
            scene.collection.objects.link(self._cam_obj)
            scene.camera = self._cam_obj
            cam_data.sensor_fit = "VERTICAL"
            cam_data.clip_start, cam_data.clip_end = 0.01, 1000.0
        c2w = np.asarray(cam["c2w"], dtype=np.float64)
        c2w_blender = c2w @ np.diag([1.0, -1.0, -1.0, 1.0])
        self._cam_obj.matrix_world = mathutils.Matrix([[float(v) for v in row] for row in c2w_blender])
        self._cam_obj.data.angle = float(cam["fov_y"])

    def _set_group_visible(self, i: int, visible: bool) -> None:
        for o in self._obj_roots[i]:
            o.hide_render = not visible

    def _set_mesh_visible(self, visible: bool) -> None:
        self._mesh_obj.hide_render = not visible

    def _render_to(self, base: Path, exr: bool) -> None:
        """Render the current scene to <base>.png (display transform) and optionally <base>.exr (scene linear)."""
        bpy = self.bpy
        scene = bpy.context.scene
        ims = scene.render.image_settings
        if exr and self.write_exr:
            ims.file_format = "OPEN_EXR"
            ims.color_mode = "RGBA"
            ims.color_depth = "16"
            ims.exr_codec = "ZIP"
            scene.render.filepath = str(base.with_suffix(".exr"))
            bpy.ops.render.render(write_still=True)
            # display-transformed PNG from the same render result (no second render)
            img = bpy.data.images.get("Render Result")
            ims.file_format = "PNG"
            ims.color_mode = "RGBA"
            ims.color_depth = "8"
            img.save_render(filepath=str(base.with_suffix(".png")), scene=scene)
        else:
            ims.file_format = "PNG"
            ims.color_mode = "RGBA"
            ims.color_depth = "8"
            scene.render.filepath = str(base.with_suffix(".png"))
            bpy.ops.render.render(write_still=True)

    # ------------------------------------------------------------------ passes
    def _pass_hdr(self, base: Path) -> None:
        scene = self.bpy.context.scene
        scene.world = self._world_hdr
        scene.render.film_transparent = True
        scene.cycles.samples = self.samples
        scene.cycles.use_denoising = True
        scene.view_settings.view_transform = self.view_transform
        scene.view_settings.look = self.look
        self._render_to(base, exr=True)

    def _pass_mask(self, base: Path, i: int) -> None:
        """Occlusion-aware coverage WITHOUT touching any material: the scene mesh becomes a Cycles holdout
        (it cuts alpha wherever it occludes), the object is rendered normally with a transparent film, and the
        alpha channel is the anti-aliased visibility mask.  Two files:
          <base>.png        near-binary mask (white = visible; clip(10 * alpha)), the semantics of an emission-material mask
          <base>_alpha.png  raw alpha (continuous), the mask M of the linear-space compositor
        Materials are deliberately not swapped: restoring multi-material slots after a swap reordered them and broke
        every camera after the first one."""
        import cv2
        scene = self.bpy.context.scene
        prev_dither = scene.render.dither_intensity
        scene.render.dither_intensity = 0.0
        scene.render.film_transparent = True
        scene.cycles.samples = self.mask_samples
        scene.cycles.use_denoising = False
        scene.view_settings.view_transform = "Raw"
        scene.view_settings.look = "None"
        self._mesh_obj.is_holdout = True
        tmp = base.parent / f"_{base.name}_holdout"
        try:
            self._render_to(tmp, exr=False)
        finally:
            self._mesh_obj.is_holdout = False
            scene.render.dither_intensity = prev_dither
        rgba = cv2.imread(str(tmp.with_suffix(".png")), cv2.IMREAD_UNCHANGED)
        alpha = rgba[..., 3].astype(np.float32) / 255.0 if rgba.ndim == 3 and rgba.shape[2] == 4 else np.ones(rgba.shape[:2], np.float32)
        cv2.imwrite(str(base.with_suffix(".png")), (np.clip(alpha * 10.0, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
        cv2.imwrite(str(base.parent / (base.name + "_alpha.png")), (alpha * 255.0 + 0.5).astype(np.uint8))
        tmp.with_suffix(".png").unlink(missing_ok=True)

    def run(self) -> Dict[str, Any]:
        self.initialize()
        groups = self.groups if self.groups is not None else list(range(len(self.objects)))
        shared = self.out_dir / "_scene_hdr"
        shared.mkdir(parents=True, exist_ok=True)
        for i in groups:
            (self.out_dir / str(i)).mkdir(parents=True, exist_ok=True)
        n_pass, t_pass = 0, 0.0
        for cam in self.cameras:
            j = int(cam["camera_id"])
            self._set_camera(cam)
            for i in groups:
                self._set_group_visible(i, False)
            # R0: receiver without objects (shared by all groups)
            t0 = time.time()
            self._set_mesh_visible(True)
            r0 = shared / f"render_cam{j}_scene_hdr"
            self._pass_hdr(r0)
            t_pass += time.time() - t0; n_pass += 1
            for i in groups:
                run = self.out_dir / str(i)
                for ext in (".png", ".exr"):
                    link = run / f"render_cam{j}_scene_hdr{ext}"
                    if link.exists() or link.is_symlink():
                        link.unlink()
                    if r0.with_suffix(ext).exists():
                        link.symlink_to(os.path.relpath(r0.with_suffix(ext), run))
                self._set_group_visible(i, True)
                t0 = time.time()
                self._set_mesh_visible(True)
                self._pass_hdr(run / f"render_cam{j}_objects_scene_hdr")         # R1
                self._set_mesh_visible(False)
                self._pass_hdr(run / f"render_cam{j}_object_hdr")                # O
                self._set_mesh_visible(True)
                self._pass_mask(run / f"render_cam{j}_object_visible_mask", i)   # M
                t_pass += time.time() - t0; n_pass += 3
                self._set_group_visible(i, False)
            logger.info("camera %d done (%d groups)", j, len(groups))
        self.timings["render_passes_s"] = t_pass
        self.timings["n_passes"] = n_pass
        tmp = self.out_dir / "_tmp.png"
        if tmp.exists():
            tmp.unlink()
        return self.timings


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="LH3D eval pass session (one bpy session per scene)")
    ap.add_argument("--config", required=True, help="session JSON (see EvalPassSession)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    cfg = json.load(open(args.config))
    sess = EvalPassSession(cfg)
    t0 = time.time()
    timings = sess.run()
    timings["wall_s"] = time.time() - t0
    json.dump(timings, open(Path(cfg["output_dir"]) / "session_timing.json", "w"), indent=1)
    logger.info("session finished: %s", timings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
