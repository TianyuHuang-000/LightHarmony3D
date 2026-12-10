#!/usr/bin/env python
"""Insertion renders on the LightBench test points: one bpy session per scene (insertion.eval_session) with the reconstructed
2DGS scene mesh under the ray-decoupled light-path shader, the HDR environment map of the insertion point as the world, Cycles;
every test point, view and env-map variant.  The object rests on the original surface; each point has three views
(P["cameras"], img_name <point>_vK).

What differs from a plain EvalPassSession run:
  * the env-map changes per test point (one probe per point) -> the world texture is swapped, the mesh is loaded once per scene;
  * one object group per point (bpy_scene.add_object: exactly the placement of the ground-truth renders);
  * display transform Standard (the benchmark's photographs), not AgX.  Env-maps are in the panorama scale (display-linear =
    radiance x 2^EV), so exposure stays 0.
Passes per point, view and variant (names follow eval_session):  R0 (mesh only), R1 (mesh + object), O (object alone, transparent
film); occlusion mask M once per point and view.  Output (render = --pred-dir, default "render"):
  paths.render_root(scene, render)/<variant>/<point>/<vK>/{R0, R1, O}.{exr,png}
  paths.render_root(scene, render)/_mask/<point>/<vK>/M{.png,_alpha.png}
Variants: gt_env = the ground-truth env-map at the insertion position in the panorama scale (envmap_b1scale.exr = envmap.exr x 2^EV;
an upper bound: the true light at the insertion position through the same chain); any other name = paths.envmap(scene, point, name).
Shadow / occlusion mesh: paths.scene_mesh(scene).
Usage: python -m lightharmony3d.insertion.session --scene s1_bedroom [--variants calibrated gt_env] [--points n00] [--samples 64] [--force]
Rendering ablations (off by default; the default call is unchanged): --ablation catcher | opaque.
catcher = one pass SC with the mesh as a Cycles shadow catcher + the object (composited directly: bg (1 - a) + SC a);
opaque = the mesh keeps its plain vertex-colour material (blocks the env light) and O is rendered with the mesh as a holdout.  Output
<render>/<variant>__<ablation>/<point>/<vK>/; the occlusion mask of the full model is shared (not re-rendered)."""
import argparse, logging, os, time
from pathlib import Path

import numpy as np

from lightharmony3d import paths
from lightharmony3d.insertion.eval_session import EvalPassSession
from lightharmony3d.common import read_exr, testpoints, write_exr

logger = logging.getLogger("lb_session")
CFG = {"pred": "render", "views": None}                              # --pred-dir / --views


def env_path(scene, P, variant):
    if variant == "gt_env":
        # the dataset ships envmap_b1scale.exr; if it is missing, derive it once into the work folder of the point
        dst = f"{paths.gt_point_dir(scene, P['name'])}/envmap_b1scale.exr"
        if not os.path.exists(dst):
            dst = f"{paths.point_dir(scene, P['name'])}/envmap_b1scale.exr"
            if not os.path.exists(dst):
                ev = testpoints(scene)["exposure_ev"]; os.makedirs(os.path.dirname(dst), exist_ok=True)
                write_exr(dst, read_exr(f"{paths.gt_point_dir(scene, P['name'])}/envmap.exr")[..., :3] * (2.0 ** ev))
        return dst
    return paths.envmap(scene, P["name"], variant)


def views(P):
    V = [(c["img_name"].split("_")[-1], c) for c in (P.get("cameras") or [P["camera"]])]
    return [(k, c) for k, c in V if not CFG["views"] or k in CFG["views"]]


class LBSession(EvalPassSession):
    def __init__(self, scene, variants, points, samples, force, o_only=False, cpu=False, ablation="none"):
        tp = testpoints(scene)
        mesh_path = paths.scene_mesh(scene)
        cfg = {"mesh_path": mesh_path, "objects": [], "cameras": [], "width": tp["points"][0]["camera"]["width"],
               "height": tp["points"][0]["camera"]["height"], "samples": samples, "mask_samples": 8, "hdr": {"hdr_path": "", "strength": 1.0},
               "output_dir": paths.render_root(scene, CFG['pred']), "write_exr": True, "view_transform": "Standard", "look": "None"}
        super().__init__(cfg)
        self.scene, self.variants, self.force, self.o_only, self.cpu, self.ablation = scene, variants, force, o_only, cpu, ablation
        self.points = [P for P in tp["points"] if not points or P["name"] in points]

    def initialize(self):
        self._ensure_bpy(); bpy = self.bpy; t0 = time.time()
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        engine = self._setup_render_engine(scene, "CYCLES")
        if self.cpu: scene.cycles.device = "CPU"                      # e.g. no usable GPU (the device fallback could pick an unsupported one)
        else: self._setup_gpu_rendering(scene, engine)
        if not self.o_only:
            before = set(bpy.data.objects)
            self._load_scene_mesh(scene, self.mesh_path, enable_shadow_catcher=False, use_sdf_shader=(self.ablation != "opaque"))
            new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
            if not new: raise RuntimeError(f"scene mesh failed to load: {self.mesh_path}")
            self._mesh_obj = new[0]
        first = next(env_path(self.scene, P, v) for P in self.points for v in self.variants if os.path.exists(env_path(self.scene, P, v)))
        self._setup_hdr_environment(scene, first, 1.0, 0.0, "Linear Rec.709", "STRAIGHT")
        self._world_hdr = scene.world
        self._env_node = next(n for n in scene.world.node_tree.nodes if n.type == "TEX_ENVIRONMENT")
        self._setup_render_settings(scene, self.width, self.height, str(self.out_dir / "_tmp.png"), self.samples, "CYCLES")
        scene.view_settings.view_transform = self.view_transform; scene.view_settings.look = self.look; scene.view_settings.exposure = 0.0
        if self.cpu: scene.cycles.device = "CPU"; scene.cycles.denoiser = "OPENIMAGEDENOISE"
        logger.info("session ready: %s, mesh %s (%.0f s), %d points x %s, device %s%s", self.scene, self._mesh_obj.name if self._mesh_obj else "-", time.time() - t0, len(self.points), self.variants,
                    scene.cycles.device, " (O passes only)" if self.o_only else "")

    def _set_env(self, path):
        bpy = self.bpy; old = self._env_node.image
        img = bpy.data.images.load(str(path)); img.colorspace_settings.name = "Linear Rec.709"; img.alpha_mode = "STRAIGHT"
        self._env_node.image = img
        if old is not None and old.users == 0: bpy.data.images.remove(old)

    def run(self):
        from lightharmony3d.insertion import bpy_scene
        self.initialize(); bpy = self.bpy; t_all = time.time(); n = 0
        last = "O.exr" if self.o_only else ("SC.exr" if self.ablation == "catcher" else ("O.exr" if self.ablation == "opaque" else "R1.exr"))
        sfx = "" if self.ablation == "none" else f"__{self.ablation}"
        for P in self.points:
            V = views(P)
            todo = [v for v in self.variants if self.force or not all((self.out_dir / (v + sfx) / P["name"] / k / last).exists() for k, _ in V)]
            need_mask = [k for k, _ in V if (self.force or not (self.out_dir / "_mask" / P["name"] / k / "M_alpha.png").exists()) and not self.o_only and self.ablation == "none"]
            if not todo and not need_mask: continue
            missing = [v for v in todo if not os.path.exists(env_path(self.scene, P, v))]
            if missing: logger.warning("%s %s: no env-map for %s -> skipped", self.scene, P["name"], missing); todo = [v for v in todo if v not in missing]
            t0 = time.time()
            new, meshes, _ = bpy_scene.add_object(P)
            self._obj_roots = [list(new)]
            for o in new: o.hide_render = True
            for v in todo:
                self._set_env(env_path(self.scene, P, v))
                for k, c in V:
                    od = self.out_dir / (v + sfx) / P["name"] / k
                    if (od / last).exists() and not self.force: continue
                    od.mkdir(parents=True, exist_ok=True); self._cam(c)
                    if self.ablation == "catcher":
                        self._set_mesh_visible(True); self._mesh_obj.is_shadow_catcher = True; self._set_group_visible(0, True)
                        try: self._pass_hdr(od / "SC"); n += 1
                        finally: self._mesh_obj.is_shadow_catcher = False; self._set_group_visible(0, False)
                        continue
                    if self.ablation == "opaque":
                        self._set_mesh_visible(True); self._pass_hdr(od / "R0"); self._set_group_visible(0, True); self._pass_hdr(od / "R1")
                        self._mesh_obj.is_holdout = True
                        try: self._pass_hdr(od / "O"); n += 3
                        finally: self._mesh_obj.is_holdout = False; self._set_group_visible(0, False)
                        continue
                    if not self.o_only: self._set_mesh_visible(True); self._pass_hdr(od / "R0"); n += 1
                    self._set_group_visible(0, True)
                    if not self.o_only: self._pass_hdr(od / "R1"); n += 1
                    if self._mesh_obj is not None: self._set_mesh_visible(False)
                    self._pass_hdr(od / "O"); n += 1
                    if self._mesh_obj is not None: self._set_mesh_visible(True)
                    self._set_group_visible(0, False)
            for k, c in V:
                if k not in need_mask: continue
                mdir = self.out_dir / "_mask" / P["name"] / k; mdir.mkdir(parents=True, exist_ok=True); self._cam(c)
                self._set_group_visible(0, True); self._pass_mask(mdir / "M", 0); self._set_group_visible(0, False)
            for o in new: bpy.data.objects.remove(o, do_unlink=True)
            logger.info("%s %s (%s): %s x %d views in %.0f s", self.scene, P["name"], P["object"], todo, len(V), time.time() - t0)
        (self.out_dir / "_tmp.png").unlink(missing_ok=True)
        logger.info("session finished: %s, %d HDR passes, %.0f s", self.scene, n, time.time() - t_all)

    def _cam(self, c):
        c2w = np.eye(4); c2w[:3, :3] = np.array(c["rotation"]); c2w[:3, 3] = c["position"]
        self._set_camera({"c2w": c2w, "fov_y": 2.0 * np.arctan(c["height"] / (2.0 * c["fy"]))})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True); ap.add_argument("--variants", nargs="+", default=["calibrated", "gt_env"])
    ap.add_argument("--pred-dir", default="render", help="name of the output folder under the scene's work folder (paths.render_root(scene, name))")
    ap.add_argument("--views", nargs="*", help="only these views (v0 v1 ...)")
    ap.add_argument("--points", nargs="*"); ap.add_argument("--samples", type=int, default=64); ap.add_argument("--force", action="store_true")
    ap.add_argument("--o-only", action="store_true", help="render only O (object under the env-map, no reconstructed mesh)")
    ap.add_argument("--cpu", action="store_true", help="Cycles on the CPU")
    ap.add_argument("--ablation", default="none", choices=["none", "catcher", "opaque"], help="rendering ablation: catcher = Blender shadow catcher, opaque = without the ray-decoupled shader"); a = ap.parse_args()
    CFG.update(pred=a.pred_dir, views=a.views)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    Path(paths.render_root(a.scene, a.pred_dir)).mkdir(parents=True, exist_ok=True)
    LBSession(a.scene, a.variants, a.points, a.samples, a.force, a.o_only, a.cpu, a.ablation).run()


if __name__ == "__main__":
    main()
