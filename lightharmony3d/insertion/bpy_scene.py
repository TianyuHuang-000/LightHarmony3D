"""Blender-side helpers for placing a LightBench test point in a bpy scene.

The ground-truth renders of LightBench were made with the same placement rules, so an object inserted with add_object sits
exactly where it sits in the ground truth.  A test point `P` is one entry of `points` in paths.testpoints_json(scene).
Requires the bpy module (Blender as a Python module)."""
import math

import bpy
import numpy as np
from mathutils import Matrix

from lightharmony3d import paths


def diffuse_material(name, albedo):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfDiffuse")
    b.inputs["Color"].default_value = (albedo, albedo, albedo, 1.0); b.inputs["Roughness"].default_value = 0.0
    nt.links.new(out.inputs["Surface"], b.outputs[0])
    return m


def add_panel(P, collection=None):
    """Neutral grey, purely diffuse box: length (local x, along yaw) x width x thickness, yaw about Z, bottom at panel.z_bottom.
    Square panels carry side_m only; rectangular panels carry length_m / width_m.  (The released test points have no panel:
    the object rests on the original surface.)"""
    pn = P["panel"]; t = pn["thickness_m"]; a, s = pn.get("length_m", pn["side_m"]) / 2.0, pn.get("width_m", pn["side_m"]) / 2.0
    V = [(-a, -s, 0), (a, -s, 0), (a, s, 0), (-a, s, 0), (-a, -s, t), (a, -s, t), (a, s, t), (-a, s, t)]
    F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new("lb_panel"); me.from_pydata(V, [], F); me.update()
    ob = bpy.data.objects.new("lb_panel", me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    ob.location = (pn["centre_xy"][0], pn["centre_xy"][1], pn["z_bottom"]); ob.rotation_euler = (0.0, 0.0, pn["yaw_rad"])
    me.materials.append(diffuse_material("lb_panel_grey", float(pn.get("albedo", 0.5))))
    ob.visible_shadow = True
    bpy.context.view_layer.update()
    return ob


def world_bbox(meshes):
    dg = bpy.context.evaluated_depsgraph_get(); lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for o in meshes:
        eo = o.evaluated_get(dg); me = eo.to_mesh()
        co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
        Mw = np.array(eo.matrix_world); X = co.reshape(-1, 3) @ Mw[:3, :3].T + Mw[:3, 3]
        eo.to_mesh_clear(); lo, hi = np.minimum(lo, X.min(0)), np.maximum(hi, X.max(0))
    return lo, hi


def add_object(P):
    """glb with rotation P['object_R'] (yaw x the upright rotation), then dropped so that the centre of its bounding box's
    bottom face sits on P['object_bottom_centre'] (the supporting surface).  Returns (all new objects, mesh objects, (lo, hi))."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=paths.asset(P["asset"]))
    new = [o for o in bpy.data.objects if o not in before]
    roots = [o for o in new if o.parent is None or o.parent not in new]
    M = np.eye(4); M[:3, :3] = np.array(P["object_R"])
    bpy.context.view_layer.update()
    for r in roots: r.matrix_world = Matrix(M.tolist()) @ r.matrix_world
    bpy.context.view_layer.update()
    meshes = [o for o in new if o.type == "MESH"]
    lo, hi = world_bbox(meshes)
    shift = np.array(P["object_bottom_centre"]) - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    for r in roots: r.matrix_world = Matrix.Translation(shift.tolist()) @ r.matrix_world
    bpy.context.view_layer.update()
    for o in meshes: o.visible_shadow = True
    return new, meshes, (lo + shift, hi + shift)


def set_persp_camera(cam_obj, c):
    """cameras.json entry (OpenCV camera-to-world rotation + centre, fx, width, height) -> Blender camera."""
    R = np.array(c["rotation"], float); M = np.eye(4); M[:3, :3] = R @ np.diag([1.0, -1.0, -1.0]); M[:3, 3] = c["position"]
    cam_obj.matrix_world = Matrix(M.tolist())
    cd = cam_obj.data; cd.type = "PERSP"; cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = 36.0
    cd.lens = 36.0 * float(c["fx"]) / float(c["width"]); cd.shift_x = 0.0; cd.shift_y = 0.0; cd.clip_start, cd.clip_end = 0.01, 1000.0


def set_pano_camera(cam_obj, pos):
    """Equirectangular camera in the method's panorama layout (centre column looks along +X, Z up; = the Blender world-texture layout)."""
    cd = cam_obj.data; cd.type = "PANO"; cd.panorama_type = "EQUIRECTANGULAR"; cd.clip_start, cd.clip_end = 0.01, 1000.0
    cam_obj.matrix_world = Matrix.Translation(tuple(pos)) @ Matrix.Rotation(-math.pi / 2, 4, "Z") @ Matrix.Rotation(math.pi / 2, 4, "X")


def select_gpu(prefer=("OPTIX", "CUDA")):
    pr = bpy.context.preferences.addons["cycles"].preferences
    for t in prefer:
        try:
            pr.compute_device_type = t; pr.get_devices()
            if any(d.type == t for d in pr.devices):
                for d in pr.devices: d.use = d.type == t
                return t
        except Exception:
            pass
    return "CPU"
