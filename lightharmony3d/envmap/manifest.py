"""Item list (manifest) of the environment-map generation chain: one panorama per insertion point, shared by every stage.

Chain (each stage reads the manifest written here and skips items it has already done):
  complete      envmap.complete       FLUX.2 klein base 9B zero-shot completion of the probe panorama (clean redraw from noise,
                                      CFG 4, the panorama as reference image) with the anchor step: at sigma 0.36 the clean
                                      estimate is pulled back to the input's low-frequency exposure, keeping the lights
  reexpose      envmap.reexpose       re-expose the completion (18 % grey log-average, never darker, >= 2 % of pixels clipped)
                                      -> control PNG of the LoRA
  loghdr_infer  envmap.loghdr_infer   log-luminance LoRA on FLUX.2 klein base 9B through ai-toolkit (guidance 1.0) -> log panel
  merge         envmap.merge          input-anchored merge of control and log panel -> linear HDR, divided by the re-exposure
                                      scale -> paths.envmap(scene, point, variant)
"""
import json, os
import numpy as np

from lightharmony3d import paths

WORK = paths.gen_dir()                                # per-item working dirs + controls + log panels
VARIANT = "generated"

LB_POINTS = {"s1_bedroom": "n02", "s2_billiards": "n05", "s3_livingroom": "n00", "s4_courtyard": "n02", "s5_park": "n02", "s6_street": "n00"}
LB_KIND = {"s1_bedroom": "indoor", "s2_billiards": "indoor", "s3_livingroom": "indoor", "s4_courtyard": "outdoor", "s5_park": "outdoor", "s6_street": "outdoor"}


def items(variant=VARIANT, ids=None, sets=("lb6",)):
    """Item = one panorama through the chain.  Keys: id (unique; LightBench <scene>__<point>, SynCom <scene>__<object>), dataset,
    scene, point, kind (indoor|outdoor -> prompt of the completion and scene word of the LoRA), probe (dir), pano, alpha,
    gt (HDR at the same point or None), out (variant dir: <hdr_name>.exr, plus scene.exr when hdr_name == id), hdr_name
    (file stem in out; SynCom writes <object>.exr into the scene's variant dir).  Sets:
      lb6     one LightBench point per scene, the point nearest the placement centre (LB_POINTS)
      lb_all  every LightBench insertion point (the point names of each scene's testpoints.json; scenes that are not downloaded are skipped)
      syncom  the 12 SynCom cases, one panorama per object (forest = outdoor)"""
    out = []
    if "lb6" in sets or "lb_all" in sets:
        pts = {sc: [pt] for sc, pt in LB_POINTS.items()} if "lb_all" not in sets else \
              {sc: sorted(P["name"] for P in json.load(open(paths.testpoints_json(sc)))["points"]) for sc in LB_POINTS if os.path.exists(paths.testpoints_json(sc))}
        for sc, pl in pts.items():
            for pt in pl:
                pid = f"{sc}__{pt}"; probe = paths.probe_dir(sc, pt)
                out.append(dict(id=pid, dataset="lightbench", scene=sc, point=pt, kind=LB_KIND[sc], probe=probe,
                                pano=f"{probe}/panorama.png", alpha=f"{probe}/alpha.png", gt=f"{paths.gt_point_dir(sc, pt)}/envmap_b1scale.exr",
                                out=paths.envmap_dir(sc, pt, variant), hdr_name=pid))
    if "syncom" in sets:
        for S in ("room", "artwall", "attic", "forest"):
            for O in ("toy", "horse", "kettle"):
                probe = paths.syncom_probe_dir(S, O)
                out.append(dict(id=f"{S}__{O}", dataset="syncom", scene=S, point=O, kind="outdoor" if S == "forest" else "indoor", probe=probe,
                                pano=f"{probe}/panorama.png", alpha=f"{probe}/alpha.png", gt=None,
                                out=paths.syncom_envmap_dir(S, variant), hdr_name=O))
    return [it for it in out if not ids or it["id"] in ids]


def agx_linear(im01, lut):
    """SynCom panoramas and photographs are AgX display images, not sRGB (sRGB decoding underestimates bright surfaces 3-6x):
    invert the shared per-channel tone LUT (paths.syncom_tone_lut()) -> the scene-linear units the renderer works in"""
    hdr = np.array(lut["hdr"]); out = np.empty(im01.shape, np.float32)
    for c in range(3): out[..., c] = np.interp(im01[..., c], np.array(lut["png"][c]) + np.arange(len(hdr)) * 1e-9, hdr)
    return out


def write_manifest(path=f"{WORK}/items.json", variant=VARIANT, ids=None, sets=("lb6",)):
    os.makedirs(os.path.dirname(path), exist_ok=True); json.dump(items(variant, ids, sets), open(path, "w"), indent=1); return path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", default=f"{WORK}/items.json"); ap.add_argument("--variant", default=VARIANT); ap.add_argument("--ids", nargs="*", default=None); ap.add_argument("--set", nargs="*", default=["lb6"], help="lb6 lb_all syncom"); a = ap.parse_args()
    for it in items(a.variant, a.ids, a.set):
        print(it["id"], it["kind"], "pano" if os.path.exists(it["pano"]) else "NO-PANO", "gt" if it["gt"] and os.path.exists(it["gt"]) else "-")
    print("manifest:", write_manifest(a.manifest, a.variant, a.ids, a.set))
