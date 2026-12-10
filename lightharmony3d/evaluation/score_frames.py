"""Frame scorer for LightBench: region PSNR / LPIPS / shadow and brightness metrics of composited frames against the ground truth.

Candidates come in lanes, one frame per test view:
  --lane NAME=TEMPLATE   (repeatable)  the frame of each test view of any method; reference background for the shadow mask of every lane
                         = the Gaussian background paths.background_dir(scene)/<point>_<vK>.png (the background our frames are
                         composited on).
     template fields: {s} scene, {pt} point (n00), {v} view key (v0), {j} index of the view among the point's test views (0, 1, 2),
                      {name} view name (n00_v0), {obj} object, {pid} <s>__<pt>, {comp} <s>_with_<obj>, {OUT} the LH3D_WORK root.
                      e.g.  mymethod=/path/to/frames/{s}/{pt}_{v}.png
  without --lane: one lane "ours" = the frames of insertion/frames.py, paths.frames_dir(scene, VARIANT, COMP, RENDER)/<point>_<vK>.png
                  (--variant / --comp / --render), scored into the tag ours_<variant>__<comp> (ours_<render>_<variant>__<comp> when
                  --render is not "render").
  each lane -> paths.eval_dir(scene, TAG)/{metrics.csv, summary.json, meta.json[, crops/]}, TAG = --tag-fmt (default "{lane}").
  --ref-rows: reference rows written into every lane tag as well (default no_insertion_2dgs = the background alone, for side-by-side
  reading).
Test views of a point: the names of its cameras in testpoints.json (<point>_v0, _v1, _v2), in that order.
Per-view rows (method = the lane name): whole / region / object / shadow PSNR inside the ground-truth masks, region LPIPS on the crop
around the region mask (outside the region pasted from the ground truth), shadow IoU and depth ratio against the ground-truth shadow
mask, object brightness ratio (linear luminance of the frame over the ground truth inside the object mask).  summary.json = the mean of
every metric per method.  Missing frames are listed in meta.json and make the exit code 2 (rows are written for the views that exist).
LPIPS runs on the GPU when one is visible.
usage: python -m lightharmony3d.evaluation.score_frames [--variant calibrated] [--comp C1m] [--lane NAME=TEMPLATE ...]
                                                        [--scenes s1_bedroom ...] [--points n00 ...]"""
import argparse, csv, json, os, re, sys, time
import numpy as np

from lightharmony3d import paths
from lightharmony3d.common import LUM, psnr, read_exr, read_png, srgb_eotf, testpoints, write_png

SCENES = ["s1_bedroom", "s2_billiards", "s3_livingroom", "s4_courtyard", "s5_park", "s6_street"]
EXPECTED_N = {"s1_bedroom": 27, "s2_billiards": 30, "s3_livingroom": 24, "s4_courtyard": 30, "s5_park": 30, "s6_street": 30}
FIELDS = ("s", "pt", "v", "j", "name", "obj", "pid", "comp", "OUT")


def test_views(P):
    """view names of an insertion point (<point>_v0, _v1, _v2), in the order of its cameras in testpoints.json"""
    return [c["img_name"] for c in (P.get("cameras") or [P["camera"]])]


def default_lane(variant, comp, render):
    """({"ours": template}, tag) for our composited frames, paths.frames_dir(scene, variant, comp, render)/<point>_<vK>.png"""
    tmpl = paths.frames_dir("{s}", variant, comp, render) + "/{pt}_{v}.png"
    tag = f"ours_{variant}__{comp}" if render == "render" else f"ours_{render}_{variant}__{comp}"
    return {"ours": tmpl}, tag


def parse_lanes(specs):
    lanes = {}
    for sp in specs:
        if "=" not in sp: raise SystemExit(f"--lane needs NAME=TEMPLATE, got {sp!r}")
        n, t = sp.split("=", 1)
        if not re.fullmatch(r"[a-z0-9][a-z0-9_]*", n): raise SystemExit(f"bad lane name {n!r}")
        if n.startswith(("no_insertion", "ours_")) or n in lanes: raise SystemExit(f"lane name {n!r} clashes with a reference / ours row or repeats")
        try: t.format(**{k: (0 if k == "j" else "x") for k in FIELDS})
        except (KeyError, IndexError, ValueError) as e: raise SystemExit(f"lane {n}: template {t!r} has an unknown field: {e}")
        lanes[n] = t
    return lanes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lane", action="append", default=None, help="NAME=TEMPLATE (repeatable); default: our frames (--variant / --comp / --render)")
    ap.add_argument("--variant", default="calibrated", help="without --lane: environment-map variant of our frames")
    ap.add_argument("--comp", default="C1m", help="without --lane: compositing key of our frames")
    ap.add_argument("--render", default="render", help="without --lane: render folder of our frames")
    ap.add_argument("--scenes", nargs="+", default=SCENES); ap.add_argument("--points", nargs="*", help="default: every point of the scene")
    ap.add_argument("--tag-fmt", default=None, help="eval tag of a lane, fields {s} {lane} (default \"{lane}\"; without --lane: ours_<variant>__<comp>)")
    ap.add_argument("--ref-rows", nargs="*", default=["no_insertion_2dgs"], choices=["no_insertion_truebg", "no_insertion_2dgs"])
    ap.add_argument("--crops", action="store_true", help="also write crops/ (off by default for speed)")
    a = ap.parse_args()
    if a.lane:
        lanes = parse_lanes(a.lane); tag_fmt = a.tag_fmt or "{lane}"
    else:
        lanes, tag = default_lane(a.variant, a.comp, a.render); tag_fmt = a.tag_fmt or tag
    from lightharmony3d.evaluation.envmap_eval import crop_box, shadow_mask
    from lightharmony3d.common import MIN_PX, noise_thr
    from lightharmony3d.evaluation.metrics import compute_lpips
    t_start = time.time(); rc = 0
    for scene in a.scenes:
        t0 = time.time()
        tp = testpoints(scene); k_ev = 2.0 ** tp["exposure_ev"]
        rows = {ln: [] for ln in lanes}; missing = {ln: [] for ln in lanes}; bad = {ln: [] for ln in lanes}; nviews = 0
        outs = {ln: paths.eval_dir(scene, tag_fmt.format(s=scene, lane=ln)) for ln in lanes}
        for o in outs.values(): os.makedirs(f"{o}/crops" if a.crops else o, exist_ok=True)
        for P in [P for P in tp["points"] if not a.points or P["name"] in a.points]:
            obj = P["object"]; pid = f"{scene}__{P['name']}"
            for j, name in enumerate(test_views(P)):
                # ---- per view ---------------------------------------------------------------------------------------------------------
                vk = name.split("_")[-1]; gd = f"{paths.gt_point_dir(scene, P['name'])}/{vk}"
                gt, plain = read_png(f"{gd}/obj.png")[..., :3], read_png(f"{gd}/plain.png")[..., :3]; gt_lin = read_exr(f"{gd}/obj.exr")[..., :3] * k_ev
                mo, msh, mrg = (read_png(f"{gd}/mask_{m}.png") > 0.5 for m in ("obj", "shadow", "region"))
                thr = noise_thr(plain, f"{gd}/plain_seed1.exr", tp["exposure_ev"]); _, dgt = shadow_mask(plain, gt, mo, thr)
                y0, y1, x0, x1 = crop_box(mrg); bg2 = read_png(f"{paths.background_dir(scene)}/{name}.png")[..., :3]
                refc = {"no_insertion_truebg": (plain, plain), "no_insertion_2dgs": (bg2, bg2)}
                cands = [(m, refc[m]) for m in ("no_insertion_truebg", "no_insertion_2dgs") if m in a.ref_rows]
                fields = dict(s=scene, pt=P["name"], v=vk, j=j, name=name, obj=obj, pid=pid, comp=f"{scene}_with_{obj}", OUT=paths.WORK)
                for ln, tmpl in lanes.items():
                    fp = tmpl.format(**fields)
                    if not os.path.exists(fp): print("missing", ln, fp); missing[ln].append(fp); continue
                    im = read_png(fp)
                    if im.ndim != 3 or im.shape[2] < 3 or im.shape[:2] != gt.shape[:2]:
                        print("bad frame", ln, fp, im.shape); bad[ln].append([fp, list(im.shape)]); continue
                    cands.append((ln, (im[..., :3], bg2)))
                done = {}
                for meth, (img, ref) in cands:
                    r = dict(scene=scene, point=P["name"], object=obj, view=vk, method=meth, whole_psnr=psnr(img, gt), region_psnr=psnr(img, gt, mrg),
                             obj_psnr=psnr(img, gt, mo), shadow_psnr=psnr(img, gt, msh) if msh.any() else float("nan"))
                    pc = np.where(mrg[..., None], img, gt)[y0:y1, x0:x1]; r["region_lpips"] = compute_lpips(pc.astype(np.float32), gt[y0:y1, x0:x1].astype(np.float32))
                    if not meth.startswith("no_insertion"):
                        psh, dpred = shadow_mask(ref, img, mo, thr)
                        ok = msh.sum() >= MIN_PX
                        r["shadow_iou"] = float((psh & msh).sum() / max((psh | msh).sum(), 1)) if ok else float("nan")
                        r["shadow_depth_ratio"] = float(dpred[msh].mean() / max(dgt[msh].mean(), 1e-6)) if ok else float("nan")
                        r["object_brightness_ratio"] = float((srgb_eotf(img) @ LUM)[mo].mean() / max((gt_lin @ LUM)[mo].mean(), 1e-9)) if mo.any() else float("nan")
                    done[meth] = r
                    if a.crops and not meth.startswith("no_insertion"): write_png(f"{outs[meth]}/crops/{pid}_{vk}_{meth}.png", img[y0:y1, x0:x1])
                # -------------------------------------------------------------------------------------------------------------------------
                for ln in lanes:                                   # reference rows go into every lane tag, then the lane row
                    for m in a.ref_rows: rows[ln].append(dict(done[m]))
                    if ln in done: rows[ln].append(done[ln])
                    if a.crops: write_png(f"{outs[ln]}/crops/{pid}_{vk}_gt.png", gt[y0:y1, x0:x1])
                nviews += 1
                print(f"{pid} {vk}: " + " ".join(f"{m} {r['region_psnr']:.2f}" for m, r in done.items()), flush=True)
        for ln in lanes:
            rr = rows[ln]; o = outs[ln]
            keys = list(dict.fromkeys(k for r in rr for k in r))
            with open(f"{o}/metrics.csv", "w", newline="") as f:
                w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rr)
            summ = {}
            for m in dict.fromkeys(r["method"] for r in rr):
                rs = [r for r in rr if r["method"] == m]
                summ[m] = {"n": len(rs), **{k: float(np.nanmean([r.get(k, np.nan) for r in rs])) for k in keys if k.endswith(("_psnr", "_lpips", "_iou", "_ratio"))}}
            json.dump(summ, open(f"{o}/summary.json", "w"), indent=1)
            n_lane = sum(r["method"] == ln for r in rr)
            json.dump(dict(lane=ln, template=lanes[ln], scene=scene, n_views=nviews, n_rows=n_lane, expected=EXPECTED_N.get(scene) if not a.points else None,
                           missing=missing[ln], bad=bad[ln], ref_rows=a.ref_rows, reference_background=paths.background_dir(scene),
                           seconds=round(time.time() - t0, 1), written=time.strftime("%F %T")),
                      open(f"{o}/meta.json", "w"), indent=1)
            if missing[ln] or bad[ln]: rc = 2
            s = summ.get(ln, {}); g = lambda k: s.get(k, float("nan"))
            print(f"{scene} {ln:18s} n {n_lane:3d}/{nviews} region {g('region_psnr'):6.2f} obj {g('obj_psnr'):6.2f} shadow {g('shadow_psnr'):6.2f} "
                  f"whole {g('whole_psnr'):6.2f} LPIPS {g('region_lpips'):6.3f}  missing {len(missing[ln])} bad {len(bad[ln])} -> {o}", flush=True)
        print(f"{scene}: {nviews} views, {time.time() - t0:.0f} s", flush=True)
    print(f"total {time.time() - t_start:.0f} s, rc {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
