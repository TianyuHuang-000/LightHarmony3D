#!/usr/bin/env python
"""Insertion scores of our render variants on the LightBench test points, per view against the ground truth.

  score : for every selected point and view (P["cameras"], filtered by --views), with the ground truth
          paths.gt_point_dir(scene, point)/<vK>/{obj.png, obj.exr, plain.png, mask_obj.png, mask_shadow.png, mask_region.png}:
            ours_<variant><suffix>_truebg = linear-space composite of our passes over the TRUE background render (plain.png),
            ours_<variant><suffix>_full   = the same composite over the Gaussian background of the view
                                            (paths.background_dir(scene)/<img_name>.png),
            no_insertion_truebg / no_insertion_2dgs = the two backgrounds without any object (references).
          Our passes: paths.render_root(scene, <render>)/<variant>/<point>/<vK>/{R0, R1, O}.exr and the occlusion mask
          paths.render_root(scene, <render>)/_mask/<point>/<vK>/M_alpha.png (insertion.session), for every <render>:<suffix> of --pred.
          whole / region / object / shadow PSNR, region LPIPS, shadow IoU and depth (shadow = darkening against the composite's
          own background), object brightness ratio (linear luminance over the ground-truth object mask).
          -> paths.eval_dir(scene, tag)/{metrics.csv, summary.json, crops/}
Usage: python -m lightharmony3d.evaluation.score score --scene s1_bedroom --points n00 n01 --views v0 v1 --tag s1"""
import argparse, csv, json, os
import numpy as np

from lightharmony3d import paths
from lightharmony3d.common import LUM, psnr, read_exr, read_png, srgb_eotf, testpoints, write_png


def cmd_score(a):
    from lightharmony3d.evaluation.envmap_eval import compose, crop_box, shadow_mask
    from lightharmony3d.common import MIN_PX, noise_thr
    from lightharmony3d.evaluation.metrics import compute_lpips
    tp = testpoints(a.scene); k_ev = 2.0 ** tp["exposure_ev"]; out = paths.eval_dir(a.scene, a.tag); os.makedirs(f"{out}/crops", exist_ok=True); rows = []
    for P in [P for P in tp["points"] if P["name"] in a.points]:
        obj = P["object"]; pid = f"{a.scene}__{P['name']}"
        test_views = [c["img_name"] for c in P["cameras"] if not a.views or c["img_name"].split("_")[-1] in a.views]
        for name in test_views:
            vk = name.split("_")[-1]; gd = f"{paths.gt_point_dir(a.scene, P['name'])}/{vk}"
            gt, plain = read_png(f"{gd}/obj.png")[..., :3], read_png(f"{gd}/plain.png")[..., :3]; gt_lin = read_exr(f"{gd}/obj.exr")[..., :3] * k_ev
            mo, msh, mrg = (read_png(f"{gd}/mask_{m}.png") > 0.5 for m in ("obj", "shadow", "region"))
            thr = noise_thr(plain, f"{gd}/plain_seed1.exr", tp["exposure_ev"]); _, dgt = shadow_mask(plain, gt, mo, thr)
            y0, y1, x0, x1 = crop_box(mrg); bg2 = read_png(f"{paths.background_dir(a.scene)}/{name}.png")[..., :3]
            cands = {"no_insertion_truebg": (plain, plain), "no_insertion_2dgs": (bg2, bg2)}
            for pdir, tag_sfx, v in [(d, sfx, v) for d, sfx in a.pred_dirs for v in a.variants]:
                pd = f"{paths.render_root(a.scene, pdir)}/{v}/{P['name']}/{vk}"; mp = f"{paths.render_root(a.scene, pdir)}/_mask/{P['name']}/{vk}/M_alpha.png"
                if not os.path.exists(f"{pd}/R1.exr"): print("missing", pd); continue
                R0, R1, O = read_exr(f"{pd}/R0.exr"), read_exr(f"{pd}/R1.exr"), read_exr(f"{pd}/O.exr"); M = read_png(mp)
                cands[f"ours_{v}{tag_sfx}_truebg"] = (compose(R0, R1, O, M, plain), plain); cands[f"ours_{v}{tag_sfx}_full"] = (compose(R0, R1, O, M, bg2), bg2)
            for meth, (img, ref) in cands.items():
                r = dict(scene=a.scene, point=P["name"], object=obj, view=vk, method=meth, whole_psnr=psnr(img, gt), region_psnr=psnr(img, gt, mrg),
                         obj_psnr=psnr(img, gt, mo), shadow_psnr=psnr(img, gt, msh) if msh.any() else float("nan"))
                pc = np.where(mrg[..., None], img, gt)[y0:y1, x0:x1]; r["region_lpips"] = compute_lpips(pc.astype(np.float32), gt[y0:y1, x0:x1].astype(np.float32))
                if not meth.startswith("no_insertion"):
                    psh, dpred = shadow_mask(ref, img, mo, thr)
                    ok = msh.sum() >= MIN_PX
                    r["shadow_iou"] = float((psh & msh).sum() / max((psh | msh).sum(), 1)) if ok else float("nan")
                    r["shadow_depth_ratio"] = float(dpred[msh].mean() / max(dgt[msh].mean(), 1e-6)) if ok else float("nan")
                    r["object_brightness_ratio"] = float((srgb_eotf(img) @ LUM)[mo].mean() / max((gt_lin @ LUM)[mo].mean(), 1e-9)) if mo.any() else float("nan")
                rows.append(r); write_png(f"{out}/crops/{pid}_{vk}_{meth}.png", img[y0:y1, x0:x1])
            write_png(f"{out}/crops/{pid}_{vk}_gt.png", gt[y0:y1, x0:x1])
            print(f"{pid} {vk}: " + " ".join(f"{r['method']} {r['region_psnr']:.2f}" for r in rows if r["point"] == P["name"] and r["view"] == vk), flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{out}/metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    summ = {}
    for m in dict.fromkeys(r["method"] for r in rows):
        rs = [r for r in rows if r["method"] == m]
        summ[m] = {"n": len(rs), **{k: float(np.nanmean([r.get(k, np.nan) for r in rs])) for k in keys if k.endswith(("_psnr", "_lpips", "_iou", "_ratio"))}}
    json.dump(summ, open(f"{out}/summary.json", "w"), indent=1)
    print(f"\n{'method':28s} {'n':>3s} {'whole':>6s} {'region':>6s} {'obj':>6s} {'shadow':>6s} {'LPIPS':>6s} {'shIoU':>6s} {'shDep':>6s} {'objx':>6s}")
    for m, s in summ.items():
        g = lambda k: s.get(k, float("nan"))
        print(f"{m:28s} {s['n']:3d} {g('whole_psnr'):6.2f} {g('region_psnr'):6.2f} {g('obj_psnr'):6.2f} {g('shadow_psnr'):6.2f} {g('region_lpips'):6.3f} {g('shadow_iou'):6.2f} {g('shadow_depth_ratio'):6.2f} {g('object_brightness_ratio'):6.2f}")
    print("->", out)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("score"); p.add_argument("--scene", required=True); p.add_argument("--points", nargs="+", required=True); p.add_argument("--views", nargs="*")
    p.add_argument("--tag", required=True); p.add_argument("--variants", nargs="+", default=["calibrated", "gt_env"])
    p.add_argument("--pred", nargs="+", default=["render:"], help="<render>:<method suffix>; <render> = output folder of insertion.session "
                   "(paths.render_root(scene, render)), the suffix is appended to the method names of its rows")
    a = ap.parse_args()
    if a.cmd == "score": a.pred_dirs = [tuple(x.split(":", 1)) for x in a.pred]
    {"score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
