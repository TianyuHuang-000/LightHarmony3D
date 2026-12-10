"""LightBench region SSIM of composited frames, on the same frame, ground truth and region as region_psnr of score_frames.py.
Read only on frames and ground truth.

  frame  = read_png(<lane template>)[..., :3]                         (8-bit PNG / 255, sRGB [0, 1], whole frame)
  GT     = read_png(paths.gt_point_dir(s, pt)/<v>/obj.png)[..., :3]
  region = read_png(paths.gt_point_dir(s, pt)/<v>/mask_region.png) > 0.5   (object + shadow; no crop, as region_psnr)
  views  = testpoints(s)["points"] x the test views of each point (score_frames.test_views)
SSIM: skimage.metrics.structural_similarity(frame, GT, channel_axis=2, gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
      data_range=1, full=True) on the whole frame (float64); region_ssim = mean of the SSIM map over the region pixels and the 3 channels.
      Point = mean of its 3 views; lane = mean over points (= mean over views, 3 views per point); scene = mean over its points.
Also per view (reference only): region_psnr recomputed with common.psnr (scorer_region_psnr = the region_psnr of score_frames.py's
      metrics.csv in the same eval folder, NaN when it has not been written), whole_ssim (skimage's mean, border cropped) and
      cropbox_ssim (SSIM over the region_lpips crop: crop_box(region, pad 24), outside the region pasted from GT).
Lanes as in score_frames.py: --lane NAME=TEMPLATE (repeatable, same template fields), or without --lane our frames
paths.frames_dir(scene, VARIANT, COMP, RENDER)/<point>_<vK>.png (--variant / --comp / --render) as lane "ours".
Output per lane and scene, in paths.eval_dir(scene, TAG) (TAG = --tag-fmt, the same default as score_frames.py):
  region_ssim.csv    one row per view (columns COLS)
  region_ssim.json   scene means: region_ssim, region_psnr, scorer_region_psnr, max_abs_psnr_diff (largest per-view
                     |region_psnr - scorer_region_psnr|), cropbox_ssim, whole_ssim, n_views, n_points
The mean over all scored points of each lane (the reported number) and the per-scene means are printed at the end.
Resumable: a scene whose region_ssim.csv has a row for every view is kept.
usage: python -m lightharmony3d.evaluation.region_ssim [--variant calibrated] [--comp C1m] [--lane NAME=TEMPLATE ...] [--scenes ..]
                                                       [--probe 10] [--procs 8]"""
import argparse, csv, json, os, time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from lightharmony3d import paths  # noqa: E402
from lightharmony3d.common import psnr, read_png, testpoints  # noqa: E402
from lightharmony3d.evaluation.envmap_eval import crop_box  # noqa: E402
from lightharmony3d.evaluation.score_frames import SCENES, default_lane, parse_lanes, test_views  # noqa: E402
from skimage.metrics import structural_similarity  # noqa: E402

COLS = ["scene", "point", "view", "j", "frame", "region_ssim", "region_psnr", "scorer_region_psnr", "whole_ssim", "cropbox_ssim", "n_region_px"]


def views(scenes, points=None):
    out = []
    for s in scenes:
        for P in testpoints(s)["points"]:
            if points and P["name"] not in points: continue
            pid = f"{s}__{P['name']}"; comp = f"{s}_with_{P['object']}"
            for j, name in enumerate(test_views(P)):
                out.append(dict(s=s, pt=P["name"], v=name.split("_")[-1], j=j, name=name, obj=P["object"], pid=pid, comp=comp))
    return out


def frame_path(tmpl, f):
    return tmpl.format(OUT=paths.WORK, **f)


def one(args):
    tmpl, f = args
    gd = f"{paths.gt_point_dir(f['s'], f['pt'])}/{f['v']}"
    gt = read_png(f"{gd}/obj.png")[..., :3]; mrg = read_png(f"{gd}/mask_region.png") > 0.5
    fp = frame_path(tmpl, f); im = read_png(fp)
    if im.ndim != 3 or im.shape[2] < 3 or im.shape[:2] != gt.shape[:2]: raise RuntimeError(f"bad frame {fp} {im.shape}")
    im = im[..., :3]
    a, b = im.astype(np.float64), gt.astype(np.float64)
    mssim, S = structural_similarity(a, b, channel_axis=2, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1.0, full=True)
    y0, y1, x0, x1 = crop_box(mrg)
    pc = np.where(mrg[..., None], a, b)[y0:y1, x0:x1]
    cb = structural_similarity(pc, b[y0:y1, x0:x1], channel_axis=2, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1.0)
    return dict(scene=f["s"], point=f["pt"], view=f["v"], j=f["j"], frame=fp, region_ssim=float(S[mrg].mean()), region_psnr=psnr(im, gt, mrg),
                whole_ssim=float(mssim), cropbox_ssim=float(cb), n_region_px=int(mrg.sum()))


def scorer_psnr(meth, d):
    """per view region_psnr of score_frames.py's metrics.csv in the eval folder d (rows of method meth; empty if not written)"""
    out = {}
    if not os.path.exists(f"{d}/metrics.csv"): return out
    for r in csv.DictReader(open(f"{d}/metrics.csv")):
        if r["method"] == meth and r["region_psnr"]: out[(r["scene"], r["point"], r["view"])] = float(r["region_psnr"])
    return out


def run_method(meth, tmpl, scene, d, procs, points=None):
    p = f"{d}/region_ssim.csv"
    V = views([scene], points)
    if os.path.exists(p):
        rows = list(csv.DictReader(open(p)))
        if len(rows) == len(V): print(f"{meth} {scene}: cached ({len(rows)} views)", flush=True); return
    t0 = time.time(); ref = scorer_psnr(meth, d)
    with Pool(procs) as pool: rows = pool.map(one, [(tmpl, f) for f in V], chunksize=2)
    for r in rows: r["scorer_region_psnr"] = ref.get((r["scene"], r["point"], r["view"]), float("nan"))
    os.makedirs(d, exist_ok=True)
    with open(p + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(rows)
    os.replace(p + ".tmp", p)
    print(f"{meth} {scene}: {len(rows)} views, {time.time() - t0:.0f} s", flush=True)


def load(d):
    return list(csv.DictReader(open(f"{d}/region_ssim.csv")))


def agg(rows, key, scenes=None):
    pts = {}
    for r in rows:
        if scenes and r["scene"] not in scenes: continue
        pts.setdefault((r["scene"], r["point"]), []).append(float(r[key]))
    assert all(len(v) == 3 for v in pts.values()), "a point without 3 views"
    return float(np.mean([np.mean(v) for v in pts.values()])) if pts else float("nan"), len(pts)


def summary(rows):
    """means of per-view rows: point = mean of its 3 views, then mean over points"""
    ps, npt = agg(rows, "region_psnr"); sc, _ = agg(rows, "scorer_region_psnr"); ss, _ = agg(rows, "region_ssim")
    md = max(abs(float(r["region_psnr"]) - float(r["scorer_region_psnr"])) for r in rows)
    cb, _ = agg(rows, "cropbox_ssim"); wh, _ = agg(rows, "whole_ssim")
    return dict(n_views=len(rows), n_points=npt, region_ssim=ss, region_psnr=ps, scorer_region_psnr=sc, max_abs_psnr_diff=md,
                cropbox_ssim=cb, whole_ssim=wh)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lane", action="append", default=None, help="NAME=TEMPLATE (repeatable); default: our frames (--variant / --comp / --render)")
    ap.add_argument("--variant", default="calibrated", help="without --lane: environment-map variant of our frames")
    ap.add_argument("--comp", default="C1m", help="without --lane: compositing key of our frames")
    ap.add_argument("--render", default="render", help="without --lane: render folder of our frames")
    ap.add_argument("--scenes", nargs="+", default=SCENES); ap.add_argument("--points", nargs="*", help="default: every point of the scene")
    ap.add_argument("--tag-fmt", default=None, help="eval tag of a lane, fields {s} {lane} (default as score_frames.py)")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--probe", type=int, default=0, help="time N views of the first lane, single process, write nothing")
    a = ap.parse_args()
    if a.lane:
        lanes = parse_lanes(a.lane); tag_fmt = a.tag_fmt or "{lane}"
    else:
        lanes, tag = default_lane(a.variant, a.comp, a.render); tag_fmt = a.tag_fmt or tag
    if a.probe:
        meth, tmpl = next(iter(lanes.items()))
        V = views(a.scenes, a.points)[:a.probe]; t0 = time.time()
        for f in V: r = one((tmpl, f))
        dt = (time.time() - t0) / len(V); n = len(views(a.scenes, a.points)) * len(lanes)
        print(f"probe {meth}: {dt:.2f} s/view single process; {n} views total -> ~{n * dt / a.procs / 60:.1f} min with {a.procs} procs; last {r}")
        return
    for meth, tmpl in lanes.items():
        per, allrows = {}, []
        for s in a.scenes:
            d = paths.eval_dir(s, tag_fmt.format(s=s, lane=meth))
            run_method(meth, tmpl, s, d, a.procs, a.points)
            rows = load(d); S = summary(rows)
            json.dump(dict(lane=meth, template=tmpl, scene=s, **S, written=time.strftime("%F %T")), open(f"{d}/region_ssim.json", "w"), indent=1)
            per[s] = S["region_ssim"]; allrows += rows
        ss, npt = agg(allrows, "region_ssim"); ps, _ = agg(allrows, "region_psnr")
        print(f"{meth}: region SSIM {ss:.4f}, region PSNR {ps:.3f} over {npt} points / {len(allrows)} views; per scene "
              + " ".join(f"{s} {v:.4f}" for s, v in per.items()), flush=True)


if __name__ == "__main__":
    main()
