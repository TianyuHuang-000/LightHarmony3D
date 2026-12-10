#!/usr/bin/env python
"""Stand-alone HDR reconstruction from (control EV0 LDR, predicted log panel). CPU, numpy only.

  python -m lightharmony3d.envmap.loghdr_merge --control in/scene.png --pred out/scene.png --out-dir hdr [--tau0 0.85 --tau1 0.98] [--no-gain-fit] [--no-hot-fix]
  python -m lightharmony3d.envmap.loghdr_merge --control-dir ctrl/ --pred-dir pred/ --out-dir hdr        # batch, matched by file name

Steps: decode log map (luxdit, M=1e4) -> global gain g = median log ratio on well-exposed pixels (|g| clamped 0.7 nats, reported) ->
alpha = dilate(smoothstep(max channel of input, tau0, tau1), 2 px) -> log-domain blend ln H = (1-a) ln LDR_lin + a ln H_log ->
isolated hot pixels (lum > 100 x p99.9, <= 4 px) replaced by 3x3 median.  Output per image: <name>.exr (linear RGB, EV0 scale of the
input: an LDR value of 255 ~ radiance 1.0), <name>_viz.jpg (EV0 / EV-4 / EV-8 / alpha), <name>_stats.json.
The generation chain runs the same merge through envmap.merge (which also undoes the re-exposure).
"""
import os, glob, json, argparse
import numpy as np, cv2

from lightharmony3d.envmap.loghdr_codec import srgb_oetf, to_u8, luminance, merge_loghdr, parse_mode


def read_rgb(p):
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(p)
    return np.ascontiguousarray(im[:, :, ::-1])


def viz(control, H, a_mean, stats, path):
    tm = lambda g: to_u8(srgb_oetf(H * g))
    small = lambda u8: cv2.resize(u8, (512, 256), interpolation=cv2.INTER_AREA)
    tiles = [small(control), small(tm(1.0)), small(tm(1 / 16.0)), small(tm(1 / 256.0))]
    labels = ["input EV0", "merged EV0", "merged EV-4", "merged EV-8"]
    out = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
    for i, t in enumerate(labels):
        x, y = (i % 2) * 512, (i // 2) * 256
        cv2.rectangle(out, (x, y), (x + 512, y + 18), (0, 0, 0), -1)
        cv2.putText(out, t, (x + 4, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    foot = f"peak={stats['peak']:.1f} p99.9={stats['p999']:.2f} peak/p99.9={stats['peak_over_p999']:.1f} gain={stats['gain_ev']:+.2f}EV alpha={a_mean:.3f} hot={stats['n_hot']}"
    cv2.rectangle(out, (0, 512 - 18), (1024, 512), (0, 0, 0), -1)
    cv2.putText(out, foot, (4, 512 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, out[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])


def run_one(cp, pp, out_dir, args):
    name = os.path.splitext(os.path.basename(pp))[0]
    control, pred = read_rgb(cp), read_rgb(pp)
    if pred.shape[:2] != control.shape[:2]:
        pred = cv2.resize(pred, (control.shape[1], control.shape[0]), interpolation=cv2.INTER_AREA)
    mode, M = parse_mode(args.mode)
    H, info = merge_loghdr(control, pred, mode, M, tau0=args.tau0, tau1=args.tau1, dilate_px=args.dilate, fit_gain=not args.no_gain_fit,
                           hot_fix=not args.no_hot_fix, blend="linear" if args.linear_blend else "log")
    lum = luminance(H)
    stats = {"name": name, "control": os.path.abspath(cp), "pred": os.path.abspath(pp), "mode": mode, "M": M, "tau0": args.tau0, "tau1": args.tau1,
             "peak": float(lum.max()), "p999": float(np.percentile(lum, 99.9)), "p99": float(np.percentile(lum, 99.0)), "mean": float(lum.mean()),
             "input_clipped_pct": round(100 * float((control.max(-1) >= 250).mean()), 3),
             "gain_ev": float(info.get("gain_ev", 0.0)), "gain_applied": info.get("gain_applied", False), "alpha_mean": info["alpha_mean"], "n_hot": info["n_hot"]}
    stats["peak_over_p999"] = stats["peak"] / max(stats["p999"], 1e-6)
    stats["warnings"] = []
    if abs(stats["gain_ev"]) > 0.5:
        stats["warnings"].append(f"global gain drift {stats['gain_ev']:+.2f} EV (> 0.5): model exposure disagrees with the input; check the control's exposure")
    if stats["peak_over_p999"] > 100:
        stats["warnings"].append("peak/p99.9 > 100 after hot-pixel fix: isolated hot spots remain")
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, name + ".exr"), H[:, :, ::-1].astype(np.float32))
    if not args.no_viz:
        viz(control, H, info["alpha_mean"], stats, os.path.join(out_dir, name + "_viz.jpg"))
    with open(os.path.join(out_dir, name + "_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(f"{name}: peak {stats['peak']:.1f}  p99.9 {stats['p999']:.2f}  gain {stats['gain_ev']:+.2f}EV  alpha {info['alpha_mean']:.3f}  hot {info['n_hot']}"
          + (f"  WARN: {'; '.join(stats['warnings'])}" if stats["warnings"] else ""))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--control"); ap.add_argument("--pred")
    ap.add_argument("--control-dir"); ap.add_argument("--pred-dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", default="luxdit:1e4", help="encoding the LoRA was trained with (luxdit:1e4 for the released LoRA)")
    ap.add_argument("--tau0", type=float, default=0.85); ap.add_argument("--tau1", type=float, default=0.98)
    ap.add_argument("--dilate", type=int, default=2)
    ap.add_argument("--no-gain-fit", action="store_true"); ap.add_argument("--no-hot-fix", action="store_true")
    ap.add_argument("--linear-blend", action="store_true", help="blend in linear instead of log domain (ablation)")
    ap.add_argument("--no-viz", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    pairs = []
    if args.control and args.pred:
        pairs.append((args.control, args.pred))
    elif args.control_dir and args.pred_dir:
        for pp in sorted(glob.glob(os.path.join(args.pred_dir, "*.png"))):
            cp = os.path.join(args.control_dir, os.path.basename(pp))
            if os.path.exists(cp):
                pairs.append((cp, pp))
            else:
                print(f"skip {os.path.basename(pp)}: no control")
    else:
        ap.error("give --control/--pred or --control-dir/--pred-dir")
    all_stats = [run_one(cp, pp, args.out_dir, args) for cp, pp in pairs]
    with open(os.path.join(args.out_dir, "_merge_stats.jsonl"), "w") as f:
        for s in all_stats:
            f.write(json.dumps(s) + "\n")
    print(f"DONE {len(all_stats)} -> {args.out_dir}")


if __name__ == "__main__":
    main()
