#!/usr/bin/env python
"""Merge of the generation chain: control PNG (EV0', the re-exposed completion) + log panel of the LoRA -> linear HDR at EV0'
(loghdr_codec.merge_loghdr: decode log, global gain fit on well-exposed input pixels, soft clipped-mask log-domain blend with the
input as anchor, hot-pixel fix) -> divided by reexpose_scale back to the scale of the probe panorama ("B1" scale, the scale of the
ground truth envmap_b1scale.exr; the b1_* statistics are at this scale).
Writes <work>/<id>/{ev0prime.exr, merged_viz.jpg, merge_stats.json} and, in the item's out dir (paths.envmap_dir(scene, point, variant)),
{<id>.exr, scene.exr -> <id>.exr, <id>_ev0prime.exr, <id>_completed.png, <id>_ev0_reexposed.png, <id>_log.png, <id>_merged_viz.jpg, <id>_summary.json}.
Usage: python -m lightharmony3d.envmap.merge [--manifest items.json] [--tau0 0.85 --tau1 0.98]"""
import argparse, json, os, shutil
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np, cv2

from lightharmony3d.envmap.manifest import WORK, VARIANT, agx_linear
from lightharmony3d.envmap.loghdr_codec import merge_loghdr, luminance, parse_mode, srgb_oetf


def read_rgb(p): return cv2.imread(p, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def viz(control, H, s, stats, path):
    """input EV0' / merged EV0' / merged EV0' - 4 / - 8 plus the probe-scale line"""
    def tm(ev): return (np.clip(srgb_oetf(np.clip(H * 2.0 ** ev, 0, 1)), 0, 1) * 255).astype(np.uint8)
    tiles = [("control EV0'", control), ("merged EV0'", tm(0)), ("merged EV-4", tm(-4)), ("merged EV-8", tm(-8))]
    ims = []
    for k, im in tiles:
        im = cv2.resize(np.ascontiguousarray(im[:, :, ::-1]), (512, 256)); cv2.putText(im, k, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2); ims.append(im)
    grid = np.vstack([np.hstack(ims[:2]), np.hstack(ims[2:])])
    bar = np.zeros((28, grid.shape[1], 3), np.uint8)
    cv2.putText(bar, f"EV0' peak {stats['peak']:.1f} p99.9 {stats['p999']:.2f} gain {stats['gain_ev']:+.2f}EV alpha {stats['alpha_mean']:.3f} hot {stats['n_hot']} | /{s:.3f} -> B1 peak {stats['b1_peak']:.1f} p99.9 {stats['b1_p999']:.3f} mean {stats['b1_mean']:.4f}",
                (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.imwrite(path, np.vstack([grid, bar]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", default=f"{WORK}/items.json"); ap.add_argument("--work", default=WORK)
    ap.add_argument("--mode", default="luxdit:1e4"); ap.add_argument("--tau0", type=float, default=0.85); ap.add_argument("--tau1", type=float, default=0.98)
    ap.add_argument("--dilate", type=int, default=2); ap.add_argument("--no-gain-fit", action="store_true")
    ap.add_argument("--agx-lut", default="", help="SynCom (with envmap.reexpose --agx-lut): measured pixels (alpha >= --obs-alpha and input below the LUT's reliable "
                    "code) take the AgX-inverted input value; the merged log panel only fills what was not measured"); ap.add_argument("--obs-alpha", type=float, default=0.97)
    a = ap.parse_args(); lut = json.load(open(a.agx_lut)) if a.agx_lut else None
    mode, M = parse_mode(a.mode); n_ok = 0
    for it in json.load(open(a.manifest)):
        od = f"{a.work}/{it['id']}"; cp, lp, rj = f"{od}/ev0_reexposed.png", f"{a.work}/log/{it['id']}.png", f"{od}/reexpose.json"
        if not (os.path.exists(cp) and os.path.exists(lp) and os.path.exists(rj)): print(f"{it['id']}: missing control / log / reexpose.json, skipped"); continue
        control, pred = read_rgb(cp), read_rgb(lp)
        if pred.shape[:2] != control.shape[:2]: pred = cv2.resize(pred, (control.shape[1], control.shape[0]), interpolation=cv2.INTER_AREA)
        H, info = merge_loghdr(control, pred, mode, M, tau0=a.tau0, tau1=a.tau1, dilate_px=a.dilate, fit_gain=not a.no_gain_fit, hot_fix=True, blend="log")
        s = float(json.load(open(rj))["reexpose_scale"]); Hb1 = (H / s).astype(np.float32); agx = None
        if lut:
            inp = read_rgb(f"{od}/input.png"); al = cv2.imread(f"{od}/alpha.png", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            meas = agx_linear(inp.astype(np.float32) / 255.0, lut); m = (al >= a.obs_alpha) & (inp.max(-1) <= lut["png_max_reliable"] * 255)
            cm = m & (control.max(-1) >= 250)                                               # measured, but clipped in the control -> what the log panel guessed there
            r = luminance(Hb1)[cm] / np.maximum(luminance(meas)[cm], 1e-6)
            agx = dict(measured_pct=round(100 * float(m.mean()), 2), control_clipped_measured_pct=round(100 * float(cm.mean()), 2),
                       log_over_measured_median=round(float(np.median(r)), 3) if r.size else None, log_over_measured_p90=round(float(np.percentile(r, 90)), 3) if r.size else None,
                       light_before=round(float(luminance(Hb1).mean()), 4))
            Hb1[m] = meas[m]; H = (Hb1 * s).astype(np.float32); agx["light_after"] = round(float(luminance(Hb1).mean()), 4)
            print(f"{it['id']}: AgX measured {agx['measured_pct']}% of pixels (control-clipped among them {agx['control_clipped_measured_pct']}%, log/measured there "
                  f"median {agx['log_over_measured_median']} p90 {agx['log_over_measured_p90']}); mean light {agx['light_before']} -> {agx['light_after']}", flush=True)
        lum, lb1 = luminance(H), luminance(Hb1)
        st = dict(id=it["id"], mode=mode, M=M, tau0=a.tau0, tau1=a.tau1, reexpose_scale=s, peak=float(lum.max()), p999=float(np.percentile(lum, 99.9)), mean=float(lum.mean()),
                  input_clipped_pct=round(100 * float((control.max(-1) >= 250).mean()), 3), gain_ev=float(info.get("gain_ev", 0.0)), gain_applied=bool(info.get("gain_applied", False)),
                  alpha_mean=float(info["alpha_mean"]), n_hot=int(info["n_hot"]), b1_peak=float(lb1.max()), b1_p999=float(np.percentile(lb1, 99.9)), b1_mean=float(lb1.mean()), agx=agx)
        st["warnings"] = ([f"global gain drift {st['gain_ev']:+.2f} EV"] if abs(st["gain_ev"]) > 0.5 else []) + (["peak/p99.9 > 100"] if st["peak"] / max(st["p999"], 1e-6) > 100 else [])
        cv2.imwrite(f"{od}/ev0prime.exr", H[:, :, ::-1].astype(np.float32)); json.dump(st, open(f"{od}/merge_stats.json", "w"), indent=1)
        viz(control, H, s, st, f"{od}/merged_viz.jpg")
        out = it["out"]; os.makedirs(out, exist_ok=True); i = it.get("hdr_name", it["id"])     # SynCom: <scene variant dir>/<obj>.exr (id = <scene>__<obj>)
        cv2.imwrite(f"{out}/{i}_ev0prime.exr", H[:, :, ::-1].astype(np.float32)); cv2.imwrite(f"{out}/{i}.exr", Hb1[:, :, ::-1])
        lnk = f"{out}/scene.exr"
        if i == it["id"]:
            if os.path.islink(lnk) or os.path.exists(lnk): os.remove(lnk)
            os.symlink(f"{i}.exr", lnk)
        for src, dst in ((f"{od}/completed.png", f"{out}/{i}_completed.png"), (cp, f"{out}/{i}_ev0_reexposed.png"), (lp, f"{out}/{i}_log.png"), (f"{od}/merged_viz.jpg", f"{out}/{i}_merged_viz.jpg")):
            shutil.copyfile(src, dst)
        summ = dict(variant=VARIANT, chain="klein base zero-shot clean redraw (s1.0, anchor step at sigma 0.36: low-frequency exposure + keep-lights + measured ceiling; post fix) -> re-expose (18% grey / 2% clip, never darker) -> loghdr e1b g1.0 (ai-toolkit) -> merge_loghdr -> / reexpose_scale"
                    + ("; AgX: control from the LUT-linearised panorama, measured pixels = AgX-inverted input" if lut else ""),
                    stage_r=json.load(open(f"{od}/stage_r.json")) if os.path.exists(f"{od}/stage_r.json") else None, reexpose=json.load(open(rj)), merge=st)
        json.dump(summ, open(f"{out}/{i}_summary.json", "w"), indent=1); n_ok += 1
        print(f"{i:22s} EV0' peak {st['peak']:8.1f} p99.9 {st['p999']:7.2f} gain {st['gain_ev']:+.2f}EV alpha {st['alpha_mean']:.3f} hot {st['n_hot']} | /{s:.3f} -> B1 peak {st['b1_peak']:.2f} p99.9 {st['b1_p999']:.3f} mean {st['b1_mean']:.4f}"
              + (f"  WARN {st['warnings']}" if st["warnings"] else ""), flush=True)
    print(f"MERGE_DONE {n_ok}")


if __name__ == "__main__":
    main()
