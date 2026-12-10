#!/usr/bin/env python
"""Re-expose the completed panorama before the log-luminance LoRA (no paste-back: the zero-shot completion keeps the visible region
itself): s = max(18 %-grey log-average scale, 1 / percentile(max-channel, 98 %)) -> never darker, >= 2 % of pixels clip, so the LoRA
has highlights to expand (it reads a 0 % clipped image as a dark outdoor scene).
Writes <work>/<id>/{ev0_reexposed.png, reexpose.json} and the LoRA control copies <work>/controls_<indoor|outdoor>/<id>.png.
Usage: python -m lightharmony3d.envmap.reexpose [--manifest items.json] [--clip-target 0.02]"""
import argparse, json, os
import numpy as np, cv2

from lightharmony3d.envmap.manifest import WORK, agx_linear
from lightharmony3d.envmap.hdr_io import auto_exposure_scale, srgb_eotf, srgb_oetf


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", default=f"{WORK}/items.json"); ap.add_argument("--work", default=WORK)
    ap.add_argument("--key", type=float, default=0.18); ap.add_argument("--clip-target", type=float, default=0.02)
    ap.add_argument("--max-clip", type=float, default=0.0, help="variant: cap the amplification so that at most this fraction clips (0 = off; the log LoRA was trained on 0.3-10 %% clipped)")
    ap.add_argument("--cap-observed", action="store_true", help="the clean redraw can paint observed lamps at clipped white, and the log LoRA then guesses their brightness: where the input "
                    "panorama is observed (alpha >= --obs-alpha) and NOT clipped (max channel < --clip-thr), the completion may not be brighter than the input (per-pixel max-channel cap, hue kept); holes stay free")
    ap.add_argument("--obs-alpha", type=float, default=0.97); ap.add_argument("--clip-thr", type=int, default=250)
    ap.add_argument("--agx-lut", default="", help="SynCom: the panorama is an AgX display image -> linearise with this tone LUT (paths.syncom_tone_lut()) instead of sRGB; "
                    "the control is then re-clipped from the linear values, and scale 1 is scene-linear (no special meaning), so the never-darker floor is dropped")
    a = ap.parse_args(); lut = json.load(open(a.agx_lut)) if a.agx_lut else None; floor = 0.0 if lut else 1.0
    for it in json.load(open(a.manifest)):
        od = f"{a.work}/{it['id']}"; src = f"{od}/completed.png"
        if not os.path.exists(src): print(f"{it['id']}: no completed.png, skipped"); continue
        u8 = cv2.imread(src, cv2.IMREAD_COLOR)[:, :, ::-1]; cap = None
        if a.cap_observed:
            inp = cv2.imread(f"{od}/input.png", cv2.IMREAD_COLOR)[:, :, ::-1]; al = cv2.imread(f"{od}/alpha.png", cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            im, cm = inp.max(-1).astype(np.float32), u8.max(-1).astype(np.float32)
            m = (al >= a.obs_alpha) & (im < a.clip_thr) & (cm > im)
            f = np.where(m, im / np.maximum(cm, 1.0), 1.0)[..., None]
            cap = dict(capped_pct=round(100 * float(m.mean()), 3), capped_from_clipped_pct=round(100 * float((m & (cm >= a.clip_thr)).mean()), 3), obs_alpha=a.obs_alpha, clip_thr=a.clip_thr)
            u8 = np.clip(np.round(u8.astype(np.float32) * f), 0, 255).astype(np.uint8)
            cv2.imwrite(f"{od}/completed_capobs.png", u8[:, :, ::-1])
        lin = agx_linear(u8.astype(np.float32) / 255.0, lut) if lut else srgb_eotf(u8.astype(np.float32) / 255.0)
        s = float(auto_exposure_scale(lin, key=a.key))
        q = float(np.percentile(lin.max(-1), 100.0 * (1.0 - a.clip_target))); s_clip = 1.0 / max(q, 1e-4)
        s = max(s, s_clip, floor)                                                           # never darker than the completion (= the probe panorama's scale); AgX: no floor
        if a.max_clip > 0:
            qc = float(np.percentile(lin.max(-1), 100.0 * (1.0 - a.max_clip))); s = min(s, max(1.0 / max(qc, 1e-4), floor))   # cap, but still never darker
        ev0 = (np.clip(srgb_oetf(np.clip(lin * s, 0, 1)), 0, 1) * 255 + 0.5).astype(np.uint8)
        cv2.imwrite(f"{od}/ev0_reexposed.png", ev0[:, :, ::-1])
        cd = f"{a.work}/controls_{it['kind']}"; os.makedirs(cd, exist_ok=True); cv2.imwrite(f"{cd}/{it['id']}.png", ev0[:, :, ::-1])
        info = dict(id=it["id"], kind=it["kind"], key=a.key, clip_target=a.clip_target, max_clip=a.max_clip, grey_scale=round(float(auto_exposure_scale(lin, key=a.key)), 4),
                    clip_scale=round(s_clip, 4), reexpose_scale=round(s, 4), reexpose_ev=round(float(np.log2(s)), 3),
                    clipped_pct_before=round(100 * float((u8.max(-1) >= 250).mean()), 3), clipped_pct_after=round(100 * float((ev0.max(-1) >= 250).mean()), 3), cap_observed=cap,
                    agx_lut=a.agx_lut or None)
        json.dump(info, open(f"{od}/reexpose.json", "w"), indent=1)
        print(f"{it['id']:22s} {it['kind']:7s} grey x{info['grey_scale']:.3f} clip x{info['clip_scale']:.3f} -> re-expose x{s:.3f} ({info['reexpose_ev']:+.2f} EV) "
              f"clipped {info['clipped_pct_before']:.2f}% -> {info['clipped_pct_after']:.2f}%" + (f" | cap-observed: {cap['capped_pct']:.2f}% of pixels pulled down, {cap['capped_from_clipped_pct']:.2f}% were clipped by the completion" if cap else ""), flush=True)
    print("PREP_DONE")


if __name__ == "__main__":
    main()
