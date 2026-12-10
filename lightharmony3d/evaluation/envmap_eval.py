#!/usr/bin/env python
"""Environment-map and insertion metrics on the LightBench test points; the helpers (ball renders, compositing, shadow masks)
are also used by calibration and by evaluation.score.

1. ENV-MAP: three balls rendered from the local env-map -- diffuse, matte silver (normalised Phong lobe, n = 50), mirror; orthographic,
   seen from +X and from -X (both views pooled) -- compared with the same balls under the ground-truth env-map at the insertion position
   (paths.gt_point_dir(scene, point)/envmap.exr).  RMSE (no scaling), si-RMSE (one optimal scalar), angular error (deg, per-pixel RGB angle).
   Display-linear units = radiance x 2^EV (1.0 = the photographs' clipping level), i.e. the panorama scale of the method.
   Extra: total-light ratio (diffuse ball mean, pred / gt) and the direction of the brightest diffuse shading (main-light error).
   Env-maps scored: every variant given with --variants except gt_env (paths.envmap(scene, point, variant)), and
                    ldr_pano (the probe panorama used as it is: sRGB decoded, clipped at 1, holes black -- no HDR prediction).
2. INSERTION, per point x view, against the ground-truth render with the object (<point>/<vK>/obj.png), on four regions given by the
   dataset's masks (mask_obj.png, mask_shadow.png, mask_region.png) and the whole image:
   object (occlusion-aware), shadow (pixels the true object darkens), region (object U effect, dilated 15 px), whole image.
   Two composites per variant, both with the linear-space compositor (shadow ratio R1/R0 of the reconstructed mesh, shaped as in the
   method; occlusion mask M from the reconstructed mesh; object pass O):
     truebg  over the TRUE background render (plain.png): isolates lighting + reconstructed geometry from the Gaussian background
     full    over the Gaussian background of the view (paths.background_dir(scene)/<img_name>.png): the deployed chain
   Shadow agreement: the predicted shadow mask is derived from truebg with the same rule as the ground truth (display drop > 2/255,
   2 px blur, outside the object, components >= 150 px) -> IoU with mask_shadow.png; plus the mean ratio of shadow darkening.
   "no_insertion" = plain vs obj.  LPIPS (VGG) on a crop around the region, outside-region pixels copied from the ground truth.
Writes paths.eval_all_dir(tag)/{balls.csv, insert.csv, summary.json}, balls/<scene>__<point>.png and per view
paths.render_root(scene)/<variant>/<point>/<vK>/{truebg.png, full.png}.
Usage: python -m lightharmony3d.evaluation.envmap_eval [--scenes ...] [--variants calibrated gt_env] [--no-lpips] [--tag metrics]"""
import argparse, csv, json, os
import cv2
import numpy as np
import torch

from lightharmony3d import paths
from lightharmony3d.common import LUM, SCENES, psnr, read_exr, read_png, srgb_eotf, srgb_oetf, testpoints, write_png
from lightharmony3d.common import MIN_PX, THR, clean, noise_thr
from lightharmony3d.insertion.composite import composite_v2, shadow_ratio_linear, shape_ratio_v2
from lightharmony3d.evaluation.metrics import compute_lpips

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- balls
def env_dirs(h, w):
    """Panorama / Blender world-texture layout: u = 0.5 looks along +X, azimuth = pi - 2 pi u (Z up); returns unit dirs (h, w, 3) and solid angles"""
    v = (np.arange(h) + 0.5) / h; u = (np.arange(w) + 0.5) / w
    th = np.pi - 2 * np.pi * u; el = np.pi / 2 - np.pi * v
    d = np.stack([np.cos(el)[:, None] * np.cos(th)[None], np.cos(el)[:, None] * np.sin(th)[None], np.repeat(np.sin(el)[:, None], w, 1)], -1)
    return d, (np.cos(el)[:, None] * (np.pi / h) * (2 * np.pi / w)).repeat(w, 1)


_D, _SA = env_dirs(64, 128); _Dt = torch.from_numpy(_D.reshape(-1, 3)).float().to(DEV); _SAt = torch.from_numpy(_SA.reshape(-1)).float().to(DEV)


def ball_geometry(res=96):
    """two orthographic views (from +X looking -X, from -X looking +X): normals and reflection directions of the visible half"""
    g = (np.arange(res) + 0.5) / res * 2 - 1; a, b = np.meshgrid(g, -g); m = a * a + b * b < 0.98
    c = np.sqrt(np.clip(1 - a * a - b * b, 0, 1)); N, Rf = [], []
    for sgn in (1.0, -1.0):                                   # camera on the +X / -X side; image x = right, y = up
        n = np.stack([sgn * c, sgn * a, b], -1)[m]; view = np.array([-sgn, 0.0, 0.0])
        N.append(n); Rf.append(view - 2 * (n @ view)[:, None] * n)
    return np.concatenate(N), np.concatenate(Rf), m


_N, _RF, _BM = ball_geometry(); _Nt = torch.from_numpy(_N).float().to(DEV); _RFt = torch.from_numpy(_RF).float().to(DEV)


def render_balls(env):
    """env: (H, W, 3) display-linear equirect -> dict of (n_pix, 3) arrays"""
    small = cv2.resize(env.astype(np.float32), (128, 64), interpolation=cv2.INTER_AREA)
    L = torch.from_numpy(small.reshape(-1, 3)).to(DEV) * _SAt[:, None]
    diffuse = (torch.clamp(_Nt @ _Dt.T, min=0) @ L) / np.pi
    lobe = torch.clamp(_RFt @ _Dt.T, min=0) ** 50
    silver = (lobe @ L) / (lobe @ _SAt)[:, None]
    mid = cv2.resize(env.astype(np.float32), (512, 256), interpolation=cv2.INTER_AREA)
    az = np.arctan2(_RF[:, 1], _RF[:, 0]); el = np.arcsin(np.clip(_RF[:, 2], -1, 1))
    mx = ((np.pi - az) / (2 * np.pi) % 1.0) * 512 - 0.5; my = (np.pi / 2 - el) / np.pi * 256 - 0.5
    mirror = cv2.remap(mid, mx.astype(np.float32)[None], my.astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[0]
    return {"diffuse": diffuse.cpu().numpy(), "silver": silver.cpu().numpy(), "mirror": mirror}


def ball_metrics(p, g):
    rmse = float(np.sqrt(np.mean((p - g) ** 2)))
    a = float((p * g).sum() / max((p * p).sum(), 1e-12)); si = float(np.sqrt(np.mean((a * p - g) ** 2)))
    npn, ng = np.linalg.norm(p, axis=1), np.linalg.norm(g, axis=1); ok = (npn > 1e-6) & (ng > 1e-6)
    ang = float(np.degrees(np.arccos(np.clip((p[ok] * g[ok]).sum(1) / (npn[ok] * ng[ok]), -1, 1))).mean()) if ok.any() else float("nan")
    return rmse, si, ang, a


def main_light_dir(diffuse):
    lum = diffuse @ LUM; return _N[int(np.argmax(lum))]


def load_env(path, scale=1.0):
    e = read_exr(path)[..., :3] * scale
    return cv2.resize(e, (1024, 512), interpolation=cv2.INTER_AREA) if e.shape[:2] != (512, 1024) else e


def ball_image(balls, key, gain=1.0):
    """the two views side by side as an sRGB image (for visual inspection)"""
    res = _BM.shape[0]; n = int(_BM.sum()); out = np.zeros((res, 2 * res, 3), np.float32)
    for k in range(2):
        im = np.zeros((res, res, 3), np.float32); im[_BM] = balls[key][k * n:(k + 1) * n]; out[:, k * res:(k + 1) * res] = im
    return srgb_oetf(out * gain)


# ----------------------------------------------------------------------------- insertion
def premult_over(bg_lin, rgba_lin):
    """Cycles film-transparent EXR is premultiplied: out = rgb + (1 - alpha) * bg"""
    return rgba_lin[..., :3] + (1.0 - rgba_lin[..., 3:4]) * bg_lin


def crop_box(mask, pad=24):
    ys, xs = np.where(mask); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return max(y0 - pad, 0), min(y1 + pad, mask.shape[0]), max(x0 - pad, 0), min(x1 + pad, mask.shape[1])


def shadow_mask(plain_disp, comp_disp, mo, thr=THR):
    """the rule that produced the ground-truth shadow masks of the dataset, applied to any composite (thr: the view's noise-aware threshold map)"""
    near = cv2.dilate(mo.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    d = cv2.GaussianBlur(((plain_disp - comp_disp) @ LUM).astype(np.float32), (0, 0), 2.0)
    return clean((d > thr) & ~near, MIN_PX), d


def compose(R0, R1, O, M, bg_disp):
    S = shape_ratio_v2(shadow_ratio_linear(R0, R1, max_ratio=4.0), gamma=0.9, min_ratio=0.15, strength=0.9)
    al = O[..., 3]; S = S * (1 - al[..., None]) + al[..., None]
    Odisp = np.concatenate([srgb_oetf(O[..., :3] / np.maximum(al[..., None], 1e-6)), al[..., None]], -1)   # straight alpha, display transform
    return composite_v2(S, bg_disp, Odisp, M, obj_alpha=al)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scenes", nargs="*", default=SCENES); ap.add_argument("--variants", nargs="+", default=["calibrated", "gt_env"])
    ap.add_argument("--no-lpips", action="store_true"); ap.add_argument("--tag", default="metrics", help="name of the output folder (paths.eval_all_dir(tag))")
    ap.add_argument("--balls-only", action="store_true", help="env-map metrics only (skip the insertion composites)")
    ap.add_argument("--gt-file", default="envmap.exr", help="ground-truth env-map file in paths.gt_point_dir(scene, point) (envmap.exr = at the insertion position)")
    a = ap.parse_args()
    md = paths.eval_all_dir(a.tag); os.makedirs(f"{md}/balls", exist_ok=True)
    env_names = [v for v in a.variants if v != "gt_env"] + ["ldr_pano"]
    brow, irow = [], []
    for scene in a.scenes:
        tp = testpoints(scene); k = 2.0 ** tp["exposure_ev"]
        for P in tp["points"]:
            od = paths.gt_point_dir(scene, P['name']); pid = f"{scene}__{P['name']}"
            lab = P["labels"]; direct = any(l.get("visible", False) for l in lab["lights"]) if lab["lights"] else None
            base = {"scene": scene, "point": P["name"], "object": P["object"], "support": P["on"], "direct_light_visible": direct, "n_cams": lab["n_input_cameras_seeing"]}
            # ---- 1. env-maps
            if os.path.exists(f"{od}/{a.gt_file}"):
                gt_env = load_env(f"{od}/{a.gt_file}", k); gb = render_balls(gt_env); gdir = main_light_dir(gb["diffuse"]); envs = {}
                for v in a.variants:
                    p = paths.envmap(scene, P['name'], v)
                    if v != "gt_env" and os.path.exists(p): envs[v] = load_env(p)
                pano = f"{paths.probe_dir(scene, P['name'])}/panorama.png"
                if os.path.exists(pano): envs["ldr_pano"] = srgb_eotf(cv2.resize(read_png(pano)[..., :3], (1024, 512), interpolation=cv2.INTER_AREA))
                strips = {"gt": gb}
                for v, e in envs.items():
                    b = render_balls(e); strips[v] = b; r = dict(base, env=v)
                    for key in ("diffuse", "silver", "mirror"):
                        rm, si, ang, sc = ball_metrics(b[key], gb[key]); r.update({f"{key}_rmse": rm, f"{key}_sirmse": si, f"{key}_ang": ang})
                    r["light_ratio"] = float(b["diffuse"].mean() / max(gb["diffuse"].mean(), 1e-9))
                    r["main_dir_err_deg"] = float(np.degrees(np.arccos(np.clip(main_light_dir(b["diffuse"]) @ gdir, -1, 1))))
                    lum_e, lum_g = e @ LUM, gt_env @ LUM
                    r["peak"], r["gt_peak"] = float(lum_e.max()), float(lum_g.max()); r["log_corr"] = float(np.corrcoef(np.log(lum_e + 1e-3).ravel(), np.log(lum_g + 1e-3).ravel())[0, 1])
                    brow.append(r)
                if envs:
                    gain = 0.5 / max(float(gb["diffuse"].mean()), 1e-6)
                    order = ["gt"] + [v for v in env_names if v in strips]
                    write_png(f"{md}/balls/{pid}.png", np.vstack([np.hstack([ball_image(strips[v], key, gain if key == "diffuse" else min(gain, 4.0)) for key in ("diffuse", "silver", "mirror")]) for v in order]))
            # ---- 2. insertion, per view
            for c in ([] if a.balls_only else (P.get("cameras") or [P["camera"]])):
                vk = c["img_name"].split("_")[-1]; gd = f"{od}/{vk}"
                if not os.path.exists(f"{gd}/mask_region.png"): continue
                gt_disp, plain_disp = read_png(f"{gd}/obj.png")[..., :3], read_png(f"{gd}/plain.png")[..., :3]
                gt_lin = read_exr(f"{gd}/obj.exr")[..., :3] * k
                mo = read_png(f"{gd}/mask_obj.png") > 0.5; msh = read_png(f"{gd}/mask_shadow.png") > 0.5; mrg = read_png(f"{gd}/mask_region.png") > 0.5
                vb = dict(base, view=vk, blocked=c.get("blocked_frac"))
                y0, y1, x0, x1 = crop_box(mrg)

                def scores(comp, tag):
                    out = {f"{tag}region_psnr": psnr(comp, gt_disp, mrg), f"{tag}obj_psnr": psnr(comp, gt_disp, mo), f"{tag}shadow_psnr": psnr(comp, gt_disp, msh) if msh.any() else float("nan"),
                           f"{tag}whole_psnr": psnr(comp, gt_disp)}
                    if not a.no_lpips:
                        pc = np.where(mrg[..., None], comp, gt_disp)[y0:y1, x0:x1]; out[f"{tag}region_lpips"] = compute_lpips(pc.astype(np.float32), gt_disp[y0:y1, x0:x1].astype(np.float32))
                    return out
                irow.append(dict(vb, variant="no_insertion", **scores(plain_disp, ""), gt_shadow_px=int(msh.sum())))
                bgp = f"{paths.background_dir(scene)}/{c['img_name']}.png"
                for v in a.variants:
                    pd = f"{paths.render_root(scene)}/{v}/{P['name']}/{vk}"; mp = f"{paths.render_root(scene)}/_mask/{P['name']}/{vk}/M_alpha.png"
                    if not (os.path.exists(f"{pd}/R1.exr") and os.path.exists(mp)): continue
                    R0, R1, O = read_exr(f"{pd}/R0.exr"), read_exr(f"{pd}/R1.exr"), read_exr(f"{pd}/O.exr"); M = read_png(mp)
                    tb = compose(R0, R1, O, M, plain_disp); write_png(f"{pd}/truebg.png", tb)
                    r = dict(vb, variant=v, **scores(tb, ""))
                    thr = noise_thr(plain_disp, f"{gd}/plain_seed1.exr", tp["exposure_ev"])
                    psh, dpred = shadow_mask(plain_disp, tb, mo, thr)
                    _, dgt = shadow_mask(plain_disp, gt_disp, mo, thr)
                    r["shadow_iou"] = float((psh & msh).sum() / max((psh | msh).sum(), 1)) if msh.sum() >= MIN_PX else float("nan")
                    r["shadow_depth_ratio"] = float(dpred[msh].mean() / max(dgt[msh].mean(), 1e-6)) if msh.sum() >= MIN_PX else float("nan")
                    r["gt_shadow_px"], r["pred_shadow_px"] = int(msh.sum()), int(psh.sum())
                    vis = mo & (M > 0.5)
                    r["object_brightness_ratio"] = float((srgb_eotf(tb) @ LUM)[vis].mean() / max((gt_lin @ LUM)[vis].mean(), 1e-9)) if vis.any() else float("nan")
                    r["hidden_by_recon_mesh_pct"] = 100 * float(1 - np.minimum(M, O[..., 3])[mo].sum() / max(O[..., 3][mo].sum(), 1e-6)) if mo.any() else float("nan")
                    if os.path.exists(bgp):
                        bg = read_png(bgp)[..., :3]; fu = compose(R0, R1, O, M, bg); write_png(f"{pd}/full.png", fu)
                        r.update(scores(fu, "full_")); r["bg_psnr_3dgs"] = psnr(bg, plain_disp)
                    irow.append(r)
        print(f"{scene}: {sum(r['scene'] == scene for r in brow)} env rows, {sum(r['scene'] == scene for r in irow)} insertion rows", flush=True)

    def dump(rows, path):
        keys = []
        for r in rows:
            for kk in r:
                if kk not in keys: keys.append(kk)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    dump(brow, f"{md}/balls.csv"); dump(irow, f"{md}/insert.csv")

    def agg(rows, key, by):
        out = {}
        for r in rows:
            v = r.get(key)
            if v is None or (isinstance(v, float) and np.isnan(v)): continue
            out.setdefault(tuple(r[b] for b in by), []).append(v)
        return {"|".join(map(str, kk)): {"mean": float(np.mean(v)), "median": float(np.median(v)), "n": len(v)} for kk, v in out.items()}

    bk = [c for c in brow[0] if c.endswith(("_rmse", "_sirmse", "_ang")) or c in ("light_ratio", "main_dir_err_deg", "log_corr", "peak", "gt_peak")] if brow else []
    ik = [c for c in dict.fromkeys(kk for r in irow for kk in r) if c.endswith(("_psnr", "_lpips")) or c in ("shadow_iou", "shadow_depth_ratio", "object_brightness_ratio", "hidden_by_recon_mesh_pct", "bg_psnr_3dgs")]
    summary = {"balls_by_scene": {c: agg(brow, c, ("scene", "env")) for c in bk}, "balls_all": {c: agg(brow, c, ("env",)) for c in bk},
               "insert_by_scene": {c: agg(irow, c, ("scene", "variant")) for c in ik}, "insert_all": {c: agg(irow, c, ("variant",)) for c in ik},
               "insert_by_direct": {c: agg(irow, c, ("direct_light_visible", "variant")) for c in ik}, "balls_by_direct": {c: agg(brow, c, ("direct_light_visible", "env")) for c in bk}}
    json.dump(summary, open(f"{md}/summary.json", "w"), indent=1)
    print("\nENV-MAP vs ground-truth env-map at the insertion position (mean over points; display-linear units)")
    print(f"{'scene':14s} {'env':11s} {'n':>3s} {'dif RMSE':>9s} {'dif si':>7s} {'dif ang':>8s} {'sil si':>7s} {'mir si':>7s} {'light x':>8s} {'dir err':>8s}")
    for s in a.scenes + ["ALL"]:
        for v in env_names:
            rs = [r for r in brow if (s == "ALL" or r["scene"] == s) and r["env"] == v]
            if not rs: continue
            m = lambda c: np.mean([r[c] for r in rs])
            print(f"{s:14s} {v:15s} {len(rs):3d} {m('diffuse_rmse'):9.4f} {m('diffuse_sirmse'):7.4f} {m('diffuse_ang'):8.2f} {m('silver_sirmse'):7.4f} {m('mirror_sirmse'):7.4f} {np.median([r['light_ratio'] for r in rs]):8.2f} {np.median([r['main_dir_err_deg'] for r in rs]):8.1f}")
    print("\nINSERTION (per view; truebg = composite over the true background, full = over the Gaussian background)")
    print(f"{'scene':14s} {'variant':13s} {'n':>3s} {'region':>7s} {'object':>7s} {'shadow':>7s} {'whole':>7s} {'LPIPS':>6s} {'obj x':>6s} {'sh IoU':>7s} {'sh depth':>8s} {'full reg':>8s} {'full whole':>10s} {'hidden %':>8s}")
    for s in a.scenes + ["ALL"]:
        for v in ["no_insertion"] + a.variants:
            rs = [r for r in irow if (s == "ALL" or r["scene"] == s) and r["variant"] == v]
            if not rs: continue
            def m(c, f=np.mean):
                x = [r[c] for r in rs if r.get(c) is not None and not (isinstance(r.get(c), float) and np.isnan(r[c]))]
                return f(x) if x else float("nan")
            print(f"{s:14s} {v:15s} {len(rs):3d} {m('region_psnr'):7.2f} {m('obj_psnr'):7.2f} {m('shadow_psnr'):7.2f} {m('whole_psnr'):7.2f} {m('region_lpips'):6.3f} {m('object_brightness_ratio', np.median):6.2f} "
                  f"{m('shadow_iou'):7.2f} {m('shadow_depth_ratio', np.median):8.2f} {m('full_region_psnr'):8.2f} {m('full_whole_psnr'):10.2f} {m('hidden_by_recon_mesh_pct'):8.1f}")
    print("->", md)


if __name__ == "__main__":
    main()
