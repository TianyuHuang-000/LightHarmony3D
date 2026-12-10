#!/usr/bin/env python
"""Light calibration of the generated environment maps (entry point of the released method): the lobe fit of optimize.py with an adaptive
photo-pixel radius, a held-out gate for lights found by the photo scan, and relocation of lights that lie in the completed region.
Colour is not fitted (run without --opt-color).  Every option of optimize.py is passed through; optimize.fit is replaced by fit_radapt.

Radius rule (per item, from the dominant light: direction w, depth t0 = mesh hit of the probe's ray along w; mesh only, scene units):
  reach  = --reach-pct percentile of the distance from the probe at which the mesh within r_min of the probe lands its cast shadows under that
           light (rays along -w if the light is far / its ray escapes, else from the light point p0 + w t0 through each vertex; landing on a
           front face after > 0.1 unit of travel)  -> lower light / taller nearby geometry = farther shadows
  cap    = none for far lights (fitted mode far; before any fit: the probe ray along w escapes), else max(r_min, t0 tan(--angle-cap)):
           the emitter is observed from the probe only, so it is trusted within --angle-cap as seen from the light
  r      = clip(reach, r_min, cap),  r_min = --radius (1 m)
Iteration: guess (log-HDR cluster; no-cluster items: the photo scan at r_min) -> r -> fit -> r from the fitted dominant light -> refit while r
moves by > --r-tol (at most --rounds fits).  Pixels: r > 1.05 r_min -> half of --max-px from d < r_min and half from r_min <= d < r (crc32
draws), else the usual single draw.  No-cluster items: photo scan (--scan-n directions x 12 energies, one far --scan-size deg lobe, used if
the data loss drops >= --scan-min-gain) on the selected pixels, then the lobe optimiser; cluster items: the lobe fit (optimize.fit).
--radius-mode fixed = the same pipeline with r = r_min.
--cap-mode hit: cap whenever the probe ray towards the light hits the mesh (window glass, the lamp), whatever the fitted near / far mode.
--gate holdout: no-cluster items scan + fit on ~70 % of the views and keep the light only if the held-out views' loss drops >= --min-val-gain.
--reloc-completed: log-HDR lights mostly in the completed (unobserved) part of the panorama get their direction re-picked by the photos; the
fit runs from the original and from the re-picked light and the lower data loss wins.
Pixels: core.gather restricted to the probes of the run's items (+ image row / col of each pixel), gathered again if r outgrows it.
Usage: python -m lightharmony3d.calibration.calibrate --radius-mode adaptive --set lb_all|syncom --manifest <items.json> [--ids ...] \
         <optimize options> --apply --variant <name> --tag <records subdir>
The settings of the released method are in scripts/calibrate.sh."""
import argparse, copy, json, os, sys, zlib

import numpy as np  # noqa: E402
import torch  # noqa: E402
import cv2  # noqa: E402

from lightharmony3d import paths  # noqa: E402

pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)          # --radius (optimize) must not abbreviate --radius-mode
pre.add_argument("--radius-mode", choices=["fixed", "adaptive"], default="fixed")
pre.add_argument("--angle-cap", type=float, default=45.0); pre.add_argument("--reach-pct", type=float, default=90.0)
pre.add_argument("--rounds", type=int, default=3); pre.add_argument("--r-tol", type=float, default=0.15)
pre.add_argument("--scan-n", type=int, default=600); pre.add_argument("--scan-size", type=float, default=4.0); pre.add_argument("--scan-min-gain", type=float, default=0.01)
pre.add_argument("--alb-mode", choices=["mvi", "global", "photo_chroma", "absolute"], default="mvi",
                 help="albedo in the photo loss (core.alb_groups), for ablations; mvi = the default rule")
pre.add_argument("--item-views", action="store_true",
                 help="a manifest item's 'calib_views' (MVInverse view names) limits its photos (calibration with fewer captured views)")
pre.add_argument("--save-px", default=None, help="dir: <id>.npz with the final round's pixels (view, image row / col, ring), for inspection")
# --cap-mode / --gate: the defaults keep the simpler behaviour (cap only lights fitted as near; no held-out gate)
pre.add_argument("--cap-mode", choices=["near-only", "hit"], default="near-only",
                 help="hit: cap max(r_min, t0 tan(angle)) whenever the probe's ray towards the light hits the mesh (window glass, the lamp), whatever "
                      "the fitted near / far mode; only escaping rays are uncapped (e.g. a window 1.69 m away: an uncapped 2.44 m radius let the light drift 27 deg)")
pre.add_argument("--gate", choices=["fit1", "holdout"], default="fit1",
                 help="holdout (scan only when the log HDR found no light AND the photos say a light is missing): no-cluster items split "
                      "their views by crc32(id|view) (--holdout held out), scan + fit on the rest, keep the light only if the "
                      "held-out loss (generated map vs generated map + fitted light, same per-material median-removed log residual) drops >= --min-val-gain")
pre.add_argument("--holdout", type=float, default=0.3); pre.add_argument("--min-val-gain", type=float, default=0.05)
# lights in the completed region; near candidates in the photo scan
pre.add_argument("--reloc-completed", action="store_true",
                 help="log-HDR lights with >= 50 %% of their above-white energy in the COMPLETED (unobserved, alpha < 0.5) part of the panorama: the photos "
                      "re-pick their direction among the directions that could hold a light (clipped or unobserved, core.unmeasured_mask) by a "
                      "scan at r_min (base without those lights); then the lobe fit runs from the original lights AND from the re-picked one on the "
                      "same pixels, the lower data loss wins")
pre.add_argument("--scan-near", action="store_true", help="the photo scan tries every candidate as a near light (lifted to the mesh) as well as a far one")
pre.add_argument("--split-all", action="store_true", help="every item (also log-HDR-cluster ones) fits on the ~70 %% non-held-out views only, so the held-out views "
                 "can compare several generation seeds of one point; the held-out GATE still applies to no-cluster items only")
SA_, REST = pre.parse_known_args()
_p2 = argparse.ArgumentParser(add_help=False, allow_abbrev=False); _p2.add_argument("--manifest", default=None); _p2.add_argument("--ids", nargs="*", default=None)
_A2, _ = _p2.parse_known_args(REST)
from lightharmony3d.calibration import core as C  # noqa: E402
C.ALB_MODE = SA_.alb_mode                                          # albedo ablations; default mvi
from lightharmony3d.calibration import optimize as O  # noqa: E402

_init0 = C.SCScene.__init__


def _init(self, scene):                                            # SynCom: the fourth object (bottle) has its own panorama position
    _init0(self, scene)
    p = f"{paths.syncom_probe_dir(scene, 'bottle')}/alpha_render.json"
    if os.path.exists(p): self.probes["bottle"] = np.array(json.load(open(p))["position"], float)


C.SCScene.__init__ = _init
_fit0 = O.fit
NEEDED = {}                                                        # scene -> probe names of this run's items
if _A2.manifest:
    for it in json.load(open(_A2.manifest)):
        if not _A2.ids or it["id"] in _A2.ids: NEEDED.setdefault(it["scene"], set()).add(it["point"])
GCACHE, VCACHE = {}, {}


def gather_rc(S, M, rmax, stride=2):
    """core.gather (same filters, same order) on this run's probes only, + image row / col per pixel"""
    names = json.load(open(f"{S.mvi}/views.json"))["names"]
    keepp = NEEDED.get(S.scene) or set(S.probes); P = np.stack([v for k, v in S.probes.items() if k in keepp])
    cols = {k: [] for k in ("pos", "n", "y", "rgb", "alb", "view", "r", "c")}; nv = 0
    for vi, nm in enumerate(names):
        st = os.path.splitext(nm)[0]; mv = f"{S.mvi}/{st}"
        if not os.path.exists(f"{mv}_albedo.exr"): continue
        alb = C.read_exr(f"{mv}_albedo.exr"); rough = C.read_exr(f"{mv}_roughness.exr"); metal = C.read_exr(f"{mv}_metallic.exr")
        rough = rough if rough.ndim == 2 else rough[..., 0]; metal = metal if metal.ndim == 2 else metal[..., 0]
        c = S.cams[nm]; h, w = alb.shape[:2]; sx, sy = w / c["width"], h / c["height"]
        png = cv2.imread(S.photo(nm), cv2.IMREAD_COLOR)[..., ::-1]
        clip = cv2.resize(S.clipped(png).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0
        lin = cv2.resize(S.linear(png.astype(np.float32) / 255.0).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        fx, fy = c["fx"] * sx, c["fy"] * sy; cx, cy = (c["cx"] + 0.5) * sx - 0.5, (c["cy"] + 0.5) * sy - 0.5
        vv, uu = np.mgrid[0:h:stride, 0:w:stride]
        d = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones(uu.shape)], -1) @ np.array(c["rotation"], float).T
        d /= np.linalg.norm(d, axis=-1, keepdims=True); t = np.array(c["position"], float)
        th, pid, uv = M.cast(np.broadcast_to(t, d.shape).reshape(-1, 3), d.reshape(-1, 3), full=True)
        th = th.reshape(uu.shape); ok = np.isfinite(th)
        tt = np.where(ok, th, 0).astype(np.float32); k3 = np.ones((3, 3), np.uint8)
        ok &= (cv2.dilate(tt, k3) - cv2.erode(tt, k3)) < 0.03 * np.where(ok, th, 1.0)
        pos = t + d * np.where(ok, th, 0)[..., None]
        n = np.zeros(pos.shape); fl = ok.ravel(); n.reshape(-1, 3)[fl] = M.normals(pid[fl], uv[fl])
        n[(n * d).sum(-1) > 0] *= -1; facing = -(n * d).sum(-1)
        near = np.min(np.linalg.norm(pos[:, :, None, :] - P[None, None], axis=-1), axis=-1) < rmax
        sub = lambda im: im[::stride, ::stride]  # noqa: E731
        y = sub(lin) @ C.LUM
        keep = ok & near & (facing > 0.15) & ~sub(clip) & (y > 0.003) & (sub(rough) >= 0.2) & (sub(metal) <= 0.5)
        for k_, v_ in (("pos", pos), ("n", n), ("y", y), ("rgb", sub(lin)), ("alb", sub(alb)), ("r", vv), ("c", uu)): cols[k_].append(v_[keep])
        cols["view"].append(np.full(int(keep.sum()), vi)); nv += 1
    px = {k: np.concatenate(v) for k, v in cols.items()}
    print(f"[{S.scene}] {nv} MVInverse views, {len(px['y'])} candidate pixels within {rmax:.3f} units of {sorted(keepp)}", flush=True)
    GCACHE[S.scene] = (rmax, px)
    return px


C.gather = gather_rc


def pixels(S, M, rmax):
    if S.scene in GCACHE and GCACHE[S.scene][0] >= rmax: return GCACHE[S.scene][1]
    return gather_rc(S, M, rmax)


def radius_rule(S, M, p0, w, mode, r_min):
    """(r, info) for the dominant light: direction w, fitted mode ('near' / 'far' / None before any fit)"""
    unit = S.unit; w = np.asarray(w, float); w = w / np.linalg.norm(w)
    t0 = float(M.cast(p0[None], w[None])[0]); far = (mode == "far") or not np.isfinite(t0)
    if S.mesh_path not in VCACHE:
        import open3d as o3d; VCACHE[S.mesh_path] = np.asarray(o3d.io.read_triangle_mesh(S.mesh_path).vertices)  # noqa: E702
    V = VCACHE[S.mesh_path]; q = V[np.linalg.norm(V - p0, axis=1) < r_min * unit]
    if len(q) > 20000: q = q[np.random.default_rng(0).choice(len(q), 20000, replace=False)]
    if far: d = np.repeat(-w[None], len(q), 0)
    else: d = q - (p0 + w * t0); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    o = q + d * 0.002 * unit
    rr = M.rc.cast_rays(M.o3d.core.Tensor(np.concatenate([o, d], -1).astype(np.float32)))
    th = rr["t_hit"].numpy(); nh = rr["primitive_normals"].numpy()
    cast = np.isfinite(th) & (th > 0.1 * unit) & ((nh * d).sum(-1) < 0)
    reach = float(np.percentile(np.linalg.norm(o[cast] + d[cast] * th[cast, None] - p0, axis=1), SA_.reach_pct)) / unit if cast.any() else r_min
    uncapped = (not np.isfinite(t0)) if SA_.cap_mode == "hit" else far
    cap = float("inf") if uncapped else max(r_min, t0 / unit * np.tan(np.radians(SA_.angle_cap)))
    r = float(np.clip(reach, r_min, cap))
    el = float(np.degrees(np.arcsin(np.clip(w[2], -1, 1)))); az = float(np.degrees(np.arctan2(w[1], w[0])))
    return r, dict(az_el=[round(az, 1), round(el, 1)], depth=None if not np.isfinite(t0) else round(t0 / unit, 3), far=bool(far), mode=mode,
                   reach=round(reach, 3), cap=None if not np.isfinite(cap) else round(cap, 3), r=round(r, 3), n_cast=int(cast.sum()), n_occ=int(len(q)))


def select(it, S, px, r, r_min, max_px):
    p0 = S.probes[it["point"]]; d = np.linalg.norm(px["pos"] - p0, axis=1) / S.unit
    rng = np.random.default_rng(zlib.crc32(it["id"].encode()))
    if r <= 1.05 * r_min:
        sel = np.where(d < r_min)[0]
        if len(sel) > max_px: sel = np.sort(rng.choice(sel, max_px, replace=False))
        return sel, np.zeros(len(sel), bool)
    a_, b_ = np.where(d < r_min)[0], np.where((d >= r_min) & (d < r))[0]
    nb = min(len(b_), max_px // 2); na = min(len(a_), max_px - nb); nb = min(len(b_), max_px - na)
    sa = np.sort(rng.choice(a_, na, replace=False)) if len(a_) > na else a_
    sb = np.sort(rng.choice(b_, nb, replace=False)) if len(b_) > nb else b_
    sel = np.sort(np.concatenate([sa, sb])); return sel, np.isin(sel, sb)


def dir_pix(v, h, w):
    """unit direction -> (row, col) of the env map (core.env_dirs layout: u = (pi - az) / 2 pi, v = (pi/2 - el) / pi)"""
    az = np.arctan2(v[..., 1], v[..., 0]); el = np.arcsin(np.clip(v[..., 2], -1, 1))
    return np.clip(((np.pi / 2 - el) / np.pi * h).astype(int), 0, h - 1), np.clip(((np.pi - az) / (2 * np.pi) * w).astype(int) % w, 0, w - 1)


def scan_seed(it, S, M, pxs, a, dev, allowed=None, remove=None):
    """photo scan for a light the log HDR missed, on the given pixels (all of them): every candidate direction (O_fib) x 12 energies as one
    --scan-size deg lobe added to the generated map, best data loss wins; returns (syn cluster or None, info, Mt, vis, Mb).
    allowed: env-resolution bool mask, candidates restricted to it; remove: env pixels whose above-white part leaves the base (re-picked lights)"""
    p0 = S.probes[it["point"]]; env = C.read_exr(it["src"])[..., :3].astype(np.float64); h, w = env.shape[:2]
    D, SA = C.env_dirs(h, w); A = np.minimum(env, 1.0); B = np.maximum(env - 1.0, 0.0)
    if remove is not None: B = B * (~remove)[..., None]
    x, nrm, y, alb = pxs["pos"], pxs["n"], pxs["y"], np.maximum(pxs["alb"], 1e-4)
    f = h // a.res; Ag, SAg = C.area_down(A, SA, f); Bg, _ = C.area_down(B, SA, f); Dg, _ = C.env_dirs(*SAg.shape)
    Dg, SAg, Ag, Bg = Dg.reshape(-1, 3), SAg.reshape(-1), Ag.reshape(-1, 3), Bg.reshape(-1, 3)
    T = lambda z, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(z), dtype=dt, device=dev)  # noqa: E731
    Mt, vis = O.transport(M, p0, x, nrm, Dg, SAg, S.unit, dev)
    Mb = O.transport_near(M, p0, x, nrm, Dg, SAg, S.unit, dev) if a.transport == "near_far" else Mt
    E0 = (Mb @ T(Ag + Bg, torch.float16)).float()
    if C.ALB_MODE != "mvi": alb, gr = C.alb_groups(alb, pxs["rgb"], min(8, max(2, len(y) // 400)))   # albedo ablations
    albt, lyt, lum = T(alb), T(np.log(y)), T(C.LUM)
    if C.ALB_MODE == "mvi":                                        # default albedo rule
        groups = [torch.as_tensor(g, device=dev) for g in C.kmeans_groups((alb / alb.sum(-1, keepdims=True))[:, :2], min(8, max(2, len(y) // 400)))]
    else: groups = None if gr is None else [torch.as_tensor(g, device=dev) for g in gr]
    grouped = lambda r: C.grouped_l1(r, groups)  # noqa: E731

    def data_loss(E):                                              # colour not fitted (no --opt-color) -> luminance term only, as optimize
        P = albt * E / np.pi; return grouped(lyt - torch.log(torch.clamp(P @ lum, min=1e-8)))
    cand = np.asarray(O_fib(SA_.scan_n, a.min_elev)); n_all = len(cand)
    if allowed is not None:
        rr, cc = dir_pix(cand, h, w); ok = allowed[rr, cc]
        if ok.sum() >= 20: cand = cand[ok]
    cand = list(cand)
    with torch.no_grad():
        loss0 = float(data_loss(E0)); mu = T(np.stack(cand)); lam = 1.0 / np.radians(SA_.scan_size) ** 2
        wg = torch.exp(lam * (mu @ T(Dg).T) - lam); wg = wg / (wg * T(SAg)).sum(-1, keepdim=True)
        etot = float(((env @ C.LUM) * SA).sum()); ks = 2.0 ** np.arange(-4, 8); white = T(np.ones(3))
        tables = {}
        for mname, Mx in (("far", Mt), ("near", Mb)) if SA_.scan_near else (("far", Mt),):
            G = (Mx @ wg.T.half()).float(); table = np.full((len(cand), len(ks)), np.nan)
            for j, kk in enumerate(ks):
                for c0 in range(0, len(cand), 64):
                    g = G[:, c0:c0 + 64].T; table[c0:c0 + len(g), j] = data_loss(E0[None] + (kk * etot) * g[..., None] * white).cpu().numpy()
            tables[mname] = table
    mname = min(tables, key=lambda k_: np.nanmin(tables[k_])); table = tables[mname]
    ci, kj = np.unravel_index(np.nanargmin(table), table.shape); gain = 1 - float(table[ci, kj]) / loss0
    v = np.asarray(cand[ci], float); az_el = [round(float(np.degrees(np.arctan2(v[1], v[0]))), 1), round(float(np.degrees(np.arcsin(v[2]))), 1)]
    info = dict(loss_v4=loss0, best_gain=round(gain, 4), best_az_el=az_el, best_e_x_total=float(ks[kj]), best_mode=mname, n_cand=len(cand), n_cand_all=int(n_all),
                gains_by_mode={k_: round(1 - float(np.nanmin(t_)) / loss0, 4) for k_, t_ in tables.items()}, used=bool(gain >= SA_.scan_min_gain))
    syn = dict(mu=v, e=float(ks[kj] * etot), chroma=np.ones(3), lam=float(lam), mask=np.zeros((h, w), bool), elev=az_el[1], n_px=0) if info["used"] else None
    return syn, info, Mt, vis, Mb


def O_fib(n, min_elev):
    k = np.arange(4 * n) + 0.5; z = 1 - 2 * k / (4 * n); r = np.sqrt(1 - z ** 2); ph = np.pi * (1 + 5 ** 0.5) * k
    d = np.stack([r * np.cos(ph), r * np.sin(ph), z], -1); d = d[d[:, 2] > np.sin(np.radians(min_elev))]
    return d[np.linspace(0, len(d) - 1, min(n, len(d))).astype(int)]


def one_round(it, S, M, pxs, a2, dev, has_cluster):
    if has_cluster:
        res, prep = _fit0(it, S, M, pxs, a2, dev); return res, prep, None
    syn, info, Mt, vis, Mb = scan_seed(it, S, M, pxs, a2, dev)
    if syn is None:
        res, prep = _fit0(it, S, M, pxs, a2, dev); return res, prep, info               # -> status no_cluster, generated map kept
    env = C.read_exr(it["src"])[..., :3]; h, w = env.shape[:2]; D, SA = C.env_dirs(h, w); eB = float(((np.maximum(env - 1.0, 0.0) @ C.LUM) * SA).sum())
    c0_, t0_, n0_ = O.clusters, O.transport, O.transport_near
    O.clusters = lambda *x, **k: ([syn], np.zeros((h, w), bool), eB)
    O.transport = lambda *x, **k: (Mt, vis); O.transport_near = lambda *x, **k: Mb
    try: res, prep = _fit0(it, S, M, pxs, a2, dev)
    finally: O.clusters, O.transport, O.transport_near = c0_, t0_, n0_
    return res, prep, info


def dominant(res):
    b = res["best"]; i = int(np.argmax(b["e"])); return np.array(b["mu"][i], float), b["modes"][i]


def completed_lights(it, env, D, SA, cl):
    """indices of log-HDR lights with >= 50 % of their above-white energy in the panorama's unobserved (completed) part, and that part's mask"""
    h, w = env.shape[:2]; al = cv2.imread(it["alpha"], cv2.IMREAD_GRAYSCALE)
    un = cv2.resize(al, (w, h), interpolation=cv2.INTER_NEAREST) < 128; B = np.maximum(env - 1.0, 0.0); out = []
    for j, c in enumerate(cl):
        wB = (B[c["mask"]] @ C.LUM) * SA[c["mask"]]
        if wB.sum() > 0 and float((wB * un[c["mask"]]).sum() / wB.sum()) >= 0.5: out.append(j)
    return out


def reloc_round(it, S, M, pxs, a2, dev, keep, syn, cover, eB):
    """the lobe fit twice on the same pixels / transport tables: from the original log-HDR lights and with the completed ones replaced by the
    photo-picked light; returns (res, prep, info) of the lower data loss"""
    p0 = S.probes[it["point"]]; env = C.read_exr(it["src"])[..., :3]; h, w = env.shape[:2]
    f = h // a2.res; SAg = C.area_down(np.zeros((h, w, 1)), C.env_dirs(h, w)[1], f)[1]; Dg = C.env_dirs(*SAg.shape)[0].reshape(-1, 3); SAg = SAg.reshape(-1)
    Mt, vis = O.transport(M, p0, pxs["pos"], pxs["n"], Dg, SAg, S.unit, dev)
    Mb = O.transport_near(M, p0, pxs["pos"], pxs["n"], Dg, SAg, S.unit, dev) if a2.transport == "near_far" else Mt
    c0_, t0_, n0_ = O.clusters, O.transport, O.transport_near
    O.transport = lambda *x, **k: (Mt, vis); O.transport_near = lambda *x, **k: Mb
    try:
        res_o, prep_o = _fit0(it, S, M, pxs, a2, dev)
        O.clusters = lambda *x, **k: (keep + [syn], cover, eB)
        res_r, prep_r = _fit0(it, S, M, pxs, a2, dev)
    finally: O.clusters, O.transport, O.transport_near = c0_, t0_, n0_
    del Mt, Mb; torch.cuda.empty_cache()
    do = res_o["best"]["data"] if res_o.get("status") == "ok" else float("inf"); dr = res_r["best"]["data"] if res_r.get("status") == "ok" else float("inf")
    info = dict(data_original=do, data_relocated=dr, chosen="relocated" if dr < do else "original")
    return (res_r, prep_r, info) if dr < do else (res_o, prep_o, info)


def view_split(it, S, px_all, r):
    """held-out split: views with surface within r of the probe, crc32(id|view) < --holdout -> held out (fallback: the first third)"""
    p0 = S.probes[it["point"]]; near = np.linalg.norm(px_all["pos"] - p0, axis=1) < r * S.unit
    views = np.unique(px_all["view"][near])
    held = np.array([zlib.crc32(f"{it['id']}|{int(v)}".encode()) % 1000 < 1000 * SA_.holdout for v in views], bool)
    if len(views) and (held.all() or not held.any()): held[: max(1, len(views) // 3)] = True; held[max(1, len(views) // 3):] = False
    return np.isin(px_all["view"], views[held]), int(len(views)), int(held.sum())


def val_gain(it, S, M, pv, a, res, dev):
    """held-out check of a no-cluster fit (luminance term): generated map as it is vs generated map with beta and the fitted lobes"""
    p0 = S.probes[it["point"]]; env = C.read_exr(it["src"])[..., :3].astype(np.float64); h, w = env.shape[:2]
    D, SA = C.env_dirs(h, w); A = np.minimum(env, 1.0); B = np.maximum(env - 1.0, 0.0)
    f = h // a.res; Ag, SAg = C.area_down(A, SA, f); Bg, _ = C.area_down(B, SA, f); Dg, _ = C.env_dirs(*SAg.shape)
    Dg, SAg, Ag, Bg = Dg.reshape(-1, 3), SAg.reshape(-1), Ag.reshape(-1, 3), Bg.reshape(-1, 3)
    T = lambda z, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(z), dtype=dt, device=dev)  # noqa: E731
    Mt, _ = O.transport(M, p0, pv["pos"], pv["n"], Dg, SAg, S.unit, dev)
    Mb = O.transport_near(M, p0, pv["pos"], pv["n"], Dg, SAg, S.unit, dev) if a.transport == "near_far" else Mt
    alb = np.maximum(pv["alb"], 1e-4)
    if C.ALB_MODE != "mvi": alb, gr = C.alb_groups(alb, pv["rgb"], min(8, max(2, len(pv["y"]) // 400)))   # albedo ablations
    albt, lyt, lum = T(alb), T(np.log(pv["y"])), T(C.LUM)
    if C.ALB_MODE == "mvi":                                        # default albedo rule
        groups = [torch.as_tensor(g, device=dev) for g in C.kmeans_groups((alb / alb.sum(-1, keepdims=True))[:, :2], min(8, max(2, len(pv["y"]) // 400)))]
    else: groups = None if gr is None else [torch.as_tensor(g, device=dev) for g in gr]
    grouped = lambda q: C.grouped_l1(q, groups)  # noqa: E731
    loss = lambda E: float(grouped(lyt - torch.log(torch.clamp((albt * E / np.pi) @ lum, min=1e-8))))  # noqa: E731
    b = res["best"]
    with torch.no_grad():
        EA, EB = (Mb @ T(Ag, torch.float16)).float(), (Mb @ T(Bg, torch.float16)).float(); lv0 = loss(EA + EB)
        E = EA + b["beta"] * EB
        for i, mode in enumerate(b["modes"]):
            m_ = T(np.array(b["mu"][i])); m_ = m_ / m_.norm(); lw = torch.exp(b["lam"][i] * (T(Dg) @ m_) - b["lam"][i]); lw = lw / (lw * T(SAg)).sum()
            E = E + ((Mb if mode == "near" else Mt) @ ((lw * b["e"][i])[:, None] * T(np.array(b["chroma"][i]))[None]).half()).float()
        lv1 = loss(E)
    del Mt, Mb; torch.cuda.empty_cache()
    return 1 - lv1 / lv0, lv0, lv1


def item_view_filter(S, it, px_all):
    """--item-views: keep the pixels of the item's 'calib_views' only (view index = position in the MVInverse views.json, as gather_rc)"""
    if not SA_.item_views or it.get("calib_views") is None: return px_all
    names = json.load(open(f"{S.mvi}/views.json"))["names"]; ok = set(it["calib_views"])
    keep = np.isin(px_all["view"], [vi for vi, nm in enumerate(names) if nm in ok])
    return {k: v[keep] for k, v in px_all.items()}


def fit_radapt(it, S, M, px, a, dev):
    if SA_.item_views and it.get("calib_views") is not None:               # --item-views: too few photo pixels of this item's views -> generated map kept
        pxv = item_view_filter(S, it, pixels(S, M, 1.5 * a.radius * S.unit))
        nnear = int((np.linalg.norm(pxv["pos"] - S.probes[it["point"]], axis=1) < a.radius * S.unit).sum())
        print(f"{it['id']}: --item-views {len(it['calib_views'])} views -> {nnear} pixels within r_min", flush=True)
        if nnear < 300: return dict(id=it["id"], src=it["src"], n_px=nnear, status="few_px", loss_v4=float("nan"), calib_views=len(it["calib_views"])), None
    r_min = a.radius; p0 = S.probes[it["point"]]; adaptive = SA_.radius_mode == "adaptive"
    env = C.read_exr(it["src"])[..., :3].astype(np.float64); h, w = env.shape[:2]; D, SA = C.env_dirs(h, w)
    cl0, _, _ = O.clusters(env, D, SA, a.thr, a.min_elev, a.kmax, a.min_share, a.seed_rel); has_cluster = bool(cl0)
    a2 = copy.copy(a); a2.radius = 1e9; a2.max_px = a.max_px + 1           # optimize.fit takes every pixel it is given
    gated = SA_.gate == "holdout" and not has_cluster                       # the scan (no-cluster items only) must pass the held-out check
    split = gated or SA_.split_all                                          # fit on the non-held-out views only

    def pick(r):
        px_all = item_view_filter(S, it, pixels(S, M, max(1.5 * r_min, 1.1 * r) * S.unit))
        if not split:
            sel, ring = select(it, S, px_all, r, r_min, a.max_px); return {k: v[sel] for k, v in px_all.items()}, ring, None, None, {}
        is_val, nv, nh = view_split(it, S, px_all, r)
        pf = {k: v[~is_val] for k, v in px_all.items()}; pv = {k: v[is_val] for k, v in px_all.items()}
        sf, rf = select(it, S, pf, r, r_min, a.max_px); sv, rv = select(it, S, pv, r, r_min, a.max_px)
        return {k: v[sf] for k, v in pf.items()}, rf, {k: v[sv] for k, v in pv.items()}, rv, dict(n_views=nv, n_val_views=nh)
    log, r = [], r_min
    comp, reloc = (completed_lights(it, env, D, SA, cl0) if (SA_.reloc_completed and has_cluster) else []), None
    if comp:                                                                # completed-region lights: the photos re-pick their direction
        remove = np.zeros((h, w), bool)
        for j in comp: remove |= cl0[j]["mask"]
        allowed = (C.unmeasured_mask(it, (h, w)) > 0.5) & (D[..., 2] > np.sin(np.radians(a.min_elev)))
        pxs0, _, _, _, _ = pick(r_min)
        syn_r, info_r, *_ = scan_seed(it, S, M, pxs0, a2, dev, allowed=allowed, remove=remove); torch.cuda.empty_cache()
        keep = [c for j, c in enumerate(cl0) if j not in comp]; cover = remove.copy()
        for c in keep: cover |= c["mask"]
        eB = float(((np.maximum(env - 1.0, 0.0) @ C.LUM) * SA).sum())
        log.append(dict(stage="reloc-scan", completed=[dict(elev=round(cl0[j]["elev"], 1), n_px=cl0[j]["n_px"]) for j in comp], scan=info_r))
        print(f"{it['id']}: {len(comp)} completed-region light(s) {[round(cl0[j]['elev'], 1) for j in comp]} -> photo re-pick {info_r['best_az_el']} "
              f"({info_r['best_mode']}, gain {100 * info_r['best_gain']:.1f} %, {info_r['n_cand']} of {info_r['n_cand_all']} directions allowed)", flush=True)
        if syn_r is not None: reloc = (keep, syn_r, cover, eB)
    if adaptive:
        if has_cluster and reloc is not None:
            r1, ri1 = radius_rule(S, M, p0, cl0[0]["mu"], None, r_min); r2, ri2 = radius_rule(S, M, p0, reloc[1]["mu"], None, r_min)
            r = max(r1, r2); log.append(dict(stage="guess", src="max(original log-HDR light, photo re-pick)", **(ri1 if r1 >= r2 else ri2), both=[ri1, ri2]))
            print(f"{it['id']}: guess radius max({r1:.2f} original, {r2:.2f} re-pick) = {r:.2f}", flush=True)
        elif has_cluster: w0, m0, src = cl0[0]["mu"], None, "log-HDR cluster"
        else:
            pxs, _, _, _, _ = pick(r_min)
            syn, info, *_ = scan_seed(it, S, M, pxs, a2, dev); torch.cuda.empty_cache()
            if syn is None:
                res, prep, _ = one_round(it, S, M, pxs, a2, dev, False); res["radapt"] = dict(mode="adaptive", rounds=[], note="scan at r_min not used", scan0=info); return res, prep
            w0, m0, src = syn["mu"], None, f"photo scan at r_min{' (fitting views)' if gated else ''} (gain {100 * info['best_gain']:.1f} %)"
        if not (has_cluster and reloc is not None):
            r, ri = radius_rule(S, M, p0, w0, m0, r_min); log.append(dict(stage="guess", src=src, **ri))
            print(f"{it['id']}: guess from {src}: {ri}", flush=True)
    res = prep = None; acc = None; last = None
    for k in range(SA_.rounds if adaptive else 1):
        pxs, ring, pvs, rv, sp = pick(r)
        if reloc is not None: res, prep, sinfo = reloc_round(it, S, M, pxs, a2, dev, *reloc)
        else: res, prep, sinfo = one_round(it, S, M, pxs, a2, dev, has_cluster)
        torch.cuda.empty_cache()
        ent = dict(stage=f"fit{k}", r=round(r, 3), n_px=int(len(ring)), n_far=int(ring.sum()), status=res.get("status"), scan=sinfo, **sp)
        ok = res.get("status") == "ok"
        if ok and gated and len(rv) < 300:
            ok = False; ent["status"] = f"only {len(rv)} held-out pixels -> rejected"
        if ok and gated:
            gv, lv0, lv1 = val_gain(it, S, M, pvs, a, res, dev)
            ent.update(val_gain=round(gv, 4), val_loss_v4=lv0, val_loss_fit=lv1, n_val_px=int(len(rv)))
            if gv < SA_.min_val_gain: ok = False; ent["status"] = f"held-out gain {100 * gv:.1f} % < {100 * SA_.min_val_gain:.0f} % -> rejected"
        if ok:
            ent.update(data=res["best"]["data"], loss_v4=res["loss_v4"])
            wk, mk = dominant(res); r_new, ri = radius_rule(S, M, p0, wk, mk, r_min); ent["next"] = ri
            acc = (res, prep, r, pxs, ring, pvs, rv)
        last = (res, prep, r, pxs, ring, pvs, rv)
        log.append(ent); print(f"{it['id']}: round {k}: r {r:.2f} ({len(ring)} px, {int(ring.sum())} beyond r_min) -> {ent['status']}"
                               + (f", held-out gain {100 * ent['val_gain']:.1f} %" if "val_gain" in ent else "")
                               + (f", light {ent['next']['az_el']} {ent['next']['mode']}, next r {ent['next']['r']}" if "next" in ent else ""), flush=True)
        if not ok or not adaptive: break
        if abs(r_new - r) / r <= SA_.r_tol: break
        r = r_new
    if acc is not None: res, prep, r, pxs, ring, pvs, rv = acc
    else:
        res, prep, r, pxs, ring, pvs, rv = last
        if res.get("status") == "ok": res = dict(res, status="gate_rejected"); prep = None      # -> generated map kept (copied by optimize.main)
    if SA_.save_px:
        os.makedirs(SA_.save_px, exist_ok=True); cat = lambda key, a_, b_: a_ if pvs is None else np.concatenate([a_, b_])  # noqa: E731
        np.savez_compressed(f"{SA_.save_px}/{it['id']}.npz", view=cat(0, pxs["view"], pvs["view"] if pvs else None), r=cat(0, pxs["r"], pvs["r"] if pvs else None),
                            c=cat(0, pxs["c"], pvs["c"] if pvs else None), ring=cat(0, ring, rv), val=cat(0, np.zeros(len(ring), bool), np.ones(len(rv) if rv is not None else 0, bool)),
                            radius=r, r_min=r_min, p0=p0, unit=S.unit)
    res["radius"] = r; res["radapt"] = dict(mode=SA_.radius_mode, r_min=r_min, r_final=r, angle_cap=SA_.angle_cap, reach_pct=SA_.reach_pct, cap_mode=SA_.cap_mode,
                                            gate=SA_.gate if not has_cluster else "n/a (log-HDR cluster)", accepted=acc is not None, rounds=log)
    return res, prep


O.fit = fit_radapt
sys.argv = ["optimize.py"] + REST
O.main()
