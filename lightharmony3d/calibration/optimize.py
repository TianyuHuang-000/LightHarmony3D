#!/usr/bin/env python
"""Environment-map light calibration by gradient descent: fit of light direction, size and energy against the captured photographs.

Everything stays an env map at infinity (what the insertion renders); no 3D lights in the output:
    H'(w) = A(w) + beta * B_rest(w) + sum_i S_i(w),      S_i = spherical Gaussian lobe (direction mu_i, sharpness lam_i, energy e_i, colour c_i)
A = min(H, 1) (measured / completed, fixed).  Init from the log HDR: the clusters above --thr x white (elevation > --min-elev; lights live in
openings, not on lit surfaces) become lobes (energy-weighted centre, energy above white, chroma, spread); the rest of the above-white part
is B_rest with a free gain beta.  Lobes are normalised on the grid (sum S_i dw = e_i exactly), lam_i <= 1 / (--min-size)^2 (~ one grid cell).
Photos: the MVInverse views' pixels within --radius of the probe (core.gather; SynCom photos linearised through the AgX tone LUT).
Visibility on a full-sphere grid (--res x 2res): from a surface point x along w, visible unless the mesh is hit before the room shell the
probe sees along w (0.97 t0(w)).  --transport near_far additionally carries the env map from the probe to each surface point with the
reconstruction's depth (transport_near); each lobe is then fitted as a near light or a far one and the lower loss is kept.
    loss = grouped L1 log residual (one free scale per MVInverse chromaticity cluster, as core's chroma_mvi)
         + w_prior * [ sum_i (angle(mu_i, mu_i0) / sigma_dir)^2 + (log(e_i / e_i0) / sigma_e)^2 + (log beta / sigma_b)^2 ]
Adam from the log-HDR init with restarts (direction offsets x sharpness inits); best total loss kept.  The overall level (g) is not
calibrated (relative albedo).  All starts of one near / far combination are optimised as ONE batch (one transport-matrix read per Adam
step for all starts; per-start losses are summed and Adam is element-wise, so every start follows its own sequential trajectory up to fp16
GEMM rounding).  Items are read from --manifest <items.json> (src = <out>/<hdr_name>.exr); items without a cluster keep the generated
map (copied).  Writes <calib_dir(tag)>/<id>.json and, with --apply, <variant dir>/<hdr_name>.exr at the input map's resolution.
Requires open3d (ray casting) and torch with CUDA.
Usage: python -m lightharmony3d.calibration.optimize --set lb_all|syncom --manifest <items.json> [--ids ...] --apply --variant <name> --tag <records subdir>
The released method runs this fit through lightharmony3d.calibration.calibrate (scripts/calibrate.sh)."""
import argparse, itertools, json, os, shutil, time, zlib

from lightharmony3d import paths
from lightharmony3d.calibration import core as C
from lightharmony3d.calibration import directions
import numpy as np
import cv2
import torch

OD = paths.calib_dir("opt"); LUM_T = None


def clusters(env, D, SA, thr, min_elev, kmax, min_share, seed_rel=0.0):
    """log-HDR bright clusters -> lobe inits (mu, energy above white per channel -> e + chroma, sharpness) and the mask they cover.
    seed_rel > 0 (off by default): when nothing is above thr x white (e.g. street lamps in a dark outdoor scene: the log LoRA puts its
    brightest pixel on the lamp, 2-4 deg off, but only 2-30 x white), seed from the map's own brightest region instead: above-horizon pixels
    brighter than max(seed_rel x the above-horizon peak, white), no min_share cut."""
    L = env @ C.LUM; B = np.maximum(env - 1.0, 0.0); up = D[..., 2] > np.sin(np.radians(min_elev)); m = (L > thr) & up
    fallback = False
    if seed_rel > 0 and not m.any() and up.any() and float(L[up].max()) > 1.0:
        m = (L > max(seed_rel * float(L[up].max()), 1.0)) & up; fallback = True
    n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    eB_all = float(((B @ C.LUM) * SA).sum()); out = []
    for k in range(1, n):
        cm = lab == k; wB = (B[cm] @ C.LUM) * SA[cm]; e = float(wB.sum())
        if e <= (0.0 if fallback else min_share * max(eB_all, 1e-12)): continue
        v = (D[cm] * wB[:, None]).sum(0); mu = v / np.linalg.norm(v)
        ang = np.arccos(np.clip(D[cm] @ mu, -1, 1)); s = np.sqrt((wB * ang ** 2).sum() / wB.sum())
        rgb = (B[cm] * SA[cm][:, None]).sum(0); out.append(dict(mu=mu, e=e, chroma=rgb / max(rgb @ C.LUM, 1e-12), lam=float(1.0 / max(s, np.radians(1.5)) ** 2), mask=cm,
                                                              elev=float(np.degrees(np.arcsin(mu[2]))), n_px=int(cm.sum())))
    out.sort(key=lambda o: -o["e"]); out = out[:kmax]
    cover = np.zeros(L.shape, bool)
    for o in out: cover |= o["mask"]
    return out, cover, eB_all


def transport(M, p0, x, n, Dg, SAg, unit, dev, pts=1000):
    """(N, D) fp16 on the GPU: visibility x cosine x solid angle.  Visible = x + eps n along Dg escapes, or reaches the room shell the
    probe sees along Dg (0.97 t0).  Built in chunks of points (the full float table would be several GB on the host)."""
    t0 = M.cast(np.repeat(p0[None], len(Dg), 0), Dg); shell = np.where(np.isfinite(t0), 0.97 * t0 - 0.02 * unit, np.inf).astype(np.float32)
    Mt = torch.zeros((len(x), len(Dg)), dtype=torch.float16, device=dev); Dg32 = Dg.astype(np.float32); o = (x + 0.01 * unit * n).astype(np.float32)
    nvis = ntot = 0
    for s in range(0, len(x), pts):
        cos = n[s:s + pts].astype(np.float32) @ Dg32.T; ii, jj = np.nonzero(cos > 0)
        th = M.cast(o[s:s + pts][ii], Dg32[jj]); vis = (th >= shell[jj]) | (~np.isfinite(th))
        blk = np.zeros(cos.shape, np.float32); blk[ii[vis], jj[vis]] = cos[ii[vis], jj[vis]] * SAg[jj[vis]]
        Mt[s:s + pts] = torch.from_numpy(blk).to(dev, torch.float16); nvis += int(vis.sum()); ntot += len(vis)
    return Mt, nvis / max(ntot, 1)


def transport_near(M, p0, x, n, Dg, SAg, unit, dev, pts=400):
    """near transport: the env map carried from the probe to each surface point with the reconstruction's depth.
    Grid direction w is the mesh point P(w) = p0 + w t0(w) seen from the probe: x receives it along (P - x) with (t0 / |P - x|)^2 (cap 100),
    visible unless the mesh is hit before P; escaping directions stay parallel (visible iff x's ray escapes).  The calibrated output is
    still a plain env map at the probe -- the depth only moves the evidence."""
    t0 = M.cast(np.repeat(p0[None], len(Dg), 0), Dg); fin = np.isfinite(t0); t0f = np.where(fin, t0, 0.0).astype(np.float32)
    P = (p0[None] + Dg * t0f[:, None]).astype(np.float32); Dg32 = Dg.astype(np.float32)
    Mt = torch.zeros((len(x), len(Dg)), dtype=torch.float16, device=dev); o = (x + 0.01 * unit * n).astype(np.float32)
    for s in range(0, len(x), pts):
        xs, ns = x[s:s + pts].astype(np.float32), n[s:s + pts].astype(np.float32)
        v = P[None] - xs[:, None]; r = np.linalg.norm(v, axis=-1)
        u = np.where(fin[None, :, None], v / np.maximum(r[..., None], 1e-6), Dg32[None])
        att = np.where(fin[None], np.minimum((t0f[None] / np.maximum(r, 1e-6)) ** 2, 100.0), 1.0)
        cos = np.einsum("pdc,pc->pd", u, ns); ii, jj = np.nonzero(cos > 0)
        th = M.cast(o[s:s + pts][ii], u[ii, jj])
        vis = np.where(fin[jj], th >= 0.97 * r[ii, jj] - 0.02 * unit, ~np.isfinite(th))
        blk = np.zeros(cos.shape, np.float32); blk[ii[vis], jj[vis]] = cos[ii[vis], jj[vis]] * att[ii[vis], jj[vis]] * SAg[jj[vis]]
        Mt[s:s + pts] = torch.from_numpy(blk).to(dev, torch.float16)
    return Mt


def lobe_grids(mu, lam, e, chroma, Dg, SAg):
    """per-lobe normalised SG radiance on the grid: (K, D, 3), sum(L dw) = e * chroma each"""
    w = torch.exp(lam[:, None] * (Dg @ mu.T).T - lam[:, None])
    w = w / (w * SAg[None]).sum(1, keepdim=True)
    return (w * e[:, None])[:, :, None] * chroma[:, None, :]


def lobe_grid(mu, lam, e, chroma, Dg, SAg):
    """normalised SG lobes on the grid: (D, 3) radiance with sum(L dw) = e * chroma"""
    w = torch.exp(lam[:, None] * (Dg @ mu.T).T - lam[:, None])                       # (K, D)
    w = w / (w * SAg[None]).sum(1, keepdim=True)
    return ((w * e[:, None])[:, :, None] * chroma[:, None, :]).sum(0)                 # (D, 3)


def fit(it, S, M, px, a, dev):
    t0 = time.time(); p0 = S.probes[it["point"]]; env = C.read_exr(it["src"])[..., :3].astype(np.float64); h, w = env.shape[:2]
    D, SA = C.env_dirs(h, w); A = np.minimum(env, 1.0); B = np.maximum(env - 1.0, 0.0)
    cl, cover, eB = clusters(env, D, SA, a.thr, a.min_elev, a.kmax, a.min_share, a.seed_rel); Brest = B * (~cover)[..., None]
    d = np.linalg.norm(px["pos"] - p0, axis=1); rng = np.random.default_rng(zlib.crc32(it["id"].encode()))
    sel = np.where(d < a.radius * S.unit)[0]
    if len(sel) < 300: return dict(id=it["id"], src=it["src"], n_px=int(len(sel)), status="few_px", loss_v4=float("nan")), None   # too few photo pixels -> keep the generated map
    if len(sel) > a.max_px: sel = np.sort(rng.choice(sel, a.max_px, replace=False))
    x, nrm, y, alb = px["pos"][sel], px["n"][sel], px["y"][sel], np.maximum(px["alb"][sel], 1e-4)
    rgb = np.maximum(px["rgb"][sel], 1e-4) if "rgb" in px else None
    # grid
    f = h // a.res; Ag, SAg = C.area_down(A, SA, f); Bg, _ = C.area_down(Brest, SA, f); Dg, _ = C.env_dirs(*SAg.shape)
    Dg, SAg, Ag, Bg = Dg.reshape(-1, 3), SAg.reshape(-1), Ag.reshape(-1, 3), Bg.reshape(-1, 3)
    T = lambda z, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(z), dtype=dt, device=dev)  # noqa: E731
    t1 = time.time(); Mt, vis_frac = transport(M, p0, x, nrm, Dg, SAg, S.unit, dev)        # (N, D) far: visibility x cosine x solid angle
    Mb = transport_near(M, p0, x, nrm, Dg, SAg, S.unit, dev) if a.transport == "near_far" else Mt   # base (A, B_rest) transport
    t_vis = time.time() - t1; MODES = ("near", "far") if a.transport == "near_far" else ("far",)
    albt, lyt, lum = T(alb), T(np.log(y)), T(C.LUM)
    EA = (Mb @ T(Ag, torch.float16)).float(); EB = (Mb @ T(Bg, torch.float16)).float()
    if C.ALB_MODE == "mvi":                                                           # default albedo rule
        groups = [torch.as_tensor(g, device=dev) for g in C.kmeans_groups((alb / alb.sum(-1, keepdims=True))[:, :2], min(8, max(2, len(sel) // 400)))]
    else:                                                                             # albedo ablations (calibrate --alb-mode)
        alb, gr = C.alb_groups(alb, px["rgb"][sel], min(8, max(2, len(sel) // 400))); albt = T(alb)
        groups = None if gr is None else [torch.as_tensor(g, device=dev) for g in gr]
    Dgt, SAgt = T(Dg), T(SAg)

    if groups is not None:
        ngr = sum(len(g) for g in groups)
        grouped = lambda r: sum((r[..., g] - r[..., g].median(dim=-1, keepdim=True).values).abs().sum(-1) for g in groups) / ngr  # noqa: E731  (..., N) -> (...); lower median
    else: grouped = lambda r: C.grouped_l1(r, None)  # noqa: E731
    if a.opt_color: lrg, lbg = T(np.log(rgb[:, 0] / rgb[:, 1])), T(np.log(rgb[:, 2] / rgb[:, 1]))

    def components(E):
        """luminance term, colour term (R/G and B/G log residuals; the per-material median removal keeps only the colour
        difference between lit and unlit parts of one material = the lights' colour relative to each other, not the white balance).
        E (N, 3) or a batch of starts (S, N, 3)"""
        P = albt * E / np.pi; lum_l = grouped(lyt - torch.log(torch.clamp(P @ lum, min=1e-8)))
        if not a.opt_color: return lum_l, torch.zeros_like(lum_l)
        Pc = torch.clamp(P, min=1e-8)
        return lum_l, 0.5 * (grouped(lrg - torch.log(Pc[..., 0] / Pc[..., 1])) + grouped(lbg - torch.log(Pc[..., 2] / Pc[..., 1])))

    def data_loss(E):
        l, c = components(E); return l + a.w_color * c

    with torch.no_grad():
        Ev4 = EA + EB
        if cl: Ev4 = Ev4 + (Mb @ T(C.area_down(B * cover[..., None], SA, f)[0].reshape(-1, 3), torch.float16)).float()
        loss_v4 = float(data_loss(Ev4)); loss_A = float(data_loss(EA + 1e-9))
    res = dict(id=it["id"], src=it["src"], n_px=int(len(sel)), radius=a.radius, grid=[int(SAg.size), a.res], vis_s=round(t_vis, 1), visible_frac=round(float(vis_frac), 3),
               clusters=[dict(elev=round(o["elev"], 1), n_px=o["n_px"], e=o["e"], e_share_of_B=round(o["e"] / max(eB, 1e-12), 3), size_deg=round(float(np.degrees(1 / np.sqrt(o["lam"]))), 2)) for o in cl],
               loss_v4=loss_v4, loss_A_only=loss_A)
    if not cl:
        res.update(status="no_cluster"); return res, None
    mu0 = T(np.stack([o["mu"] for o in cl])); e0 = T([o["e"] for o in cl]); lam0 = T([o["lam"] for o in cl]); chroma = T(np.stack([o["chroma"] for o in cl]))
    lam_max = 1.0 / np.radians(a.min_size) ** 2
    best = None; runs = []; by_modes = {}
    starts = [(daz, dz, li) for dz in a.dir_offsets for daz in a.dir_offsets for li in ("init", "wide")]     # start order of the sequential loop
    NS, K, ND, NP = len(starts), len(cl), Dgt.shape[0], EA.shape[0]
    mu_s = T(np.stack([C_rot(mu0.cpu().numpy(), daz, dz) for daz, dz, _ in starts]))                           # (S, K, 3)
    ll_s = torch.stack([torch.log(lam0) if li == "init" else torch.log(torch.full_like(lam0, 1.0 / np.radians(6.0) ** 2)) for _, _, li in starts])
    for modes in itertools.product(MODES, repeat=K):                                  # each lobe: a light in the room (near) or behind an opening (far)
        Ms = [Mb if m_ == "near" else Mt for m_ in modes]
        mu = torch.nn.Parameter(mu_s.clone()); ll = torch.nn.Parameter(ll_s.clone())
        le = torch.nn.Parameter(torch.log(e0).expand(NS, K).clone()); lb = torch.nn.Parameter(torch.zeros(NS, device=dev))
        lc = torch.nn.Parameter(torch.zeros((NS, K, 2), device=dev))                   # log R/G, B/G shifts of each lobe's colour
        opt = torch.optim.Adam([{"params": [mu], "lr": a.lr_dir}, {"params": [ll, le, lb] + ([lc] if a.opt_color else []), "lr": a.lr}])
        for step in range(a.iters + 1):
            with torch.set_grad_enabled(step < a.iters):
                m_ = mu / mu.norm(dim=-1, keepdim=True); lam = torch.clamp(ll.exp(), 5.0, lam_max); e = le.exp(); beta = lb.exp()
                ch = chroma[None] * torch.exp(torch.stack([lc[..., 0], torch.zeros_like(lc[..., 0]), lc[..., 1]], -1)); ch = ch / (ch @ lum)[..., None]
                wg = torch.exp(lam[..., None] * (m_ @ Dgt.T) - lam[..., None]); wg = wg / (wg * SAgt).sum(-1, keepdim=True)   # (S, K, D) normalised SG
                E = EA + beta[:, None, None] * EB                                                                         # (S, N, 3)
                for i, Mi in enumerate(Ms):
                    Gi = (wg[:, i] * e[:, i, None])[..., None] * ch[:, i, None, :]                                       # (S, D, 3)
                    E = E + (Mi @ Gi.permute(1, 0, 2).reshape(ND, NS * 3).half()).float().reshape(NP, NS, 3).permute(1, 0, 2)
                ld = data_loss(E)                                                                                         # (S,)
                ang = torch.arccos(torch.clamp((m_ * mu0).sum(-1), -1, 1))                                                # (S, K)
                lp = ((ang / np.radians(a.sigma_dir)) ** 2).sum(-1) + ((torch.log(e / e0) / a.sigma_e) ** 2).sum(-1) + (lb / a.sigma_b) ** 2 + ((lc / a.sigma_c) ** 2).sum((-1, -2))
                if step < a.iters: opt.zero_grad(); (ld + a.w_prior * lp).sum().backward(); opt.step()
        ld_, lp_ = ld.detach().cpu().numpy(), lp.detach().cpu().numpy()
        m_n, lam_n, e_n, b_n = m_.detach().cpu().numpy(), lam.detach().cpu().numpy(), e.detach().cpu().numpy(), beta.detach().cpu().numpy()
        ang_n, ch_n, lc_n = ang.detach().cpu().numpy(), ch.detach().cpu().numpy(), lc.detach().cpu().numpy()
        for si, (daz, dz, li) in enumerate(starts):
            r = dict(modes=list(modes), start=[daz, dz, li], loss=float(ld_[si]) + a.w_prior * float(lp_[si]), data=float(ld_[si]), prior=float(lp_[si]), mu=m_n[si].tolist(), lam=lam_n[si].tolist(),
                     e=e_n[si].tolist(), beta=float(b_n[si]), move_deg=np.degrees(ang_n[si]).round(1).tolist(), chroma=ch_n[si].tolist(), color_shift=np.exp(lc_n[si]).round(3).tolist())
            runs.append(r); k = "+".join(modes)
            if not np.isfinite(r["loss"]): continue                                     # a diverged start (fp16 overflow) must not become "best" (NaN < x is False)
            if k not in by_modes or r["loss"] < by_modes[k]["loss"]: by_modes[k] = r
            if best is None or r["loss"] < best["loss"]: best = r
    if best is None:
        res.update(status="nan", n_runs=len(runs)); return res, None
    b = best; tot = float(((env * SA[..., None]).sum((0, 1))) @ C.LUM); eA = float(((A * SA[..., None]).sum((0, 1))) @ C.LUM); eBr = float(((Brest * SA[..., None]).sum((0, 1))) @ C.LUM)
    lobe_share = float(sum(b["e"]) / (eA + b["beta"] * eBr + sum(b["e"])))
    near = [r for r in runs if np.isfinite(r["loss"]) and r["loss"] <= b["loss"] * 1.02]
    res.update(status="ok", best=dict(b, size_deg=[round(float(np.degrees(1 / np.sqrt(l))), 2) for l in b["lam"]],
                                      elev=[round(float(np.degrees(np.arcsin(m[2]))), 1) for m in b["mu"]]),
               gain_over_v4=round(1 - b["data"] / loss_v4, 4), lobe_share=round(lobe_share, 3), v4_lobe_share=round(sum(o["e"] for o in cl) / tot, 3),
               n_runs=len(runs), n_nan=sum(1 for r in runs if not np.isfinite(r["loss"])), n_near=len(near), near_move_deg=[min(min(r["move_deg"]) for r in near), max(max(r["move_deg"]) for r in near)],
               near_size_deg=[min(min(np.degrees(1 / np.sqrt(np.array(r["lam"])))) for r in near), max(max(np.degrees(1 / np.sqrt(np.array(r["lam"])))) for r in near)],
               near_e_ratio=[float(min(np.min(np.array(r["e"]) / e0.cpu().numpy()) for r in near)), float(max(np.max(np.array(r["e"]) / e0.cpu().numpy()) for r in near))],
               transport=a.transport, by_modes={k: dict(data=v["data"], loss=v["loss"], move_deg=v["move_deg"], e_ratio=(np.array(v["e"]) / e0.cpu().numpy()).round(2).tolist(),
                                                        size_deg=[round(float(np.degrees(1 / np.sqrt(l))), 2) for l in v["lam"]], beta=round(v["beta"], 3)) for k, v in by_modes.items()},
               seconds=round(time.time() - t0, 1))
    return res, dict(A=A, Brest=Brest, chroma=chroma.cpu().numpy(), D=D, SA=SA)


def C_rot(mu, daz, delv):
    return np.stack([directions.rotate(m, daz, delv) for m in mu])


def render_env(prep, best):
    """the calibrated map at the env resolution, lobes normalised on the full grid"""
    D, SA = prep["D"], prep["SA"]; out = prep["A"] + best["beta"] * prep["Brest"]
    for m, l, e, c in zip(best["mu"], best["lam"], best["e"], np.array(best.get("chroma", prep["chroma"]))):
        wgt = np.exp(l * (D @ np.array(m) - 1.0)); wgt /= (wgt * SA).sum(); out = out + (wgt * e)[..., None] * c[None, None]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ids", nargs="*", default=None, help="default: every item of the manifest / set"); ap.add_argument("--radius", type=float, default=0.5)
    ap.add_argument("--max-px", type=int, default=20000); ap.add_argument("--res", type=int, default=128, help="visibility grid rows (cols = 2x)")
    ap.add_argument("--thr", type=float, default=10.0); ap.add_argument("--min-elev", type=float, default=-5.0); ap.add_argument("--kmax", type=int, default=2)
    ap.add_argument("--seed-rel", type=float, default=0.0, help="off by default: no cluster above --thr -> seed lobes from pixels above this "
                    "fraction of the above-horizon peak (and above white); see clusters()")
    ap.add_argument("--min-share", type=float, default=0.02); ap.add_argument("--min-size", type=float, default=1.0, help="deg, smallest lobe (~ grid cell)")
    ap.add_argument("--iters", type=int, default=300); ap.add_argument("--lr", type=float, default=0.05); ap.add_argument("--lr-dir", type=float, default=0.01)
    ap.add_argument("--dir-offsets", type=float, nargs="+", default=[-8.0, 0.0, 8.0])
    ap.add_argument("--w-prior", type=float, default=0.005); ap.add_argument("--sigma-dir", type=float, default=15.0)
    ap.add_argument("--sigma-e", type=float, default=float(np.log(10.0))); ap.add_argument("--sigma-b", type=float, default=float(np.log(4.0)))
    ap.add_argument("--transport", choices=["far", "near_far"], default="far", help="near_far: base carried with the mesh depth, each lobe near or far (best loss)")
    ap.add_argument("--opt-color", action="store_true", help="also fit each lobe's colour (R/G, B/G) against the photos' colour (lit vs unlit within a material)")
    ap.add_argument("--w-color", type=float, default=1.0); ap.add_argument("--sigma-c", type=float, default=float(np.log(2.0)))
    ap.add_argument("--set", choices=list(C.SET_SCENES), default="syncom", help="photos / mesh / probes (core scene classes)")
    ap.add_argument("--manifest", default=None, help="items.json of the generated maps to calibrate (src = <out>/<hdr_name>.exr); default = <gen_dir>/items.json")
    ap.add_argument("--tag", default="opt", help="subdir of the calibration records (paths.calib_dir)"); ap.add_argument("--skip-done", action="store_true", help="skip items whose output exr exists (resume)")
    ap.add_argument("--scenes", nargs="*", default=None, help="only these scenes (parallel processes on LightBench)")
    ap.add_argument("--apply", action="store_true"); ap.add_argument("--variant", default="calibrated"); a = ap.parse_args()
    global OD; OD = paths.calib_dir(a.tag); os.makedirs(OD, exist_ok=True); dev = "cuda"
    ns = argparse.Namespace(set=a.set, scenes=None, radius=a.radius, min_px=300, max_px=a.max_px, mesh="2dgs")
    if a.manifest:
        lst = json.load(open(a.manifest))
        for it in lst: it["name"] = it.get("hdr_name", it["id"]); it["src"] = f"{it['out']}/{it['name']}.exr"
    else: lst = C.items(ns, C.SET_SCENES[a.set])
    its = {it["id"]: it for it in lst}; ids = [i for i in (a.ids or list(its)) if i in its and (not a.scenes or its[i]["scene"] in a.scenes)]
    def dst(it): od = C.out_dir(it, a.variant); return od, f"{od}/{it['name']}.exr"
    if a.skip_done: ids = [i for i in ids if not os.path.exists(dst(its[i])[1])]
    print(f"{len(ids)} items to calibrate ({a.set}, variant {a.variant})", flush=True)
    for scene in sorted({its[i]["scene"] for i in ids}):
        S, M = C.load_scene(ns, scene); px = C.gather(S, M, 1.5 * a.radius * S.unit)
        for i in [i for i in ids if its[i]["scene"] == scene]:
            it = its[i]
            try: res, prep = fit(it, S, M, px, a, dev)
            except Exception as ex:                                                  # one bad item must not stop the set: keep its generated map
                import traceback; traceback.print_exc(); res, prep = dict(id=i, src=it["src"], status=f"error: {type(ex).__name__}: {ex}", loss_v4=float("nan")), None
                torch.cuda.empty_cache()
            json.dump(res, open(f"{OD}/{i}.json", "w"), indent=1)
            od, out_p = dst(it)
            if res["status"] != "ok":
                print(f"{i}: {res['status']} (v4 loss {res['loss_v4']:.4f}) -> v4 map kept", flush=True)
                if a.apply and os.path.exists(it["src"]): os.makedirs(od, exist_ok=True); shutil.copyfile(it["src"], out_p); json.dump(res, open(f"{od}/{it['name']}_opt.json", "w"), indent=1); _scene_link(it, od)
                continue
            b = res["best"]
            print(f"{i}: {res['n_px']} px, vis {res['vis_s']} s | clusters {[(c['elev'], c['n_px'], c['e_share_of_B']) for c in res['clusters']]} | "
                  f"modes {b.get('modes')} | by modes {[(k, round(v['data'], 4), v['move_deg'], v['e_ratio']) for k, v in res.get('by_modes', {}).items()]} | "
                  f"colour shift R/G,B/G {b.get('color_shift')} | best start {b['start']} -> elev {b['elev']} size {b['size_deg']} deg, energy x{[round(e / c['e'], 2) for e, c in zip(b['e'], res['clusters'])]}, moved {b['move_deg']} deg, beta {b['beta']:.2f} | "
                  f"data {b['data']:.4f} (v4 {res['loss_v4']:.4f}, -{100 * res['gain_over_v4']:.1f}%) | lobe share {res['lobe_share']} (v4 {res['v4_lobe_share']}) | "
                  f"near {res['n_near']}/{res['n_runs']}: move {res['near_move_deg']} size {np.round(res['near_size_deg'], 1).tolist()} e x{np.round(res['near_e_ratio'], 2).tolist()} | {res['seconds']} s", flush=True)
            if a.apply:
                out = render_env(prep, b); os.makedirs(od, exist_ok=True)
                C.write_exr(out_p, out.astype(np.float32)); json.dump(res, open(f"{od}/{it['name']}_opt.json", "w"), indent=1); _scene_link(it, od)
                print(f"  -> {out_p}  mean {(out @ C.LUM * prep['SA']).sum() / prep['SA'].sum():.3f}  peak {(out @ C.LUM).max():.1f}", flush=True)
    print("OPT_DONE")


def _scene_link(it, od):
    """LightBench insertion reads <variant>/scene.exr (as core.cmd_apply)"""
    if it.get("dataset") == "syncom" or it["name"] != it["id"]: return
    lnk = f"{od}/scene.exr"
    if os.path.islink(lnk) or os.path.exists(lnk): os.remove(lnk)
    os.symlink(f"{it['name']}.exr", lnk)


if __name__ == "__main__":
    main()
