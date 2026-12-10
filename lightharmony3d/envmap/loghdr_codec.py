#!/usr/bin/env python
"""Codec of the LDR -> log-HDR LoRA (one LoRA maps an LDR panorama to a log-encoded HDR panel).

Encodings of an exposure-scaled linear panorama Hs (EV0 scale: LDR white == 1.0):
  luxdit   : sRGB( ln(1+Hs) / ln(1+M) )                       LuxDiT process_hdr (the released LoRA uses M=1e4)
  loggamma : ( ln(1+g*Hs) / ln(1+g*M) ) ** (1/g),  g=2.2      DiffHDR Log-Gamma [2604.06161]
  gain     : clip( ln( Hs / clip(Hs,0,1) ) / ln(M), 0, 1 )     gain map: 0 where the LDR is unclipped [2512.16357]
Reconstruction (merge_loghdr): unclipped pixels from the linearised input LDR, clipped pixels from the decoded log map,
soft mask on the input's max channel (HDRCNN [1710.07480] tau=0.95 generalised to smoothstep tau0..tau1), log-domain blend,
one global gain fitted on well-exposed pixels, isolated hot pixels removed.  All numpy, CPU.
"""
import numpy as np, cv2

EPS = 1e-6
GAMMA_LG = 2.2


def srgb_oetf(lin):
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055).astype(np.float32)


def srgb_eotf(enc):
    enc = np.clip(enc, 0.0, 1.0)
    return np.where(enc <= 0.04045, enc / 12.92, np.power((enc + 0.055) / 1.055, 2.4)).astype(np.float32)


def to_u8(x01):
    return np.clip(np.asarray(x01, np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def luminance(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def parse_mode(spec):
    """'luxdit:1e4' -> ('luxdit', 10000.0)"""
    m, _, M = spec.partition(":")
    return m, float(M) if M else 1e4


def log_encode(Hs, mode="luxdit", M=1e4):
    Hs = np.maximum(np.nan_to_num(Hs, nan=0.0, posinf=M), 0.0).astype(np.float32)
    if mode == "luxdit":
        return srgb_oetf(np.log1p(Hs) / np.log1p(M))
    if mode == "loggamma":
        g = GAMMA_LG
        return np.power(np.clip(np.log1p(g * Hs) / np.log1p(g * M), 0, 1), 1.0 / g).astype(np.float32)
    if mode == "gain":
        base = np.clip(Hs, EPS, 1.0)
        return np.clip(np.log(np.maximum(Hs, EPS) / base) / np.log(M), 0, 1).astype(np.float32)
    raise ValueError(mode)


def log_decode(L01, mode="luxdit", M=1e4, C_lin=None):
    L01 = np.clip(np.asarray(L01, np.float32), 0.0, 1.0)
    if mode == "luxdit":
        return np.expm1(srgb_eotf(L01) * np.log1p(M)).astype(np.float32)
    if mode == "loggamma":
        g = GAMMA_LG
        return (np.expm1(np.power(L01, g) * np.log1p(g * M)) / g).astype(np.float32)
    if mode == "gain":
        assert C_lin is not None, "gain decode needs the linearised control"
        return (np.maximum(C_lin, EPS) * np.exp(L01 * np.log(M))).astype(np.float32)
    raise ValueError(mode)


def smoothstep(x, lo, hi):
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def merge_loghdr(control_u8, log_u8, mode="luxdit", M=1e4, tau0=0.85, tau1=0.98, dilate_px=2, fit_gain=True,
                 gain_clamp_nats=0.7, hot_fix=True, hot_ratio=100.0, blend="log"):
    """control_u8: HxWx3 sRGB EV0 input. log_u8: HxWx3 predicted/GT log panel. -> (linear HDR at EV0 scale, info dict)."""
    C_lin = srgb_eotf(control_u8.astype(np.float32) / 255.0)
    H_log = log_decode(log_u8.astype(np.float32) / 255.0, mode, M, C_lin)
    info = {"gain_nats": 0.0, "gain_applied": False}
    cmax = C_lin.max(-1)
    if fit_gain and mode != "gain":
        lc, ll = luminance(C_lin), luminance(H_log)
        W = (cmax > 0.2) & (cmax < 0.8) & (lc > 1e-4) & (ll > 1e-4)
        if W.sum() > 2000:
            g = float(np.median(np.log(ll[W]) - np.log(lc[W])))
            info["gain_nats_raw"] = round(g, 4)
            g = float(np.clip(g, -gain_clamp_nats, gain_clamp_nats))
            H_log = H_log * np.float32(np.exp(-g))
            info.update(gain_nats=round(g, 4), gain_ev=round(g / np.log(2.0), 4), gain_applied=True, n_fit_px=int(W.sum()))
    a = smoothstep(cmax, tau0, tau1).astype(np.float32)
    if dilate_px > 0:
        k = 2 * dilate_px + 1
        a = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    a3 = a[..., None]
    if blend == "log":
        H = np.exp((1.0 - a3) * np.log(np.maximum(C_lin, EPS)) + a3 * np.log(np.maximum(H_log, EPS))).astype(np.float32)
    else:
        H = ((1.0 - a3) * C_lin + a3 * H_log).astype(np.float32)
    H = np.where(a3 < 1e-3, C_lin, H)                       # exact copy where the mask is zero
    info["alpha_mean"] = round(float(a.mean()), 5)
    info["n_hot"] = 0
    if hot_fix:
        lum = luminance(H)
        thr = hot_ratio * max(float(np.percentile(lum, 99.9)), EPS)
        hot = (lum > thr).astype(np.uint8)
        if hot.any():
            n, lab, st, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
            small = np.zeros_like(hot)
            for i in range(1, n):
                if st[i, cv2.CC_STAT_AREA] <= 4:
                    small[lab == i] = 1
            if small.any():
                med = cv2.medianBlur(np.clip(H, 0, 65504).astype(np.float32), 3) if H.dtype == np.float32 else H
                H = np.where(small[..., None] > 0, med, H)
                info["n_hot"] = int(small.sum())
    return H, info


def compare_hdr(pred, Hs, M=1e4, bands=((1.0, 10.0), (10.0, 100.0), (100.0, 1e4))):
    """Metrics on luminance. logMAE on log1p; bands are GT-luminance ranges (EV0 units)."""
    lp, lg = luminance(pred), luminance(Hs)
    lgc = np.minimum(lg, M)
    out = {}
    for tag, ref in (("capped", lgc), ("full", lg)):
        d = np.abs(np.log1p(lp) - np.log1p(ref))
        out[tag] = {"logMAE": round(float(d.mean()), 5),
                    "logLumaCorr": round(float(np.corrcoef(np.log1p(lp).ravel(), np.log1p(ref).ravel())[0, 1]), 5),
                    "mean_ratio": round(float(lp.mean() / max(ref.mean(), EPS)), 4),
                    "p999_ratio": round(float(np.percentile(lp, 99.9) / max(np.percentile(ref, 99.9), EPS)), 4),
                    "p99_ratio": round(float(np.percentile(lp, 99.0) / max(np.percentile(ref, 99.0), EPS)), 4),
                    "peak_gt": round(float(ref.max()), 2), "peak_pred": round(float(lp.max()), 2)}
    d = np.abs(np.log(np.maximum(lp, EPS)) - np.log(np.maximum(lg, EPS)))
    for lo, hi in bands:
        m = (lg >= lo) & (lg < hi)
        key = f"band_{lo:g}_{hi:g}"
        out[key] = {"n_px": int(m.sum()), "logMAE_nats": round(float(d[m].mean()), 5) if m.any() else None,
                    "ratio_median": round(float(np.exp(np.median(np.log(np.maximum(lp[m], EPS)) - np.log(lg[m])))), 4) if m.any() else None,
                    "energy_ratio": round(float(lp[m].sum() / max(lg[m].sum(), EPS)), 4) if m.any() else None}
    out["pct_px_above_M"] = round(100 * float((lg > M).mean()), 5)
    out["peak_over_p999_pred"] = round(float(lp.max() / max(np.percentile(lp, 99.9), EPS)), 2)
    return out
