"""Compositing keys: how the insertion passes are combined with the background rendering of the empty scene.

Every key re-composites the same render passes -- R0 (scene mesh only), R1 (scene mesh + object), O (object alone, RGBA) and M (the
occlusion-aware coverage of the object) -- onto the background; the keys differ only in the shadow / bounce ratio S that multiplies the
linear background and in the coverage:
  C0_paper   shaped ratio: S~ = max(S^0.9, 0.15), S^ = 1 - 0.9 (1 - S~)   (darkest shadow 0.235 x background)
  C1_raw     the rendered ratio S = R1 / R0 as is (per channel, <= 4)
  C2_dark    C1 restricted to darkening (S <= 1): no bounce / reflected light from the object onto the scene
  C3_lum     C1 on luminance: one grey ratio for all channels (no coloured shadows / colour bleeding)
  C4_floor   C1 with a 5 % floor (shadows never darker than 0.05 x background; guards against render noise and mesh holes)
  C5_binM    C1 with the occlusion coverage M binarised at 0.5 (hard object edge against the scene)
  C6_lam     the strength part of C0 only: S^ = 1 - 0.9 (1 - S)
  C7_floor15 the floor part of C0 only: max(S, 0.15)
  K1_diff    differential rendering (Debevec): B_lin + (R1 - R0), written as the equivalent ratio on B_lin (<= 4)
  K2_noise   noise-adaptive ratio S = (R1 + k) / (R0 + k), k = 4 x the render noise level of R0 (robust MAD of the 3x3 Laplacian of its
             luminance): dark / noisy receivers move towards 1 by themselves (no hand-set floor or strength)
  K3_guided  the C1 ratio guided-filtered (He et al., r 4 px, eps 1e-3) with the background's display luminance as the guide: shadow
             edges follow the Gaussian background, mesh / sampling noise is smoothed
  K4_conf    C1 shrunk towards 1 where the mesh render R0 does not explain the background: S' = 1 + c (S - 1), c = the SSIM
             contrast-structure term of log luminance (R0 vs B_lin) in a 15 px window (C = 0.01), clipped to [0, 1]
  K5_all     K2 -> K3 -> K4
B_lin / B_disp: the background in linear / display encoding (only the K keys that need it receive it, see needs_bg).

Keys with "meblend" blend the ratio towards 1 under the object by the VISIBLE coverage instead of the alpha a of the O pass:
    Sh = S (1 - Me) + Me,   Me = min(coverage(M), a)
With the alpha blend Sh = S (1 - a) + a, wherever the scene mesh hides part of the object (base sunk into a surface, object behind
furniture) a ~ 1 while nothing of the object is pasted (Me = 0): the background shows there without its shadow, a bright band between
the object and its shadow.  The Me blend changes only that line (same ratio, same coverage, same encode / decode):
  C1m        C1_raw + Me blend      (default; the compositing of the reported LightBench numbers)
  C0m        C0_paper + Me blend
  K3m        K3_guided + Me blend
For a key without "meblend", compose_srgb is the alpha-blend compositing.

compose_srgb: LightBench, sRGB display encoding of background and result."""
import numpy as np
from lightharmony3d.insertion.composite import composite_v2, shadow_ratio_linear, shape_ratio_v2
from lightharmony3d.color import srgb_to_linear

LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)
VARIANTS = {
    "C0_paper": dict(gamma=0.9, floor=0.15, lam=0.9),
    "C1_raw": dict(),
    "C2_dark": dict(dark=True),
    "C3_lum": dict(lum=True),
    "C4_floor": dict(floor=0.05),
    "C5_binM": dict(binM=True),
    "C6_lam": dict(lam=0.9),
    "C7_floor15": dict(floor=0.15),
    "K1_diff": dict(diff=True),
    "K2_noise": dict(noise_k=4.0),
    "K3_guided": dict(guided=(4, 1e-3)),
    "K4_conf": dict(conf=(15, 0.01)),
    "K5_all": dict(noise_k=4.0, guided=(4, 1e-3), conf=(15, 0.01)),
}
BASE = {"C1m": "C1_raw", "C0m": "C0_paper", "K3m": "K3_guided"}     # Me-blend keys and the key whose ratio / coverage they use
VARIANTS.update({k: dict(VARIANTS[b], meblend=True) for k, b in BASE.items()})


def get(key):
    """the parameter dict of a compositing key"""
    return VARIANTS[key]


def needs_bg(v): return bool(v.get("diff") or v.get("guided") or v.get("conf"))


def _box(x, r):
    import cv2
    return cv2.boxFilter(x.astype(np.float32), -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)


def guided_filter(I, p, r, eps):
    """guided filter (He et al.), grey guide I (H, W), input p (H, W) or (H, W, C)"""
    if p.ndim == 3: return np.stack([guided_filter(I, p[..., c], r, eps) for c in range(p.shape[2])], -1)
    mI, mp = _box(I, r), _box(p, r); vI = _box(I * I, r) - mI * mI; cIp = _box(I * p, r) - mI * mp
    a = cIp / (vI + eps); b = mp - a * mI
    return _box(a, r) * I + _box(b, r)


def noise_sigma(L, valid):
    """Gaussian-equivalent noise level of a render: 1.4826 MAD of the 3x3 Laplacian / sqrt(20) over the valid pixels"""
    import cv2
    lap = cv2.Laplacian(L.astype(np.float32), cv2.CV_32F, ksize=1); x = np.abs(lap[valid])
    return 1.4826 * float(np.median(x)) / np.sqrt(20.0) if x.size else 0.0


def conf_map(R0, B_lin, w, C):
    """how well the mesh render explains the background, per pixel in [0, 1]: SSIM contrast-structure term of log luminance"""
    a = np.log(np.maximum(R0[..., :3] @ LUM, 1e-4)); b = np.log(np.maximum(B_lin[..., :3] @ LUM, 1e-4)); r = w // 2
    ma, mb = _box(a, r), _box(b, r); va = np.maximum(_box(a * a, r) - ma * ma, 0); vb = np.maximum(_box(b * b, r) - mb * mb, 0)
    cov = _box(a * b, r) - ma * mb
    return np.clip((2 * cov + C) / (va + vb + C), 0.0, 1.0).astype(np.float32)


def ratio(R0, R1, v, B_lin=None, B_disp=None):
    """the shadow / bounce ratio of a key, (H, W, 3) float32 (B_lin / B_disp: the background, only for the K keys that use it)"""
    if v.get("diff"):
        valid = (R0[..., 3] > 0) & (R1[..., 3] > 0); D = np.where(valid[..., None], R1[..., :3] - R0[..., :3], 0.0)
        Bl = B_lin[..., :3].astype(np.float32); S = np.ones(Bl.shape, np.float32); ok = Bl > 1e-4
        S[ok] = (Bl[ok] + D[ok]) / Bl[ok]
        return np.clip(S, 0.0, 4.0).astype(np.float32)
    if v.get("noise_k"):
        valid = (R0[..., 3] > 0) & (R1[..., 3] > 0); k = v["noise_k"] * noise_sigma(R0[..., :3] @ LUM, valid)
        S = np.ones(R0[..., :3].shape, np.float32); m = np.repeat(valid[..., None], 3, 2)
        S[m] = (R1[..., :3][m] + k) / (R0[..., :3][m] + k + 1e-6); S = np.clip(S, 0.0, 4.0)
    elif v.get("guided") or v.get("conf"):
        S = shadow_ratio_linear(R0, R1, max_ratio=4.0)
    else:
        S = None
    if S is not None:
        if v.get("guided"):
            r, eps = v["guided"]; I = np.clip(B_disp[..., :3], 0, 1) @ LUM
            S = np.clip(guided_filter(I.astype(np.float32), S.astype(np.float32), r, eps), 0.0, 4.0)
        if v.get("conf"):
            w, C = v["conf"]; c = conf_map(R0, B_lin, w, C); S = 1.0 + c[..., None] * (S - 1.0)
        return S.astype(np.float32)
    if v.get("lum"):
        a0 = (R0[..., 3] > 0) & (R1[..., 3] > 0)
        L0, L1 = R0[..., :3] @ LUM, R1[..., :3] @ LUM
        s = np.ones(L0.shape, np.float32); ok = a0 & (L0 > 2e-3); s[ok] = L1[ok] / (L0[ok] + 1e-6)
        S = np.repeat(np.clip(s, 0.0, 4.0)[..., None], 3, 2)
    else:
        S = shadow_ratio_linear(R0, R1, max_ratio=4.0)
    if v.get("dark"): S = np.minimum(S, 1.0)
    g, fl, lam = v.get("gamma", 1.0), v.get("floor", 0.0), v.get("lam", 1.0)
    if g != 1.0 or fl > 0 or lam != 1.0: S = shape_ratio_v2(S, gamma=g, min_ratio=fl, strength=lam)
    return S.astype(np.float32)


def coverage(M, v):
    M = M[..., 0] if M.ndim == 3 else M
    return (M > 0.5).astype(np.float32) if v.get("binM") else M


def _w(v, al, Me):
    return Me if v.get("meblend") else al


def compose_srgb(R0, R1, O, M, bg, v, O_disp=None):
    """sRGB display compositing; v["meblend"] -> the ratio is blended with Me = min(coverage, a) instead of a.
    O_disp: a display-encoded RGBA of the object to paste (default sRGB(O / a))."""
    from lightharmony3d.common import srgb_oetf  # noqa: E402
    S = ratio(R0, R1, v, *((srgb_to_linear(bg[..., :3]), bg[..., :3]) if needs_bg(v) else ())); al = O[..., 3]
    Mc = coverage(M, v); w = _w(v, al, np.minimum(Mc, al)); S = S * (1 - w[..., None]) + w[..., None]
    Od = O_disp if O_disp is not None else np.concatenate([srgb_oetf(O[..., :3] / np.maximum(al[..., None], 1e-6)), al[..., None]], -1)
    return composite_v2(S, bg, Od, Mc, obj_alpha=al)
