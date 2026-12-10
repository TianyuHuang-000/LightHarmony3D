"""Low-frequency exposure / white-balance correction of a completed panorama against its input (the gain rule of the anchor step).
In linear light, per channel: log(out / in) on the visible, well-exposed pixels (alpha > thr, 0.01 < in < 0.9) is fitted with a
degree-2 polynomial in the equirect coordinates (u, v) (6 coefficients, robust: one trimming pass at 2.5 MAD), the fitted gain map is
extended over the whole panorama (holes get their neighbours' gain) and divided out; the result is re-encoded to sRGB.
Keep-lights variant (used by envmap.complete): the gain fades out on bright input pixels (full correction below input luminance 0.5,
none above 0.9, smoothstep between) and visible pixels that are clipped in the input (any channel >= 250) are kept at least as bright
as the input, so lamps / windows stay at the input level (clipped) while the mid-tones are corrected."""
import numpy as np

LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)
def lin(a): x = a[..., :3].astype(np.float32) / 255; return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
def srgb(x): x = np.clip(x, 0, 1); return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
def psnr(a, b, m): return float(10 * np.log10(255 ** 2 / ((a.astype(np.float32) - b.astype(np.float32)) ** 2)[m].mean()))


def design(h, w):
    v, u = np.mgrid[0:h, 0:w]; u = u / (w - 1) - 0.5; v = v / (h - 1) - 0.5
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1).astype(np.float32)


def fit_gain(out_lin, in_lin, ok):
    """returns gain map (h, w, 3) such that out_lin / gain ~ in_lin on ok"""
    h, w = ok.shape; X = design(h, w); G = np.ones((h, w, 3), np.float32)
    for c in range(3):
        y = np.log(np.maximum(out_lin[..., c], 1e-4) / np.maximum(in_lin[..., c], 1e-4)); m = ok.copy()
        for _ in range(2):
            coef = np.linalg.lstsq(X[m], y[m], rcond=None)[0]; r = y - X @ coef
            mad = np.median(np.abs(r[m] - np.median(r[m]))) + 1e-6; m = ok & (np.abs(r - np.median(r[ok])) < 2.5 * 1.4826 * mad)
        G[..., c] = np.exp(X @ coef)
    return G


def stats(A, P, vis):
    Al, Pl = lin(A), lin(P); La, Lp = Al @ LUM, Pl @ LUM; mid = vis & (Lp >= 0.02) & (Lp < 0.2)
    return dict(vis_psnr=psnr(A, P, vis), lin_mean=float(La[vis].mean() / Lp[vis].mean()), lin_mid=float(np.median(La[mid] / np.maximum(Lp[mid], 1e-4))) if mid.sum() > 50 else None,
                lin_rgb=[float(Al[vis][:, c].mean() / Pl[vis][:, c].mean()) for c in range(3)])
