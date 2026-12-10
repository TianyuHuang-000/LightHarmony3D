#!/usr/bin/env python
"""HDR/EXR IO + exposure/tonemap helpers (also used to build the LoRA's training pairs).

Reads Poly Haven `.hdr` (Radiance) and Laval `.exr` (OpenEXR) equirect panoramas as
float32 linear RGB, and turns a linear HDR into LDR PNGs at a ladder of exposure stops.

Exposure model:
  s0  = auto-exposure scale so EV0 tonemaps to ~18% grey (log-average luminance).
  L_k = srgb_oetf( clip(H * s0 * 2^k, 0, 1) )      # 8-bit LDR at stop k
sRGB OETF is invertible (srgb_eotf), so the ladder can be reversed.
"""
import os
# OpenCV must know to enable the OpenEXR codec BEFORE it is imported.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import glob
import numpy as np
import cv2

EPS = 1e-6


# ----------------------------- reading -----------------------------
def _read_exr(path):
    """OpenEXR -> float32 HxWx3 RGB. cv2 CANNOT read PIZ-compressed EXR (Laval uses PIZ), and
    Laval channels are HALF. We FORCE OpenEXR to output FLOAT so it does the half->float conversion
    itself — never infer dtype from an Imath PixelType constant (that silently mis-decodes)."""
    import OpenEXR, Imath
    f = OpenEXR.InputFile(path)
    h = f.header(); dw = h["dataWindow"]
    W = dw.max.x - dw.min.x + 1
    Hh = dw.max.y - dw.min.y + 1
    FLOAT = Imath.PixelType(Imath.PixelType.FLOAT)
    chans = h["channels"]
    names = ("R", "G", "B") if "R" in chans else tuple(list(chans)[:3])

    def ch(name):
        a = np.frombuffer(f.channel(name, FLOAT), dtype=np.float32)
        if a.size != W * Hh:
            raise IOError(f"EXR channel {name} size {a.size} != {W*Hh} in {path}")
        return a.reshape(Hh, W)

    return np.stack([ch(n) for n in names], axis=-1)


def read_hdr(path):
    """Return float32 HxWx3 linear RGB. .exr via OpenEXR (PIZ+HALF safe), else cv2 (.hdr)."""
    if path.lower().endswith(".exr"):
        img = _read_exr(path)
    else:
        img = cv2.imread(path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
        if img is None:
            raise IOError(f"cv2 failed to read HDR: {path}")
        img = np.asarray(img, dtype=np.float32)
        if img.ndim == 2:                     # grayscale -> 3ch
            img = np.repeat(img[:, :, None], 3, axis=2)
        if img.shape[2] > 3:                  # drop alpha/extra channels
            img = img[:, :, :3]
        img = img[:, :, ::-1]                 # BGR -> RGB
    img = np.nan_to_num(img, nan=0.0, posinf=np.finfo(np.float32).max, neginf=0.0)
    img = np.ascontiguousarray(img, dtype=np.float32)
    np.clip(img, 0.0, None, out=img)          # radiance is non-negative
    return img


def resize_equirect(img, width, height):
    """Resize to (height, width). INTER_AREA for downscale, INTER_LINEAR for up."""
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if (width < w or height < h) else cv2.INTER_LINEAR
    return cv2.resize(img, (width, height), interpolation=interp)


# ----------------------------- exposure -----------------------------
def luminance(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def cos_lat_weight(height):
    """Solid-angle weight per equirect row (cos of latitude), shape (height,1)."""
    lat = (np.arange(height, dtype=np.float32) + 0.5) / height * np.pi - np.pi / 2.0
    return np.cos(lat)[:, None]


def auto_exposure_scale(H, key=0.18, use_cos_weight=True):
    """s0 mapping the (solid-angle-weighted) log-average luminance to `key` (18% grey).
    Log-average damps small very-bright sources so the scene, not the sun, sets exposure."""
    L = luminance(H)
    logL = np.log(L + EPS)
    if use_cos_weight:
        w = cos_lat_weight(H.shape[0])
        logavg = float(np.sum(logL * w) / (np.sum(w) * H.shape[1]))
    else:
        logavg = float(np.mean(logL))
    lavg = np.exp(logavg)
    return float(key / (lavg + EPS))


# ----------------------------- tonemap (sRGB) -----------------------------
def srgb_oetf(lin):
    """linear [0,1] -> sRGB-encoded [0,1] (forward, for display/LDR)."""
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def srgb_eotf(enc):
    """sRGB-encoded [0,1] -> linear [0,1] (inverse, for HDR merge)."""
    enc = np.clip(enc, 0.0, 1.0)
    return np.where(enc <= 0.04045, enc / 12.92, np.power((enc + 0.055) / 1.055, 2.4))


def hdr_to_ldr_u8(H, s0, k):
    """linear HDR -> 8-bit sRGB LDR at exposure stop k. Returns uint8 HxWx3 (RGB)."""
    lin = H * (s0 * (2.0 ** k))
    enc = srgb_oetf(lin)
    return np.clip(enc * 255.0 + 0.5, 0, 255).astype(np.uint8)


# ----------------------------- png IO -----------------------------
def save_png_rgb(path, u8_rgb):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, u8_rgb[:, :, ::-1])          # RGB -> BGR for cv2


def save_exr_rgb(path, f32_rgb):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, f32_rgb[:, :, ::-1].astype(np.float32))


# ----------------------------- dataset discovery -----------------------------
DEFAULT_SOURCES = {
    "polyhaven": "diffusion_train_data/polyhaven_hdri/*.hdr",
    "laval_indoor": "diffusion_train_data/laval_indoor_hdr/IndoorHDRDataset2018/*.exr",
    "laval_outdoor": "diffusion_train_data/laval_outdoor_hdr/outdoorPanosExr/*.exr",
}


def list_sources(root, sets):
    """Return sorted list of (set_name, path). `sets` = iterable of DEFAULT_SOURCES keys."""
    out = []
    for name in sets:
        pat = os.path.join(root, DEFAULT_SOURCES[name])
        for p in sorted(glob.glob(pat)):
            out.append((name, p))
    return out


if __name__ == "__main__":
    # tiny self-test on one file if a path is given
    import sys
    if len(sys.argv) > 1:
        H = read_hdr(sys.argv[1])
        H = resize_equirect(H, 1024, 512)
        s0 = auto_exposure_scale(H)
        print(f"shape={H.shape} dtype={H.dtype} max={H.max():.3f} s0={s0:.4f}")
        for k in (-8, -4, 0, 2, 4):
            u8 = hdr_to_ldr_u8(H, s0, k)
            print(f"  EV{k:+d}: mean={u8.mean():.1f} clipped%={100*(u8==255).mean():.2f}")
        # round-trip check
        u8 = hdr_to_ldr_u8(H, s0, 0)
        lin = srgb_eotf(u8.astype(np.float32) / 255.0)
        print("srgb round-trip max abs err:",
              float(np.max(np.abs(lin - np.clip(H * s0, 0, 1)))))
    else:
        print("usage: python -m lightharmony3d.envmap.hdr_io <file.hdr|.exr>  (self-test)")
