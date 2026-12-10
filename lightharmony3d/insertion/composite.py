#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shadow-ratio compositing of an inserted object over a background image.

Two receiver renders of the scene mesh, without (R0) and with (R1) the object, give the ratio S = R1 / R0 of the light the
object removes from (or adds to) the receiver.  The background is multiplied by the shaped ratio and the object pass is
laid over it with its (occlusion-aware) mask.

  compute_shadow_ratio_rgba / soften_shadow_ratio / composite_with_shadow / process_one_base / main
      ratio and composite on 8-bit display PNGs (luminance, per-channel sRGB or per-channel linear ratio)
  read_exr_rgba / shadow_ratio_linear / shape_ratio_v2 / composite_v2
      linear-space variant on scene-linear EXR passes: S > 1 (bounce light) is kept, the mask is continuous;
      this is the compositor of the LightBench insertion evaluation
"""

import logging
import os
import argparse
import glob

import cv2
import numpy as np

from lightharmony3d.color import srgb_to_linear, linear_to_srgb
from lightharmony3d.image_io import read_image_rgba, read_image_rgb, save_rgb

logger = logging.getLogger(__name__)


# ---------- helpers ----------

def compute_shadow_ratio_rgba(R0_rgba, R1_rgba,
                              use_luminance=True,
                              eps=1e-6,
                              min_L0=0.02,      # lower bound of the receiver brightness without the object
                              min_L1=0.01,      # lower bound of the receiver brightness with the object
                              return_rgba=False,
                              linear_space=False):
    """
    Shadow ratio S = R1 / R0, clipped to [0, 1].

    The caller selects the mode through use_luminance and linear_space:
      - use_luminance=True,  linear_space=False  -> scalar luminance ratio (default)
      - use_luminance=False, linear_space=False  -> per-channel ratio of the sRGB values
      - use_luminance=False, linear_space=True   -> per-channel ratio of the linear values
    """
    R0 = R0_rgba.astype(np.float32)
    R1 = R1_rgba.astype(np.float32)

    if R0.shape != R1.shape:
        raise ValueError(f"shape mismatch: R0 {R0.shape}, R1 {R1.shape}")
    if R0.ndim != 3 or R0.shape[2] < 4:
        raise ValueError("expect RGBA with shape (H,W,4)")

    rgb0 = R0[..., :3]
    rgb1 = R1[..., :3]
    a0   = R0[..., 3]
    a1   = R1[..., 3]

    # convert to linear values first if the ratio is taken in linear space
    if linear_space:
        rgb0 = srgb_to_linear(rgb0)
        rgb1 = srgb_to_linear(rgb1)

    # ---- valid region: pixels where both renders have alpha ----
    valid = (a0 > 0.0) & (a1 > 0.0)

    if use_luminance:
        w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        L0 = np.dot(rgb0, w)
        L1 = np.dot(rgb1, w)

        # take the ratio only where both renders are bright enough; darker pixels count as unshadowed
        stable = (L0 > min_L0) & (L1 > min_L1)
        valid = valid & stable

        S_scalar = np.ones_like(L0, dtype=np.float32)
        S_scalar[valid] = L1[valid] / (L0[valid] + eps)

        S_scalar = np.clip(S_scalar, 0.0, 1.0)

        S_rgb = np.repeat(S_scalar[..., None], 3, axis=2)
    else:
        # per-channel ratio (differential rendering, as in Debevec's light-probe object insertion)
        S_rgb = np.ones_like(rgb0, dtype=np.float32)

        # per-channel stability check
        stable = (rgb0 > min_L0) & (rgb1 > min_L1)
        ch_valid = np.repeat(valid[..., None], 3, axis=2) & stable

        S_rgb[ch_valid] = rgb1[ch_valid] / (rgb0[ch_valid] + eps)
        S_rgb = np.clip(S_rgb, 0.0, 1.0)

    if return_rgba:
        S_a = a0.astype(np.float32)
        S = np.concatenate([S_rgb, S_a[..., None]], axis=2)
    else:
        S = S_rgb

    return S



def soften_shadow_ratio(S,
                        gamma=0.6,
                        min_ratio=0.3,
                        strength=1.0):
    """
    Soften the shadow ratio S so that shadows are neither too dark nor too hard.

    Args:
        S : np.ndarray
            shadow ratio, HxW or HxWx3, nominally in [0, 1].
        gamma : float
            gamma compression, 0 < gamma <= 1
            - smaller -> lighter shadows (S^gamma moves towards 1)
            - gamma = 1 means no compression
        min_ratio : float
            lower bound of the ratio, limits how dark a shadow can get.
        strength : float
            overall shadow strength in [0, 1]:
            - 1.0 = S is applied fully
            - 0.5 = half the shadow
            - 0.0 = no shadow (S becomes 1 everywhere)
    """
    S = S.astype(np.float32)

    # 1) gamma compression
    if gamma is not None and gamma > 0 and gamma != 1.0:
        S_gamma = np.power(S, gamma)
    else:
        S_gamma = S

    # 2) overall shadow strength
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength < 1.0:
        S_soft = 1.0 - strength * (1.0 - S_gamma)
    else:
        S_soft = S_gamma

    # 3) lower bound
    if min_ratio is not None:
        S_soft = np.clip(S_soft, float(min_ratio), 1.0)

    return S_soft


def composite_with_shadow(shadow_ratio,
                          bg,
                          obj,
                          obj_mask,
                          linear_space=False):
    """
    shadow_ratio : (H,W) or (H,W,3), float32 [0,1]
    bg           : (H,W,3) or (H,W,4), float32 [0,1], RGB(A) (sRGB)
    obj          : (H,W,3), float32 [0,1], RGB (sRGB)
    obj_mask     : (H,W) or (H,W,1), float32 [0,1]
    linear_space : bool, multiply and blend in linear space

    Returns:
        comp_rgb : (H,W,3), float32 [0,1] (sRGB)
    """
    # float32 throughout
    S = shadow_ratio.astype(np.float32)
    B = bg.astype(np.float32)
    O = obj.astype(np.float32)
    M = obj_mask.astype(np.float32)

    # drop the background alpha, use RGB only
    if B.ndim == 3 and B.shape[2] == 4:
        B_rgb = B[..., :3]
    else:
        B_rgb = B

    # bring S to (H,W,3)
    if S.ndim == 2:
        S = S[..., None]
    if S.shape[2] == 1:
        S = np.repeat(S, 3, axis=2)

    # bring the mask to (H,W,1)
    if M.ndim == 2:
        M = M[..., None]

    if linear_space:
        # multiply and blend in linear space
        B_lin = srgb_to_linear(B_rgb)
        O_lin = srgb_to_linear(O)

        # S is already a linear-space ratio
        B_shadowed_lin = B_lin * S
        comp_lin = B_shadowed_lin * (1.0 - M) + O_lin * M

        # back to sRGB
        comp_rgb = linear_to_srgb(np.clip(comp_lin, 0.0, 1.0))
    else:
        # multiply the sRGB values directly
        B_shadowed = B_rgb * S
        comp_rgb = B_shadowed * (1.0 - M) + O * M

    return comp_rgb


# ---------- linear-space variant: linear-space ratio, S > 1 kept, continuous occlusion-aware alpha ----------

def read_exr_rgba(path):
    """Scene-linear RGBA (associated alpha) as float32 [H,W,4]; cv2's EXR reader is opt-in."""
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    img = img.astype(np.float32)
    if img.ndim == 2:
        img = np.stack([img] * 3 + [np.ones_like(img)], axis=-1)
    if img.shape[2] == 3:
        img = np.concatenate([img[..., ::-1], np.ones(img.shape[:2] + (1,), np.float32)], axis=-1)
    else:
        img = img[..., [2, 1, 0, 3]]
    return img


def shadow_ratio_linear(R0_lin, R1_lin, min_R0=2e-3, max_ratio=4.0, eps=1e-6):
    """Per-channel S = R1/R0 on scene-linear receiver renders (the shadow ratio of the method, without the <= 1 clip).

    S > 1 (bounce / colour bleeding from the object onto the receiver) is kept, bounded by max_ratio.
    Pixels where the receiver is missing (alpha 0) or too dark to give a stable ratio get S = 1.
    """
    rgb0, rgb1 = R0_lin[..., :3], R1_lin[..., :3]
    valid = (R0_lin[..., 3] > 0.0) & (R1_lin[..., 3] > 0.0)
    S = np.ones_like(rgb0, dtype=np.float32)
    ch = np.repeat(valid[..., None], 3, axis=2) & (rgb0 > min_R0)
    S[ch] = rgb1[ch] / (rgb0[ch] + eps)
    return np.clip(S, 0.0, float(max_ratio))


def shape_ratio_v2(S, gamma=0.9, min_ratio=0.15, strength=0.9):
    """Ratio shaping of the method, applied to both darkening (S<1) and brightening (S>1):
    S~ = max(S^gamma, s_min);  S^ = 1 - lambda (1 - S~)."""
    S = S.astype(np.float32)
    St = np.power(np.clip(S, 0.0, None), float(gamma)) if gamma and gamma != 1.0 else S
    St = np.maximum(St, float(min_ratio))
    return 1.0 - float(strength) * (1.0 - St)


def composite_v2(S_hat, bg_srgb, obj_display_rgba, mask, obj_alpha=None):
    """comp = phi^-1( phi(B) * S^ ) (1 - M) + O_display * M.

    bg_srgb          : GS background, sRGB float [H,W,3|4]
    obj_display_rgba : object pass in the display transform of the ground-truth images, straight alpha
    mask             : occlusion-aware coverage in [0,1] (continuous; NOT binarised)
    obj_alpha        : optional object coverage without occlusion; the effective alpha is min(mask, obj_alpha)
    """
    B = bg_srgb[..., :3].astype(np.float32)
    O = obj_display_rgba[..., :3].astype(np.float32)
    M = mask.astype(np.float32)
    if M.ndim == 3:
        M = M[..., 0]
    if obj_alpha is not None:
        M = np.minimum(M, obj_alpha.astype(np.float32))
    M = np.clip(M, 0.0, 1.0)[..., None]
    B_shadowed = linear_to_srgb(np.clip(srgb_to_linear(B) * S_hat, 0.0, 1.0))
    return B_shadowed * (1.0 - M) + O * M



def read_mask_from_alpha_or_file(obj_rgba, mask_path=None):
    """
    Object mask from the alpha of the object RGBA by default;
    if mask_path is given and exists, the mask file replaces the alpha.
    Returns a float32 mask (H,W) in {0,1}.
    """
    alpha = obj_rgba[..., 3]  # (H,W)

    if mask_path is not None and os.path.isfile(mask_path):
        m = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        logger.debug("mask range: %s %s", m.min(), m.max())
        if m is None:
            raise FileNotFoundError(mask_path)
        m = m.astype(np.float32) / 255.0
        if m.ndim == 3:
            m = m[..., 0]  # any channel
        mask = m
    else:
        mask = alpha

    # binarise to 0/1
    mask01 = (mask > 0.7).astype(np.float32)
    return mask01




# ---------- batch driver on display PNGs ----------

def process_one_base(input_dir, output_dir, base,
                     gamma, min_ratio, strength,
                     no_soften=False,
                     shadow_mode='luminance'):
    """
    Full composite of one base name from the files
      base_scene_hdr.png
      base_objects_scene_hdr.png
      base_composite_gs_layer.png
      base_object_hdr.png

    shadow_mode:
      'luminance'    - scalar luminance ratio (default)
      'per_channel'  - per-channel ratio of the sRGB values
      'linear'       - per-channel ratio of the linear values
    """
    use_luminance = (shadow_mode == 'luminance')
    linear_space  = (shadow_mode == 'linear')
    # file names
    scene0_path = os.path.join(input_dir, f"{base}_scene_hdr.png")
    scene1_path = os.path.join(input_dir, f"{base}_objects_scene_hdr.png")
    bg_path     = os.path.join(input_dir, f"{base}_composite_gs_layer.png")
    obj_path    = os.path.join(input_dir, f"{base}_object_hdr.png")
    mask_path   = os.path.join(input_dir, f"{base}_object_mask.png")  # optional

    logger.info("Processing base: %s", base)
    logger.debug("  scene0: %s", scene0_path)
    logger.debug("  scene1: %s", scene1_path)
    logger.debug("  bg    : %s", bg_path)
    logger.debug("  obj   : %s", obj_path)

    # all inputs must exist
    for p in [scene0_path, scene1_path, bg_path, obj_path]:
        if not os.path.isfile(p):
            logger.warning("missing file, skip this base: %s", p)
            return

    # 1) receiver without / with the object (RGBA)
    R0_rgba = read_image_rgba(scene0_path)
    R1_rgba = read_image_rgba(scene1_path)

    if R0_rgba.shape != R1_rgba.shape:
        logger.warning("scene size mismatch, skip: %s vs %s", R0_rgba.shape, R1_rgba.shape)
        return

    # 2) shadow ratio S (H,W,3)
    S = compute_shadow_ratio_rgba(R0_rgba, R1_rgba,
                                  use_luminance=use_luminance,
                                  return_rgba=False,
                                  linear_space=linear_space)
    save_rgb(os.path.join(output_dir, f"{base}_shadow_ratio.png"), S)

    if not no_soften:
        S_soft = soften_shadow_ratio(S, gamma=gamma,
                                     min_ratio=min_ratio,
                                     strength=strength)
        save_rgb(os.path.join(output_dir, f"{base}_shadow_ratio_soft.png"), S_soft)
        S_used = S_soft
    else:
        S_used = S

    # 3) background (Gaussian-splatting layer) and object
    BG_rgba = read_image_rgba(bg_path)
    OBJ_rgba = read_image_rgba(obj_path)
    OBJ_rgb = OBJ_rgba[..., :3]

    # 4) object mask (object alpha, replaced by base_object_mask.png if that file exists)
    mask01 = read_mask_from_alpha_or_file(OBJ_rgba, mask_path=mask_path)
    # save the mask for inspection
    save_rgb(os.path.join(output_dir, f"{base}_obj_mask.png"),
             np.repeat(mask01[..., None], 3, axis=2))

    # 5) composite
    comp_rgb = composite_with_shadow(
        shadow_ratio=S_used,
        bg=BG_rgba,
        obj=OBJ_rgb,
        obj_mask=mask01,
        linear_space=linear_space
    )

    save_rgb(os.path.join(output_dir, f"{base}_composite_refine.png"), comp_rgb)
    logger.info("outputs saved for base: %s", base)


def main():
    parser = argparse.ArgumentParser(
        description="Batch shadow-ratio + composite for LightHarmony3D pipeline"
    )
    parser.add_argument("--input_dir", type=str, required=True,
                        help="input folder with the *_scene_hdr.png, *_objects_scene_hdr.png, ... files")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="output folder")
    parser.add_argument("--gamma", type=float, default=0.6,
                        help="gamma of soften_shadow_ratio (0<gamma<=1)")
    parser.add_argument("--min_ratio", type=float, default=0.3,
                        help="lower bound of the shadow ratio (limits how dark shadows get)")
    parser.add_argument("--strength", type=float, default=1.0,
                        help="overall shadow strength [0,1]")
    parser.add_argument("--no_soften", action="store_true",
                        help="use the raw shadow ratio without softening")
    parser.add_argument("--shadow_mode", type=str, default="luminance",
                        choices=["luminance", "per_channel", "linear"],
                        help="shadow ratio mode: luminance (scalar), per_channel (sRGB per channel), linear (linear space per channel)")
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # every *_objects_scene_hdr.png defines one base name
    pattern = os.path.join(input_dir, "*_objects_scene_hdr.png")
    scene_files = glob.glob(pattern)
    if not scene_files:
        logger.error("no *_objects_scene_hdr.png found in %s", input_dir)
        return

    bases = []
    for path in scene_files:
        name = os.path.basename(path)
        if not name.endswith("_objects_scene_hdr.png"):
            continue
        base = name[:-len("_objects_scene_hdr.png")]
        bases.append(base)

    bases = sorted(set(bases))
    logger.info("found bases: %s", bases)
    logger.info("shadow_mode: %s", args.shadow_mode)

    for base in bases:
        process_one_base(input_dir, output_dir, base,
                         gamma=args.gamma,
                         min_ratio=args.min_ratio,
                         strength=args.strength,
                         no_soften=args.no_soften,
                         shadow_mode=args.shadow_mode)


if __name__ == "__main__":
    main()
