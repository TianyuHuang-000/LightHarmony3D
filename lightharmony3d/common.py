"""Small shared helpers of the LightBench insertion-point evaluation: test points, EXR / PNG I/O, the photographs' response, masks."""
import json, os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from lightharmony3d import paths  # noqa: E402

SCENES = ["s1_bedroom", "s2_billiards", "s3_livingroom", "s4_courtyard", "s5_park", "s6_street"]
LUM = np.array([0.2126, 0.7152, 0.0722])


def testpoints(scene):
    return json.load(open(paths.testpoints_json(scene)))


def method_probe(P, dz=0.30):
    """Where the method renders its panorama: above the test point, dz over the object's top ("object top + 0.3 m").
    A Gaussian-splatting panorama rendered 10-17 cm above the support is unusable (the capture cameras never looked from
    there: giant splats, wrong view-dependent colour), so the method does not use the ground-truth probe height; the
    ground-truth probe stays at the object (envmap.exr of the test point)."""
    z0 = P["panel"]["z_top"] if P.get("panel") else P["support_z"]          # test points without a panel: the object rests on the original surface
    return [P["probe"][0], P["probe"][1], z0 + P["object_height_m"] + dz]


def read_exr(path):
    """float32 RGB (H, W, 3) or RGBA (H, W, 4), channel order RGB(A)"""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None: raise FileNotFoundError(path)
    im = im.astype(np.float32)
    if im.ndim == 2: im = np.repeat(im[..., None], 3, -1)
    return im[..., [2, 1, 0] + ([3] if im.shape[2] == 4 else [])]


def write_exr(path, rgb):
    cv2.imwrite(str(path), np.ascontiguousarray(rgb[..., ::-1].astype(np.float32)))


def read_png(path):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None: raise FileNotFoundError(path)
    if im.ndim == 2: return im.astype(np.float32) / 255.0
    return im[..., [2, 1, 0] + ([3] if im.shape[2] == 4 else [])].astype(np.float32) / 255.0


def write_png(path, rgb01):
    a = (np.clip(rgb01, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    cv2.imwrite(str(path), a if a.ndim == 2 else np.ascontiguousarray(a[..., ::-1]))


def srgb_oetf(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def srgb_eotf(v):
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))


def display(radiance, ev):
    """the photographs' response: Blender Standard view at the scene's fixed exposure = sRGB OETF(radiance * 2^EV)"""
    return srgb_oetf(radiance * (2.0 ** ev))


def psnr(a, b, mask=None):
    d = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    if mask is not None:
        if mask.sum() == 0: return float("nan")
        d = d[mask]
    return float(10 * np.log10(1.0 / max(d.mean(), 1e-12)))


# shadow / effect mask rule of the ground truth; the evaluation (evaluation.envmap_eval) applies the same rule to the predictions
THR, MIN_PX = 2.0 / 255.0, 150          # display luminance drop after a 2 px Gaussian; minimum connected component
NOISE_K, NOISE_WIN = 3.0, 31             # noise-aware floor: NOISE_K x local RMS of the two-seed difference (window NOISE_WIN px)


def noise_thr(plain_disp, seed1_exr, ev):
    """per-pixel threshold max(THR, NOISE_K x local render noise); THR alone if the seed-1 reference is missing"""
    if not os.path.exists(seed1_exr): return np.full(plain_disp.shape[:2], THR, np.float32)
    dn = cv2.GaussianBlur(((plain_disp - display(read_exr(seed1_exr)[..., :3], ev)) @ LUM).astype(np.float32), (0, 0), 2.0)
    rms = np.sqrt(cv2.blur(dn * dn, (NOISE_WIN, NOISE_WIN)))
    return np.maximum(THR, NOISE_K * rms).astype(np.float32)


def clean(m, min_px):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[lab]
