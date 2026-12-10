"""Composited LightBench frames of one environment-map variant: one PNG per test view, from existing render passes (read only on them).

Inputs of a test view (insertion point <point>, view <vK>):
  paths.render_root(scene, render)/<variant>/<point>/<vK>/{R0, R1, O}.exr    insertion passes (insertion/session.py)
  paths.render_root(scene, render)/_mask/<point>/<vK>/M_alpha.png             occlusion-aware coverage of the object
  paths.background_dir(scene)/<point>_<vK>.png                                Gaussian rendering of the empty scene (background)
Output: paths.frames_dir(scene, variant, comp, render)/<point>_<vK>.png, compose.compose_srgb with the key --comp (default C1m),
8-bit (rounded).  Views whose passes, mask or background are missing are skipped.  A frame that exists is kept; writes are atomic
(temporary file + rename).  Score the frames with evaluation/score_frames.py and evaluation/region_ssim.py.
usage: python -m lightharmony3d.insertion.frames --variant calibrated [--comp C1m] [--render render] [--scenes ..] [--points ..]"""
import argparse, os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np
from PIL import Image
from lightharmony3d import paths
from lightharmony3d.insertion import compose as CM


def q8(x): return np.round(np.clip(x, 0, 1) * 255.0).astype(np.uint8)


def save(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = os.path.join(os.path.dirname(path), "_tmp_" + os.path.basename(path))
    Image.fromarray(q8(img)).save(tmp); os.replace(tmp, path)


def run_lb(a):
    from lightharmony3d.common import SCENES, read_exr, read_png, testpoints
    n = 0
    for scene in (a.scenes or SCENES):
        for Pt in testpoints(scene)["points"]:
            if a.points and Pt["name"] not in a.points: continue
            for c in (Pt.get("cameras") or [Pt["camera"]]):
                vk = c["img_name"].split("_")[-1]; pd = f"{paths.render_root(scene, a.render)}/{a.variant}/{Pt['name']}/{vk}"
                bgp = f"{paths.background_dir(scene)}/{Pt['name']}_{vk}.png"; mp = f"{paths.render_root(scene, a.render)}/_mask/{Pt['name']}/{vk}/M_alpha.png"
                if not all(os.path.exists(x) for x in (bgp, mp, f"{pd}/R1.exr")): continue
                outs = {cn: f"{paths.frames_dir(scene, a.variant, cn, a.render)}/{Pt['name']}_{vk}.png" for cn in a.comp}
                if all(os.path.exists(f) for f in outs.values()): n += 1; continue
                bg = read_png(bgp)[..., :3]; M = read_png(mp)
                R0, R1, O = read_exr(f"{pd}/R0.exr"), read_exr(f"{pd}/R1.exr"), read_exr(f"{pd}/O.exr")
                for cn, f in outs.items(): save(CM.compose_srgb(R0, R1, O, M, bg, CM.get(cn)), f)
                n += 1
        print(scene, "done", flush=True)
    print(f"FRAMES_DONE lb {a.variant}: {n} views x {len(a.comp)} comps")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True, help="environment-map variant whose passes are composited")
    ap.add_argument("--render", default="render", help="render folder of the passes: paths.render_root(scene, RENDER)")
    ap.add_argument("--comp", nargs="*", default=["C1m"], help="compositing keys of compose.py (one frame folder per key)")
    ap.add_argument("--scenes", nargs="*", default=None); ap.add_argument("--points", nargs="*", default=None)
    a = ap.parse_args()
    run_lb(a)
