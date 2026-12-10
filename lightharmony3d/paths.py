"""Where everything lives.  All other modules ask this file for locations; nothing else builds dataset or output paths.

Three roots, set through environment variables:

  LH3D_DATA    the extracted LightBench release (read only)                 default: <repo>/data/LightBench
  LH3D_WORK    everything the method writes                                 default: <repo>/work
  LH3D_CKPT    model weights (FLUX.2 klein base 9B, the log-luminance LoRA) default: <repo>/checkpoints
  LH3D_SYNCOM  SynCom and the files derived from it (optional)              default: <repo>/data/SynCom

LightBench layout under LH3D_DATA:

  assets/objects/<name>/<name>.gltf            the twelve inserted assets
  assets/light_balls/ball_{r,g,b}.glb          emissive spheres of the light-source test
  scenes/<scene>/testpoints.json               insertion points, assets, test cameras
  scenes/<scene>/capture/                      captured photographs <name>.png with cameras.json
  scenes/<scene>/test/<point>/                 ground truth of one insertion point: envmap.exr, envmap_b1scale.exr,
                                               v0|v1|v2/{plain,obj}.{exr,png}, mask_*.png, gt.json
  scenes/<scene>/recon/mesh/mesh_2dgs.ply      scene mesh of the 2DGS reconstruction (occlusion and shadows)
  scenes/<scene>/background/<img_name>.png     Gaussian rendering of the test views (the background of the composite)
  scenes/<scene>/albedo/                       albedo estimates of the captured photographs
  scenes/<scene>/probes/<point>/               panorama.png, alpha.png, probe.json rendered at the insertion point

Outputs under LH3D_WORK:

  <scene>/<point>/envmap/<variant>/scene.exr   environment map of one method variant at one insertion point
  <scene>/<render>/<variant>/<point>/<view>/   insertion passes R0, R1, O (and <render>/_mask/<point>/<view>/M*.png)
  <scene>/eval/<tag>/                          scores
  _gen/<run>/                                  working files of the generation stages (items.json, controls, log panels)
  _calib/<tag>/                                calibration records, one JSON per insertion point
"""
import glob
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA = os.environ.get("LH3D_DATA") or f"{REPO}/data/LightBench"
WORK = os.environ.get("LH3D_WORK") or f"{REPO}/work"
CKPT = os.environ.get("LH3D_CKPT") or f"{REPO}/checkpoints"
SYNCOM = os.environ.get("LH3D_SYNCOM") or f"{REPO}/data/SynCom"

SCENES = ["s1_bedroom", "s2_billiards", "s3_livingroom", "s4_courtyard", "s5_park", "s6_street"]
SCENE_KIND = {"s1_bedroom": "indoor", "s2_billiards": "indoor", "s3_livingroom": "indoor",
              "s4_courtyard": "outdoor", "s5_park": "outdoor", "s6_street": "outdoor"}
SYNCOM_SCENES = ["room", "artwall", "attic", "forest"]
SYNCOM_OBJECTS = ["toy", "horse", "kettle"]


# ----------------------------------------------------------------------------- LightBench inputs (LH3D_DATA)
def scene_dir(scene): return f"{DATA}/scenes/{scene}"
def testpoints_json(scene): return f"{scene_dir(scene)}/testpoints.json"
def capture_dir(scene): return f"{scene_dir(scene)}/capture"
def cameras_json(scene): return f"{capture_dir(scene)}/cameras.json"                    # every captured photograph
def calibration_cameras(scene): return f"{capture_dir(scene)}/cameras_calibration.json"  # the photographs calibration reads (those with an albedo estimate)
def gt_point_dir(scene, point): return f"{scene_dir(scene)}/test/{point}"
def scene_mesh(scene): return f"{scene_dir(scene)}/recon/mesh/mesh_2dgs.ply"
def background_dir(scene): return f"{scene_dir(scene)}/background"
def albedo_dir(scene): return f"{scene_dir(scene)}/albedo"
def probe_dir(scene, point): return f"{scene_dir(scene)}/probes/{point}"
def light_ball(colour): return f"{DATA}/assets/light_balls/ball_{colour}.glb"


def asset(path):
    """testpoints.json stores asset paths relative to LH3D_DATA"""
    return path if os.path.isabs(path) else f"{DATA}/{path}"


# ----------------------------------------------------------------------------- outputs (LH3D_WORK)
def point_dir(scene, point): return f"{WORK}/{scene}/{point}"
def envmap_dir(scene, point, variant): return f"{point_dir(scene, point)}/envmap/{variant}"
def envmap(scene, point, variant): return f"{envmap_dir(scene, point, variant)}/scene.exr"
def render_root(scene, render="render"): return f"{WORK}/{scene}/{render}"
def frames_dir(scene, variant, comp="C1m", render="render"):
    """Composited frames of one env-map variant: <point>_<view>.png."""
    return f"{render_root(scene, render)}/_frames/{variant}__{comp}"


def eval_dir(scene, tag): return f"{WORK}/{scene}/eval/{tag}"
def eval_all_dir(tag): return f"{WORK}/_eval/{tag}"                                    # outputs that span all scenes
def gen_dir(run="run"): return f"{WORK}/_gen/{run}"
def calib_dir(tag): return f"{WORK}/_calib/{tag}"


# ----------------------------------------------------------------------------- weights (LH3D_CKPT)
def klein_base(): return f"{CKPT}/flux2_klein_base_9b"
def qwen3_8b():
    """Qwen3-8B, the text encoder of FLUX.2 klein 9B: LH3D_QWEN, else the newest snapshot in the Hugging Face cache, else <CKPT>/qwen3_8b."""
    if os.environ.get("LH3D_QWEN"):
        return os.environ["LH3D_QWEN"]
    snaps = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*")))
    return snaps[-1] if snaps else f"{CKPT}/qwen3_8b"


def loghdr_lora(): return f"{CKPT}/klein9b_loghdr_e1b.safetensors"


# ----------------------------------------------------------------------------- SynCom (LH3D_SYNCOM, optional)
def syncom_official(): return f"{SYNCOM}/official"
def syncom_train_image(scene, name): return f"{syncom_official()}/scene/{scene}/train/images/{name}.png"
def syncom_cameras(scene): return f"{SYNCOM}/derived/{scene}/cameras_train.json"
def syncom_mesh(scene): return f"{SYNCOM}/derived/{scene}/mesh/mesh_milo_clean.ply"
def syncom_albedo_dir(scene): return f"{SYNCOM}/derived/{scene}/albedo"
def syncom_probe_dir(scene, obj): return f"{SYNCOM}/derived/{scene}/probes/{obj}"
def syncom_tone_lut(): return f"{SYNCOM}/derived/tone_lut.json"
def syncom_envmap_dir(scene, variant): return f"{WORK}/syncom/{scene}/envmap/{variant}"
