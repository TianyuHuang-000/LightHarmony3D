# LightHarmony3D

**LightHarmony3D: Harmonizing Illumination and Shadows for Physically Based Object Insertion into Gaussian Splatting Scenes**

Tianyu Huang\*, Zhenyang Ren\*, Zhenchen Wan, Jiyang Zheng, Wenjie Wang, Runnan Chen, Mingming Gong, Tongliang Liu
The University of Sydney · The University of Melbourne (\* equal contribution)

[Project page](https://tianyuhuang-000.github.io/LightHarmony3D/) · [Paper (arXiv:2603.29209)](https://arxiv.org/abs/2603.29209)

![Teaser](docs/assets/teaser.jpg)

## What is here

| | |
|---|---|
| `lightharmony3d/` | the method on LightBench: from the panorama at an insertion point to the composited frame and its scores |
| `scripts/run_lightbench.sh` | runs the whole chain for chosen test points |
| `benchmark/` | description of the LightBench data and the sources of its assets |
| LightBench data | [Hugging Face dataset](https://huggingface.co/datasets/huangtianyu0815/LightBench), or `bash benchmark/download.sh` |
| Log-luminance LoRA | [Hugging Face model](https://huggingface.co/huangtianyu0815/LightHarmony3D-LoRA), or `bash benchmark/download.sh --lora-only` |
| Paper results | [Hugging Face dataset](https://huggingface.co/datasets/huangtianyu0815/LightHarmony3D-results): the frames and per-image scores behind Table 1 (object insertion) and Table 4 (inserted light sources, real scenes), and our environment maps |

Still to come: the evaluation scripts of the baselines, the scripts that train the LoRA, the SynCom pipeline, light-source insertion, and the preprocessing that turns a capture into the files the method starts from (reconstruction, panorama rendering, material estimates). For LightBench these files are part of the download.

## How the method runs

| Step | Module | What it does |
|---|---|---|
| 1 | `envmap.complete` | completes the unobserved part of the panorama with FLUX.2 klein, anchored to the observed pixels |
| 2 | `envmap.reexpose`, `envmap.loghdr_infer`, `envmap.merge` | predicts log luminance with the LoRA and merges it into an HDR environment map |
| 3 | `calibration.calibrate` | fits direction, size and energy of the main lights to the input photographs, through the scene mesh |
| 4 | `insertion.session` | renders the object under the map with Cycles: scene mesh, mesh with object, object alone, coverage |
| 5 | `insertion.frames` | composites the passes onto the Gaussian-splatting render of the scene |
| 6 | `evaluation.score_frames`, `evaluation.region_ssim` | PSNR, LPIPS and SSIM against the ground truth |

All file locations are defined in one place, `lightharmony3d/paths.py`.

## Setup

Linux with an NVIDIA GPU. Steps 1 and 2 load FLUX.2 klein 9B and need about 20 GB of GPU memory.

**Environments.** The chain uses three Python 3.11 environments, because Blender (`bpy`), diffusers and ai-toolkit pin different
packages. With conda:

```bash
# main: steps 3 to 6 and the small CPU steps
conda create -n lh3d python=3.11 -y && conda activate lh3d
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements/main.txt
# LPIPS: the lpipsPyTorch module of the 3D Gaussian Splatting code base
git clone --depth 1 https://github.com/graphdeco-inria/gaussian-splatting.git ../gaussian-splatting
ln -s "$(realpath ../gaussian-splatting/lpipsPyTorch)" "$(python -c 'import site; print(site.getsitepackages()[0])')/lpipsPyTorch"

# flux: step 1
conda create -n lh3d-flux python=3.11 -y && conda activate lh3d-flux
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements/flux.txt

# ai-toolkit: step 2 (LoRA inference), at the commit we used
git clone https://github.com/ostris/ai-toolkit.git ../ai-toolkit && git -C ../ai-toolkit checkout f56b5a1
conda create -n lh3d-aitk python=3.11 -y && conda activate lh3d-aitk
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r ../ai-toolkit/requirements.txt
```

**Weights.** FLUX.2 klein base 9B is gated on Hugging Face (non-commercial licence): accept the licence on
[its page](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B), then log in with `hf auth login` (the `hf` command comes with the
flux environment).

```bash
hf download black-forest-labs/FLUX.2-klein-base-9B flux-2-klein-base-9b.safetensors --local-dir checkpoints/flux2_klein_base_9b
hf download ai-toolkit/flux2_vae ae.safetensors --local-dir checkpoints/flux2_klein_base_9b
hf download black-forest-labs/FLUX.2-klein-base-9B --include "vae/*" --include "scheduler/*" --include "transformer/config.json" --include model_index.json
hf download Qwen/Qwen3-8B
bash benchmark/download.sh --lora-only
```

The first two commands put the transformer (18 GB) and the autoencoder into `checkpoints/`; the next two put the configuration of
FLUX.2 klein and the Qwen3-8B text encoder (16 GB) into the Hugging Face cache; the last one fetches our LoRA.

This gives

```
checkpoints/
  flux2_klein_base_9b/flux-2-klein-base-9b.safetensors, ae.safetensors
  klein9b_loghdr_e1b.safetensors
```

(or set `LH3D_CKPT` to another folder). Once everything is downloaded the chain can run offline: `export HF_HUB_OFFLINE=1`.

**Data.** `bash benchmark/download.sh` downloads LightBench into `data/LightBench` (or set `LH3D_DATA`), checks every archive and
extracts it; `--scene s4_courtyard` fetches a single scene (3.9 GB), which is enough to try the method. See
[benchmark/README.md](benchmark/README.md) for the content and the other options.

## Run

```bash
export PY=/path/to/main/bin/python PY_FLUX=/path/to/flux/bin/python PY_AITK=/path/to/aitoolkit/bin/python AITK=/path/to/ai-toolkit
bash scripts/run_lightbench.sh s4_courtyard n07        # one test point
bash scripts/run_lightbench.sh s4_courtyard            # every test point of the scene
```

Results are written under `work/` (or `LH3D_WORK`):

```
work/<scene>/<point>/envmap/generated/scene.exr       environment map before calibration
work/<scene>/<point>/envmap/calibrated/scene.exr      environment map after calibration
work/<scene>/render/_frames/calibrated__C1m/          composited frames
work/<scene>/eval/ours_calibrated__C1m/               metrics.csv, summary.json, region_ssim.csv
```

`STAGES="calibrate render score"` skips the generation, for example to recalibrate an existing map. The frames of any other method can be scored with `python -m lightharmony3d.evaluation.score_frames --lane NAME=TEMPLATE`.

## Citation

```bibtex
@article{huang2026lightharmony3d,
  title   = {LightHarmony3D: Harmonizing Illumination and Shadows for Physically Based Object Insertion into Gaussian Splatting Scenes},
  author  = {Huang, Tianyu and Ren, Zhenyang and Wan, Zhenchen and Zheng, Jiyang and Wang, Wenjie and Chen, Runnan and Gong, Mingming and Liu, Tongliang},
  journal = {arXiv preprint arXiv:2603.29209},
  year    = {2026}
}
```

The project page lives in `docs/` and is served with GitHub Pages (branch `main`, folder `/docs`).
