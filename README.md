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
| LightBench data | DOWNLOAD_LINK_LIGHTBENCH |
| Log-luminance LoRA | DOWNLOAD_LINK_LORA |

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

**Environments.** The chain uses three Python environments, because Blender, diffusers and ai-toolkit pin different packages.

| Environment | Used by | Install |
|---|---|---|
| main | steps 3 to 6 and the small CPU steps | `pip install -r requirements/main.txt` |
| flux | step 1 | `pip install -r requirements/flux.txt` |
| ai-toolkit | step 2 (LoRA inference) | a checkout of [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) with its own requirements; we used commit `f56b5a1` |

LPIPS uses the `lpipsPyTorch` module that ships with the 3D Gaussian Splatting code base; copy or link that folder into the main environment.

**Weights.** Put them under `checkpoints/` (or set `LH3D_CKPT`):

```
checkpoints/
  flux2_klein_base_9b/flux-2-klein-base-9b.safetensors, ae.safetensors    FLUX.2 klein base 9B (Black Forest Labs, non-commercial licence)
  klein9b_loghdr_e1b.safetensors                                           our log-luminance LoRA
```

Step 1 also loads the configuration of `black-forest-labs/FLUX.2-klein-base-9B` and the Qwen3-8B text encoder from the Hugging Face cache.

**Data.** Download LightBench and extract it to `data/LightBench` (or set `LH3D_DATA`); see [benchmark/README.md](benchmark/README.md). One scene archive plus the assets archive is enough to try the method.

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

The steps need a GPU. Steps 1 and 2 load FLUX.2 klein 9B and need about 20 GB of GPU memory.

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
