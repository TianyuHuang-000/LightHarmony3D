# LightBench

LightBench is a synthetic benchmark for inserting objects and light sources into reconstructed scenes.
It has six scenes, three indoor and three outdoor, built in Blender and rendered with Cycles.
Every test case comes with a path-traced ground truth of the same scene with the object really in it.

| Scene | Kind | Main lighting | Photographs | Test points |
|---|---|---|---|---|
| `s1_bedroom` | indoor | overcast daylight through a window | 794 | 9 |
| `s2_billiards` | indoor | pendant lamp at night, no window | 620 | 10 |
| `s3_livingroom` | indoor | ceiling spotlight | 610 | 8 |
| `s4_courtyard` | outdoor | direct sun | 697 | 10 |
| `s5_park` | outdoor | streetlamp at night | 772 | 10 |
| `s6_street` | outdoor | overcast sky, no light source in the scene | 724 | 10 |

In total there are 57 object test points with three test views each (171 views), and 18 emitter test points with three views each. Two emitter views have a background render that does not match their camera (`s2_billiards/l01/v2` and `s3_livingroom/l01/v0`); we leave them out when scoring, which leaves 52 emitter views.
The photographs imitate a hand-held capture and include upward-looking views of the ceiling or sky.
Scene surfaces are matte and textured; the inserted objects keep their own materials, including metal.

## Download

The data are on Hugging Face: [huangtianyu0815/LightBench](https://huggingface.co/datasets/huangtianyu0815/LightBench). The script `benchmark/download.sh` of the
[code repository](https://github.com/TianyuHuang-000/LightHarmony3D) fetches the archives from there, checks each against `CHECKSUMS.sha256`, extracts it and deletes the `.tar` (re-running it resumes an interrupted
download and skips what is already extracted):

```bash
bash benchmark/download.sh                         # the six scenes and the assets: 20.8 GB
bash benchmark/download.sh --scene s4_courtyard    # one scene and the assets: 3.9 GB
bash benchmark/download.sh --all                   # also the emitters, the Gaussians and the Blender scene files: 29.3 GB
bash benchmark/download.sh --lora                  # also the LoRA, into checkpoints/
bash benchmark/download.sh --help                  # all options (destination folder, keeping the archives)
```

| Archive | Content | Size |
|---|---|---|
| `LightBench_<scene>.tar` (six files) | everything needed to run and score the method on one scene | 2.8 to 3.9 GB each |
| `LightBench_assets.tar` | the inserted objects and the three emitter spheres | 55 MB |
| `LightBench_emitters.tar` | the emitter test set of all six scenes | 3.0 GB |
| `LightBench_gaussians.tar` | the trained 2D Gaussian splatting model of every scene (optional) | 1.6 GB |
| `LightBench_sources.tar` | the Blender scene file of every scene, textures packed (optional) | 3.8 GB |

To fetch the files by hand, download them from the dataset page (or with
`hf download huangtianyu0815/LightBench --repo-type dataset --local-dir <folder>`), check them with
`sha256sum -c CHECKSUMS.sha256` and extract them into the same folder; they merge into one `LightBench/` tree:

```bash
mkdir -p data && cd data
for f in /path/to/downloads/LightBench_*.tar; do tar -xf "$f"; done
```

The code looks for the data in `data/LightBench` inside the repository, or in the folder named by the environment variable `LH3D_DATA`.

## Layout

```
LightBench/
  assets/
    objects/<name>/                 inserted objects (glTF)
    light_balls/ball_{r,g,b}.glb    emitter spheres
  scenes/<scene>/
    testpoints.json                 the test points: object, pose, probe position, test cameras
    capture/                        the input photographs
      <name>.png                    1920 x 1080, sRGB
      cameras.json                  one entry per photograph
      cameras_calibration.json      the subset without the upward-looking photographs
    test/<point>/                   ground truth of one test point
      envmap.exr                    radiance at the insertion point, scene without the object (equirectangular, 1024 x 512)
      envmap_b1scale.exr            the same map multiplied by 2^EV, so that it matches the photographs' exposure
      envmap.json
      v0/ v1/ v2/                   the three test views
        plain.exr  plain.png        the scene without the object
        obj.exr    obj.png          the scene with the object: the target image
        mask_obj.png                pixels of the object (occlusion aware)
        mask_shadow.png             pixels the object darkens
        mask_effect.png             pixels the object changes either way (shadow and bounce light)
        mask_region.png             object plus effect, dilated by 15 px: the region used for scoring
        gt.json                     render settings and mask statistics
    background/<point>_<view>.png   the reconstructed scene rendered at the test view, without the object
    probes/<point>/                 what the method starts from at one test point
      panorama.png                  the reconstruction rendered as a panorama at the insertion point (1024 x 512)
      alpha.png                     its coverage: where the reconstruction has content
      probe.json
    recon/mesh/mesh_2dgs.ply        mesh extracted from the 2D Gaussian splatting reconstruction
    recon/point_cloud/...           the Gaussians themselves (from LightBench_gaussians.tar)
    albedo/                         material estimates of a subset of the photographs
      views.json                    which photographs, in the order the calibration uses
      <name>_{albedo,roughness,metallic}.exr
    emitters/                       the emitter test set (from LightBench_emitters.tar), same structure:
      testpoints.json  test/<point>/  background/  probes/<point>/
    source/scene.blend              the Blender scene (from LightBench_sources.tar)
```

## Conventions

- **Units and axes.** Metres, Z up, right-handed (Blender world frame).
- **Cameras.** `cameras.json` follows the format of the 3D Gaussian splatting code: `position` is the camera centre in world coordinates and `rotation` is the camera-to-world rotation with camera axes x right, y down, z forward. `fx`, `fy`, `cx`, `cy` are in pixels.
- **Images.** PNG files are display images: sRGB transfer of radiance multiplied by 2^EV, where EV is `exposure_ev` in `testpoints.json`. EXR files hold linear scene radiance.
- **Environment maps.** Equirectangular, world aligned, linear radiance. The layout is the one Blender's Cycles uses for an environment texture with no rotation.
- **Test points.** Each entry of `points` in `testpoints.json` gives the object (`object`, `asset`), its pose (`spot`, `yaw_rad`, `object_R`), the insertion point where the environment map is taken (`probe`) and the three test cameras (`cameras`).
- **Masks.** `mask_shadow` and `mask_effect` are computed from the difference between `obj` and `plain` after a 2 px Gaussian blur, thresholded above the local render noise, outside the object, keeping connected components of at least 150 px. The exact values are in `gt.json` (`mask_rules`).
- **Scoring region.** PSNR, SSIM and LPIPS on LightBench are computed inside `mask_region`.

## How the precomputed files were made

- `recon/`: 2D Gaussian splatting trained on the photographs (at a width of 1600 px) with the given camera poses and initialised from points on the ground-truth surfaces, so that reconstruction errors do not mix with lighting errors. The mesh comes from TSDF fusion of its depth maps.
- `background/`: that reconstruction rendered at the test cameras.
- `probes/`: that reconstruction rendered as a panorama at the insertion point.
- `albedo/`: MVInverse on a subset of the photographs.

Apart from that initialisation, none of these files uses the ground truth of the test points.

## Scene files

`source/scene.blend` is the Blender file a scene was rendered from (saved with Blender 5.0, Cycles, metres, Z up). Every texture and
the sky are packed inside the file; the image paths stored in it are labels and need no files on disk. The file holds the scene's
geometry, materials and lighting and four reference cameras. The cameras of the photographs and of the test views are not in it:
they are in `capture/cameras.json` and `testpoints.json`. The inserted objects are separate files (`assets/objects`) placed by the
poses in `testpoints.json`. Objects that come from a third-party asset carry its source and licence as custom properties.

## Assets and credits

See [CREDITS.md](CREDITS.md) for the source and licence of every model, texture and sky used in the scenes.
