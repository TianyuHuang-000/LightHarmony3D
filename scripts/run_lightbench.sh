#!/usr/bin/env bash
# Run the method on LightBench test points: generate the environment map at each insertion point, calibrate it against the
# photographs, render the inserted object and score the result against the ground truth.
#
# Usage: bash scripts/run_lightbench.sh <scene> [<point> ...]          (no point = every point of the scene)
#   e.g. bash scripts/run_lightbench.sh s4_courtyard n07
#
# Environment variables:
#   LH3D_DATA, LH3D_WORK, LH3D_CKPT   data, output and checkpoint folders (see lightharmony3d/paths.py)
#   PY        python of the main environment: calibration, rendering, scoring        (default: python)
#   PY_FLUX   python of the environment with diffusers: panorama completion          (default: $PY)
#   PY_AITK   python of the ai-toolkit environment: log-luminance LoRA               (default: $PY)
#   AITK      ai-toolkit checkout                                                    (default: <repo>/ai-toolkit)
#   SEED      seed of the panorama completion                                        (default: 0)
#   STAGES    stages to run, any of: generate calibrate render score                 (default: all four)
#   RUN       name of this run: generation work folder and calibration records       (default: <scene>)
#
# Outputs, all under $LH3D_WORK:
#   <scene>/<point>/envmap/generated/scene.exr      environment map before calibration
#   <scene>/<point>/envmap/calibrated/scene.exr     environment map after calibration
#   <scene>/render/calibrated/<point>/<view>/       render passes
#   <scene>/render/_frames/calibrated__C1m/         composited frames, <point>_<view>.png
#   <scene>/eval/ours_calibrated__C1m/              metrics.csv, summary.json, region_ssim.csv
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export OPENCV_IO_ENABLE_OPENEXR=1 PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

SCENE="${1:?usage: run_lightbench.sh <scene> [<point> ...]}"; shift
POINTS=("$@")
PY="${PY:-python}"; PY_FLUX="${PY_FLUX:-$PY}"; PY_AITK="${PY_AITK:-$PY}"; AITK="${AITK:-$REPO/ai-toolkit}"
SEED="${SEED:-0}"; STAGES="${STAGES:-generate calibrate render score}"; RUN="${RUN:-$SCENE}"
has() { [[ " $STAGES " == *" $1 "* ]]; }
step() { echo "[$(date '+%F %T')] $*"; }

if [ ${#POINTS[@]} -eq 0 ]; then
  mapfile -t POINTS < <("$PY" -c "import json; from lightharmony3d import paths; print('\n'.join(p['name'] for p in json.load(open(paths.testpoints_json('$SCENE')))['points']))")
fi
IDS=(); for p in "${POINTS[@]}"; do IDS+=("${SCENE}__$p"); done
W="$("$PY" -c "from lightharmony3d import paths; print(paths.gen_dir('$RUN'))")"
mkdir -p "$W"
step "scene $SCENE, points ${POINTS[*]}, stages: $STAGES"

if has generate; then
  step "generate: panorama completion (FLUX.2 klein), seed $SEED"
  "$PY" -m lightharmony3d.envmap.manifest --manifest "$W/items.json" --set lb_all --ids "${IDS[@]}"
  "$PY_FLUX" -m lightharmony3d.envmap.complete --manifest "$W/items.json" --work "$W" --mode clean --anchor-ceiling --dark-ceiling --dark-min-elev 0 --seed "$SEED"
  "$PY" -m lightharmony3d.envmap.reexpose --manifest "$W/items.json" --work "$W"
  for kind in indoor outdoor; do
    [ -d "$W/controls_$kind" ] || continue
    step "generate: log-luminance LoRA ($kind)"
    "$PY_AITK" -m lightharmony3d.envmap.loghdr_infer --steps 20 --guidance 1.0 --seed 42 --aitk "$AITK" \
      --controls "$W/controls_$kind" --out-dir "$W/log" --scene "$kind"
  done
  "$PY" -m lightharmony3d.envmap.merge --manifest "$W/items.json" --work "$W"
fi

if has calibrate; then
  step "calibrate"
  [ -f "$W/items.json" ] || "$PY" -m lightharmony3d.envmap.manifest --manifest "$W/items.json" --set lb_all --ids "${IDS[@]}"
  PY="$PY" bash "$REPO/scripts/calibrate.sh" --set lb_all --manifest "$W/items.json" --scenes "$SCENE" --ids "${IDS[@]}" --variant calibrated --tag "$RUN"
fi

if has render; then
  step "render the insertion passes (Cycles)"
  "$PY" -m lightharmony3d.insertion.session --scene "$SCENE" --points "${POINTS[@]}" --views v0 v1 v2 --variants calibrated --samples 64
fi

if has score; then
  step "composite and score"
  "$PY" -m lightharmony3d.insertion.frames --variant calibrated --scenes "$SCENE" --points "${POINTS[@]}"
  "$PY" -m lightharmony3d.evaluation.score_frames --variant calibrated --scenes "$SCENE" --points "${POINTS[@]}"
  "$PY" -m lightharmony3d.evaluation.region_ssim --variant calibrated --scenes "$SCENE" --points "${POINTS[@]}"
fi
step "done"
