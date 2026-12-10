#!/usr/bin/env bash
# Light calibration of the generated environment maps with the settings of the released method
# (python -m lightharmony3d.calibration.calibrate; any further option is passed through).
#
# The interpreter is $PY (default: python).
#
# Usage: bash scripts/calibrate.sh --set lb_all|syncom --manifest <items.json> [--scenes ...] [--ids ...] --variant <V> --tag <T>
#
# Flags, by group:
#   --radius-mode adaptive --cap-mode hit --rounds 1
#       Photo-pixel radius per insertion point: the 90th percentile of the distance at which the geometry within 1 m of the probe casts its
#       shadows under the dominant light; capped at (the light's mesh distance) x tan 45 deg whenever the probe's ray towards the light hits
#       the mesh; never below 1 m; computed once (one fit round).
#   --gate holdout --min-val-gain 0.10 --scan-near
#       The photo scan for a missing light runs only when the log-HDR map has no light above 10 x display white; a light found this way
#       is kept only if the loss on the ~30 % held-out views drops by at least 10 %.  Scan candidates are tried as near and as far lights.
#   --reloc-completed
#       Log-HDR lights whose above-white energy lies mostly in the completed (unobserved) part of the panorama: the photographs re-pick
#       their direction among the clipped / unobserved directions; the fit runs from the original and from the re-picked light and the
#       lower data loss wins.
#   --transport near_far --radius 1.0 --max-px 20000 --res 128 --thr 10 --min-elev -5 --kmax 2 --min-share 0.02 --min-size 1.0
#       Transport through the scene mesh (each light near or far), minimum photo radius (m), photo-pixel budget, visibility grid rows,
#       light-cluster threshold (x display white), minimum light elevation (deg), at most two lights, minimum share of the above-white
#       energy per light, smallest lobe size (deg).
#   --iters 300 --lr 0.05 --lr-dir 0.01 --dir-offsets -14 -7 0 7 14 --w-prior 0.005 --sigma-dir 15 --sigma-e 2.302585 --sigma-b 1.386294
#       Adam steps, learning rates (energy / size / gain, direction), start offsets in azimuth and elevation (deg), prior weight and widths
#       (direction in deg; energy and residual gain in log units: ln 10, ln 4).  Colour is not fitted (no --opt-color).
#   --apply --skip-done
#       Write the calibrated maps (items without a usable fit keep the generated map); skip items whose output exists.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
exec "${PY:-python}" -m lightharmony3d.calibration.calibrate --radius-mode adaptive --cap-mode hit --gate holdout --min-val-gain 0.10 --rounds 1 \
  --reloc-completed --scan-near \
  --transport near_far --radius 1.0 --max-px 20000 --res 128 --thr 10 --min-elev -5 --kmax 2 --min-share 0.02 --min-size 1.0 \
  --iters 300 --lr 0.05 --lr-dir 0.01 --dir-offsets -14 -7 0 7 14 --w-prior 0.005 --sigma-dir 15 --sigma-e 2.302585 --sigma-b 1.386294 \
  --apply --skip-done "$@"
