"""Light calibration: the generated environment map's lights (direction, size, energy) are fitted to the shading in the captured
photographs.  Entry point: python -m lightharmony3d.calibration.calibrate (settings of the released method: scripts/calibrate.sh).

  core.py        scene data (photographs, cameras, mesh, albedo estimates, probes), photograph sampling, visibility and transport
                 through the scene mesh, and the scale-only calibration (sub-commands views / solve / pass2 / apply / report)
  optimize.py    fit of light direction, size and energy (spherical Gaussian lobes on the env map)
  calibrate.py   adaptive photo radius, held-out gate for photo-scanned lights, relocation of lights in the completed region
  directions.py  azimuth / elevation rotation of a direction (start offsets of the fit)
"""
