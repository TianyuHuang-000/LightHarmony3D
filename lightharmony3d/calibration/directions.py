"""Direction helper used by the lobe fit (optimize.C_rot): rotate a unit direction by an azimuth / elevation offset."""
import numpy as np


def rotate(d, daz, delv):
    az, el = np.arctan2(d[1], d[0]) + np.radians(daz), np.clip(np.arcsin(d[2]) + np.radians(delv), -np.pi / 2, np.pi / 2)
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
