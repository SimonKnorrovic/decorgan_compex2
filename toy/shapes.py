"""Abstract shapes for the learning study.

A shape is a box on the model's 128 grid (y is up). The style feature is a set of horizontal grooves around the
four sides. Grooves are offset by half a coarse cell (4 voxels), so every coarse cell keeps some solid and the
coarse input of a grooved box equals that of a plain box: the groove is pure detail.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "facade", "toolkit"))
import binvox_np as B  # noqa: E402

GROOVE = dict(width=4, depth=3, period=8, offset=2)


def plain(size):
    return np.ones(size, np.uint8)


def groove_mask(size, width, depth, period, offset):
    """Voxels of the box that the grooves remove."""
    x, y, z = np.indices(size)
    edge = np.minimum.reduce([x, size[0] - 1 - x, z, size[2] - 1 - z])
    return ((y - offset) % period < width) & (edge < depth)


def shell_mask(size, depth):
    x, _, z = np.indices(size)
    return np.minimum.reduce([x, size[0] - 1 - x, z, size[2] - 1 - z]) < depth


def grooved(size, **g):
    v = plain(size)
    v[groove_mask(size, **g)] = 0
    return v


def write(data_dir, name, v):
    """Centre v in the 128 grid (on the coarse grid) and write it at 512^3, as the original loader expects."""
    full = np.zeros((128,) * 3, np.uint8)
    lo = [(128 - s) // 8 * 4 for s in v.shape]
    full[tuple(slice(a, a + s) for a, s in zip(lo, v.shape))] = v
    os.makedirs(os.path.join(data_dir, name), exist_ok=True)
    B.write_fixed(os.path.join(data_dir, name, "model_depth_fusion.binvox"), B.upsample(full, 4))
    return full
