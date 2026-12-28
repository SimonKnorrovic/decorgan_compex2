#!/usr/bin/env python3
"""
Generate a minimal abstract 3D voxel dataset in DECOR-GAN's native format:
  data/abstract/<shape>/model_depth_fusion.binvox  (512^3, binvox v1, xzy RLE)
  splits/content_abstract_train.txt
  splits/content_abstract_test.txt
  splits/content_abstract_ui.txt
  splits/style_abstract.txt

Shapes are defined on a 128^3 grid (y-axis up, padded away from index 0)
so that:
  - 1 voxel here  = 1 fine output voxel (--output_size 128)
  - 4 voxels here = 1 coarse input cell (--input_size 32)
Each shape is then upsampled 4x to 512^3 to match DECOR-GAN's loader.

Usage:
  .venv/bin/python make_abstract.py                    # vanilla 1-coarse-cell mask
  .venv/bin/python make_abstract.py --with-edit-region # expanded edit_region.binvox
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np

GRID = 128
OUT_DIM = 512


def _coords() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X, Y, Z) coordinate grids at GRID^3 resolution (Y is up)."""
    idx = np.arange(GRID, dtype=np.int16)
    return np.meshgrid(idx, idx, idx, indexing="ij")


def _box(x0: int, x1: int, y0: int, y1: int, z0: int, z1: int) -> np.ndarray:
    vol = np.zeros((GRID, GRID, GRID), dtype=bool)
    vol[x0:x1, y0:y1, z0:z1] = True
    return vol


# ---------------------------------------------------------------------------
# Content shapes (plain masses, centered around (64, 64, 64), padded >= 32 px)
# ---------------------------------------------------------------------------

def make_content_shapes() -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    X, Y, Z = _coords()

    train = {
        "box_cube": _box(44, 84, 44, 84, 44, 84),          # 40 x 40 x 40
        "box_tall": _box(48, 80, 32, 96, 52, 76),          # 32 x 64 x 24
        "box_wide": _box(32, 96, 48, 80, 48, 80),          # 64 x 32 x 32
        "box_slab": _box(36, 92, 38, 90, 54, 74),          # 56 x 52 x 20
        "l_block": _box(36, 92, 40, 64, 46, 82)
        | _box(36, 60, 40, 96, 46, 82),                    # asymmetric L-mass
        "cylinder": ((X - 64) ** 2 + (Z - 64) ** 2 <= 22 ** 2)
        & (Y >= 36)
        & (Y < 92),                                        # curved vertical mass
    }

    # Held-out shapes (3 test + 6 train = 9 total, satisfying --ui's >8 minimum)
    test = {
        "stepped_tower": _box(36, 92, 36, 64, 36, 92)
        | _box(48, 80, 64, 92, 48, 80),                    # two-tier ziggurat
        "cross_prism": _box(36, 92, 36, 92, 54, 74)
        | _box(54, 74, 36, 92, 36, 92),                    # plus-shaped prism
        "arch_block": _box(34, 94, 38, 90, 48, 80)
        & ~_box(52, 76, 38, 68, 48, 80),                   # block with tunnel
    }
    return train, test


# ---------------------------------------------------------------------------
# Style shapes (distinct local geometry on a 40 x 48 x 40 core block)
# ---------------------------------------------------------------------------

def make_style_shapes() -> Dict[str, np.ndarray]:
    X, Y, Z = _coords()
    core = _box(44, 84, 40, 88, 44, 84)  # x:44..84, y:40..88, z:44..84

    # 1. Horizontal ribs: protrude 3 voxels (fits inside vanilla 4-voxel dilation)
    h_ribs = core.copy()
    for y0 in (42, 50, 58, 66, 74, 82):
        h_ribs[41:87, y0 : y0 + 3, 41:87] = True

    # 2. Shallow vertical fins: protrude 4 voxels (right at 1-coarse-cell limit)
    v_fins = core.copy()
    for p in (44, 53, 62, 71, 80):
        v_fins[p : p + 4, 40:88, 40:88] = True
        v_fins[40:88, 40:88, p : p + 4] = True

    # 3. Deep vertical fins: protrude 8 voxels (2 coarse cells -> exceeds vanilla mask!)
    deep_fins = core.copy()
    for p in (44, 53, 62, 71, 80):
        deep_fins[p : p + 4, 40:88, 36:92] = True
        deep_fins[36:92, 40:88, p : p + 4] = True

    # 4. Coffered grid: recessed 4 voxels inward (pure subtractive carving)
    coffered = core.copy()
    for y0 in (44, 59, 74):
        for u0 in (48, 60, 72):
            coffered[u0 : u0 + 8, y0 : y0 + 10, 44:48] = False
            coffered[u0 : u0 + 8, y0 : y0 + 10, 80:84] = False
            coffered[44:48, y0 : y0 + 10, u0 : u0 + 8] = False
            coffered[80:84, y0 : y0 + 10, u0 : u0 + 8] = False

    # 5. Diagonal grooves: 3-voxel deep continuous wrap-around bands
    inner = _box(47, 81, 40, 88, 47, 81)
    shell = core & ~inner & (Y >= 43) & (Y < 85)
    diag_grooves = core & ~(shell & (((X + Y + Z) % 12) < 4))

    # 6. Cube studs: 4x4x4 bumps protruding 4 voxels on all vertical faces
    studs = core.copy()
    for y0 in (44, 56, 68, 80):
        for u0 in (47, 57, 67, 77):
            studs[u0 : u0 + 4, y0 : y0 + 4, 40:44] = True
            studs[u0 : u0 + 4, y0 : y0 + 4, 84:88] = True
            studs[40:44, y0 : y0 + 4, u0 : u0 + 4] = True
            studs[84:88, y0 : y0 + 4, u0 : u0 + 4] = True

    return {
        "style_h_ribs": h_ribs,
        "style_v_fins": v_fins,
        "style_deep_fins": deep_fins,
        "style_coffered": coffered,
        "style_diag_grooves": diag_grooves,
        "style_studs": studs,
    }


def make_edit_region(vol_128: np.ndarray, pad: int = 10, margin: int = 8) -> np.ndarray:
    """Padded solid bounding box around vol_128, kept away from grid edges."""
    xs, ys, zs = np.nonzero(vol_128)
    lo = np.maximum([xs.min(), ys.min(), zs.min()], pad + margin) - pad
    hi = np.minimum([xs.max() + 1, ys.max() + 1, zs.max() + 1], GRID - pad - margin) + pad
    return _box(int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2]))


# ---------------------------------------------------------------------------
# Fast binvox v1 writer (xyz -> xzy transpose + vectorized RLE)
# ---------------------------------------------------------------------------

def write_binvox(path: Path, vol_xyz_128: np.ndarray, out_dim: int = OUT_DIM) -> int:
    """Upsample a 128^3 bool array to out_dim^3 and write as binvox v1."""
    if vol_xyz_128.shape != (GRID, GRID, GRID):
        raise ValueError(f"Expected {(GRID, GRID, GRID)}, got {vol_xyz_128.shape}")
    if out_dim % GRID != 0:
        raise ValueError(f"out_dim ({out_dim}) must be a multiple of {GRID}")

    scale = out_dim // GRID
    # binvox stores axes in xzy order: index = x * d*d + z * d + y
    vol_xzy = np.transpose((vol_xyz_128 > 0).astype(np.uint8), (0, 2, 1))
    if scale > 1:
        vol_xzy = np.repeat(vol_xzy, scale, axis=0)
        vol_xzy = np.repeat(vol_xzy, scale, axis=1)
        vol_xzy = np.repeat(vol_xzy, scale, axis=2)

    flat = np.ascontiguousarray(vol_xzy).ravel()
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [flat.size]))
    vals = flat[starts]
    lengths = ends - starts

    # Split runs longer than 255 into (value, 255) chunks
    n_chunks = (lengths + 254) // 255
    total_chunks = int(n_chunks.sum())
    out_vals = np.repeat(vals, n_chunks).astype(np.uint8)
    out_lens = np.full(total_chunks, 255, dtype=np.uint8)
    chunk_ends = np.cumsum(n_chunks) - 1
    rem = lengths % 255
    out_lens[chunk_ends] = np.where(rem == 0, 255, rem).astype(np.uint8)

    encoded = np.empty((total_chunks, 2), dtype=np.uint8)
    encoded[:, 0] = out_vals
    encoded[:, 1] = out_lens

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"#binvox 1\n")
        f.write(f"dim {out_dim} {out_dim} {out_dim}\n".encode("ascii"))
        f.write(b"translate -0.5 -0.5 -0.5\n")
        f.write(b"scale 1\n")
        f.write(b"data\n")
        f.write(encoded.tobytes())

    return path.stat().st_size


def verify_roundtrip(sample_path: Path, expected_128: np.ndarray) -> None:
    """Confirm the repo's binvox_rw.py reads our file back bit-for-bit."""
    try:
        import binvox_rw
    except Exception as exc:
        print(f"Skipping binvox_rw verification ({exc})")
        return

    with open(sample_path, "rb") as f:
        loaded = binvox_rw.read_as_3d_array(f, fix_coords=True)

    scale = OUT_DIM // GRID
    expected_512 = np.repeat(
        np.repeat(np.repeat(expected_128, scale, axis=0), scale, axis=1),
        scale,
        axis=2,
    )
    if loaded.data.shape != expected_512.shape or not np.array_equal(loaded.data, expected_512):
        raise RuntimeError(f"Round-trip mismatch on {sample_path}!")
    print(f"Verified round-trip with binvox_rw.py: {sample_path.name} matches exactly.")


def write_split(path: Path, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(names) + "\n", encoding="utf-8")


def bbox_str(vol: np.ndarray) -> str:
    xs, ys, zs = np.nonzero(vol)
    return f"x:{xs.min()}-{xs.max()} y:{ys.min()}-{ys.max()} z:{zs.min()}-{zs.max()}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Create abstract 3D dataset for DECOR-GAN.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/abstract"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument(
        "--with-edit-region",
        action="store_true",
        help="Write edit_region.binvox around content shapes (allows >1 coarse-cell growth).",
    )
    parser.add_argument(
        "--edit-pad",
        type=int,
        default=10,
        help="Padding in 128-grid voxels around each content shape when --with-edit-region is set.",
    )
    args = parser.parse_args()

    train_contents, test_contents = make_content_shapes()
    styles = make_style_shapes()

    print(f"Writing abstract shapes to {args.data_dir}/ (512^3 binvox v1)")
    print(f"{'Name':<20} {'Role':<14} {'128^3 vox':>10} {'Size KB':>8}  {'128^3 bbox'}")
    print("-" * 82)

    all_contents = list(train_contents.items()) + list(test_contents.items())
    train_names = list(train_contents.keys())
    test_names = list(test_contents.keys())

    for name, vol in all_contents:
        role = "content_train" if name in train_contents else "content_test"
        folder = args.data_dir / name
        nbytes = write_binvox(folder / "model_depth_fusion.binvox", vol)

        region_path = folder / "edit_region.binvox"
        if args.with_edit_region:
            region = make_edit_region(vol, pad=args.edit_pad)
            write_binvox(region_path, region)
            role += "+mask"
        elif region_path.exists():
            region_path.unlink()  # remove stale mask when switching back to vanilla

        print(f"{name:<20} {role:<14} {int(vol.sum()):>10} {nbytes/1024:>8.1f}  {bbox_str(vol)}")

    for name, vol in styles.items():
        folder = args.data_dir / name
        nbytes = write_binvox(folder / "model_depth_fusion.binvox", vol)
        print(f"{name:<20} {'style':<14} {int(vol.sum()):>10} {nbytes/1024:>8.1f}  {bbox_str(vol)}")

    # Split lists
    write_split(args.splits_dir / "content_abstract_train.txt", train_names)
    write_split(args.splits_dir / "content_abstract_test.txt", test_names)
    write_split(args.splits_dir / "content_abstract_ui.txt", test_names + train_names)
    write_split(args.splits_dir / "style_abstract.txt", list(styles.keys()))

    print("\nWrote split files:")
    print(f"  {args.splits_dir / 'content_abstract_train.txt'} ({len(train_names)} shapes)")
    print(f"  {args.splits_dir / 'content_abstract_test.txt'} ({len(test_names)} shapes)")
    print(f"  {args.splits_dir / 'content_abstract_ui.txt'} ({len(train_names) + len(test_names)} shapes)")
    print(f"  {args.splits_dir / 'style_abstract.txt'} ({len(styles)} shapes)")

    verify_roundtrip(
        args.data_dir / "box_cube" / "model_depth_fusion.binvox",
        train_contents["box_cube"],
    )


if __name__ == "__main__":
    main()