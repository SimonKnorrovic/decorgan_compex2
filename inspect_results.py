#!/usr/bin/env python3
"""
Inspect DECOR-GAN .binvox inputs (data/abstract/) and outputs (output_for_eval/):
  - Exports Front / Side / Top depth-shaded PNG contact sheets
  - Exports .obj meshes via PyMCubes (raw voxels by default, or --smooth)
  - Prints voxel counts, dimensions, and content/style index mappings
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import mcubes
import numpy as np

import binvox_rw


def load_split(path: Path) -> List[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_binvox(path: Path, max_dim: int = 128) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """Read binvox as (X, Y, Z) bool array (Y up) and downsample if larger than max_dim."""
    with open(path, "rb") as f:
        vox = binvox_rw.read_as_3d_array(f, fix_coords=True).data
    orig_shape = tuple(int(s) for s in vox.shape)
    largest = max(orig_shape)
    if largest > max_dim:
        step = int(np.ceil(largest / max_dim))
        vox = vox[::step, ::step, ::step]
    return vox.astype(bool), orig_shape


def tight_crop(vol: np.ndarray, pad: int = 2) -> np.ndarray:
    if not vol.any():
        return vol
    xs, ys, zs = np.nonzero(vol)
    x0, x1 = max(0, int(xs.min()) - pad), min(vol.shape[0], int(xs.max()) + 1 + pad)
    y0, y1 = max(0, int(ys.min()) - pad), min(vol.shape[1], int(ys.max()) + 1 + pad)
    z0, z1 = max(0, int(zs.min()) - pad), min(vol.shape[2], int(zs.max()) + 1 + pad)
    return vol[x0:x1, y0:y1, z0:z1]


def shade_projection(vol_proj: np.ndarray, tile: int = 180, view_tag: str = "") -> np.ndarray:
    """Orthographic depth + diffuse shading. vol_proj shape: (H, W, D), front at d=0."""
    canvas = np.full((tile, tile, 3), 24, dtype=np.uint8)
    if not vol_proj.any():
        cv2.putText(canvas, "EMPTY", (tile // 4, tile // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 240), 2)
        return canvas

    mask = vol_proj.any(axis=2)
    d_dim = vol_proj.shape[2]
    first = np.argmax(vol_proj, axis=2).astype(np.float32)

    z_pad = np.pad(first, 1, mode="edge")
    m_pad = np.pad(mask, 1, mode="constant", constant_values=False)
    dz_dx = np.where(m_pad[1:-1, 2:] & m_pad[1:-1, :-2], (z_pad[1:-1, 2:] - z_pad[1:-1, :-2]) * 0.5, 0.0)
    dz_dy = np.where(m_pad[2:, 1:-1] & m_pad[:-2, 1:-1], (z_pad[2:, 1:-1] - z_pad[:-2, 1:-1]) * 0.5, 0.0)

    nx, ny, nz = dz_dx, dz_dy, np.ones_like(dz_dx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    dot = np.clip((nx * -0.4 + ny * -0.5 + nz * 0.76) / norm, 0.15, 1.0)
    depth_fade = 1.0 - 0.35 * (first / max(d_dim - 1, 1))
    shade = np.clip(dot * depth_fade * 255.0, 0, 255).astype(np.uint8)

    img = np.full((vol_proj.shape[0], vol_proj.shape[1], 3), 24, dtype=np.uint8)
    img[mask, 0] = np.clip(shade[mask] * 1.05, 0, 255).astype(np.uint8)  # B
    img[mask, 1] = np.clip(shade[mask] * 0.98, 0, 255).astype(np.uint8)  # G
    img[mask, 2] = np.clip(shade[mask] * 0.88, 0, 255).astype(np.uint8)  # R

    h, w = img.shape[:2]
    scale = min((tile - 16) / max(h, 1), (tile - 16) / max(w, 1))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_NEAREST)

    y0 = (tile - nh) // 2
    x0 = (tile - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized

    if view_tag:
        cv2.putText(canvas, view_tag, (6, tile - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)
    return canvas


def make_row(vol: np.ndarray, label: str, sublabel: str, tile: int = 180) -> np.ndarray:
    cropped = tight_crop(vol, pad=2)
    if cropped.any():
        # Flip Y so up is toward the top of the image
        v = cropped[:, ::-1, :]
        front = shade_projection(np.transpose(v, (1, 0, 2)), tile, "Front")
        side = shade_projection(np.transpose(v, (1, 2, 0)), tile, "Side")
        top = shade_projection(np.transpose(v, (2, 0, 1)), tile, "Top")
    else:
        front = side = top = shade_projection(cropped, tile, "")

    row = np.concatenate([front, side, top], axis=1)
    header = np.full((34, row.shape[1], 3), 38, dtype=np.uint8)
    cv2.putText(header, label[:44], (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1)
    cv2.putText(header, sublabel[:68], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (175, 195, 215), 1)
    return np.concatenate([header, row], axis=0)


def export_obj(vol: np.ndarray, out_path: Path, smooth: bool = False) -> bool:
    if not vol.any():
        return False
    padded = np.pad(vol.astype(np.float32), 1, mode="constant", constant_values=0.0)
    if smooth:
        field = mcubes.smooth(padded)
        verts, tris = mcubes.marching_cubes(field, 0.0)
    else:
        verts, tris = mcubes.marching_cubes(padded, 0.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mcubes.export_obj(verts, tris, str(out_path))
    return True


def build_label(path: Path, base_name: str, test_names: List[str], style_names: List[str]) -> Tuple[str, str]:
    m = re.search(r"content_(\d+)_style_(\d+)", base_name)
    if not m:
        return base_name, path.name
    ci, si = int(m.group(1)), int(m.group(2))
    cname = test_names[ci] if ci < len(test_names) else f"content_{ci}"
    sname = style_names[si] if si < len(style_names) else f"style_{si}"
    return f"{cname}  +  {sname}", base_name


def process_group(
    title: str,
    entries: List[Tuple[str, Path]],
    out_png: Path,
    obj_dir: Path,
    test_names: List[str],
    style_names: List[str],
    smooth: bool,
    no_obj: bool,
) -> None:
    if not entries:
        return

    print(f"\n=== {title} ({len(entries)} files) ===")
    print(f"{'Name':<32} {'Orig Grid':<15} {'Voxels':>9}  {'OBJ'}")
    print("-" * 74)

    rows: List[np.ndarray] = []
    for key, path in entries:
        vol, orig_shape = read_binvox(path, max_dim=128)
        nvox = int(vol.sum())
        label, sublabel = build_label(path, key, test_names, style_names)
        obj_status = "skipped"
        if not no_obj:
            ok = export_obj(vol, obj_dir / f"{key}.obj", smooth=smooth)
            obj_status = f"{key}.obj" if ok else "EMPTY (skipped)"
        print(f"{key:<32} {str(orig_shape):<15} {nvox:>9}  {obj_status}")
        rows.append(make_row(vol, label, f"{sublabel}  |  orig={orig_shape}  vox={nvox}"))

    # Arrange rows in 2 columns if there are more than 6 entries
    if len(rows) > 6:
        if len(rows) % 2 == 1:
            rows.append(np.full_like(rows[0], 24))
        half = len(rows) // 2
        sep = np.full((rows[0].shape[0], 8, 3), 60, dtype=np.uint8)
        sheet = np.concatenate(
            [np.concatenate([rows[i], sep, rows[i + half]], axis=1) for i in range(half)],
            axis=0,
        )
    else:
        sheet = np.concatenate(rows, axis=0)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)
    print(f"Saved preview image -> {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render PNG contact sheets and OBJ meshes from .binvox files.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/abstract"))
    parser.add_argument("--eval-dir", type=Path, default=Path("output_for_eval"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--out-dir", type=Path, default=Path("exports"))
    parser.add_argument("--source", choices=("both", "data", "eval"), default="both")
    parser.add_argument("--smooth", action="store_true", help="Apply mcubes.smooth before exporting OBJs.")
    parser.add_argument("--no-obj", action="store_true", help="Only generate PNG preview sheets.")
    args = parser.parse_args()

    test_names = load_split(args.splits_dir / "content_abstract_test.txt")
    style_names = load_split(args.splits_dir / "style_abstract.txt")

    if args.source in ("both", "data") and args.data_dir.exists():
        data_entries = [
            (p.parent.name, p)
            for p in sorted(args.data_dir.glob("*/model_depth_fusion.binvox"))
        ]
        process_group(
            "Input Shapes (data/abstract)",
            data_entries,
            args.out_dir / "preview_data.png",
            args.out_dir / "obj" / "data",
            test_names,
            style_names,
            args.smooth,
            args.no_obj,
        )

    if args.source in ("both", "eval") and args.eval_dir.exists():
        eval_entries = [(p.stem, p) for p in sorted(args.eval_dir.glob("*.binvox"))]
        process_group(
            "Generated Outputs (output_for_eval)",
            eval_entries,
            args.out_dir / "preview_eval.png",
            args.out_dir / "obj" / "eval",
            test_names,
            style_names,
            args.smooth,
            args.no_obj,
        )


if __name__ == "__main__":
    main()