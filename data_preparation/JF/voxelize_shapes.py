r"""
Batch OBJ -> DECOR-GAN BINVOX converter for closed, triangulated GH solids.

Run in VS Code:
    python -m pip install numpy pillow
    python voxelize_shapes_v2.py

Edit INPUT_FOLDER below, or use:
    python voxelize_shapes_v2.py --input "C:\path\to\Shapes" --limit 3
    python voxelize_shapes_v2.py --self-test

Each source OBJ is preserved. Output: <output>/<sample_id>/model_depth_fusion.binvox.
The grid has a shared world-space scale for the entire input folder.
No Rhino, GPU or external mesh voxelizer needed.
If a local DECOR-GAN repository is found, the first valid voxel export is also
checked through its original reader and downsampling functions.
Optional: --native-check-count 3, --decor-gan-root "C:\path\to\DECOR-GAN",
          --skip-native-check, --mesh-preview (requires scikit-image).

"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import sys
from pathlib import Path
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw

# ----------------------- EDIT THESE SETTINGS -----------------------

INPUT_FOLDER = Path(
    r"C:\Users\User\Desktop\All\ITECH\2A\CompEx 2\decorgan_compex2\data\Shapes"
)
# None creates a sibling folder named Shapes_voxelized.
OUTPUT_FOLDER = r"C:\Users\User\Desktop\All\ITECH\2A\CompEx 2\decorgan_compex2\data\Shapes\Shapes Voxelized"

# Original unmodified DECOR-GAN loader requires a 512^3 stored grid.
RESOLUTION = 512
# Empty margin on EACH side of the largest shape (5% of the full grid).
PADDING_FRACTION = 0.05

# Convert Grasshopper Z-up to Y-up, as used for our DECOR-GAN experiment.
# Right-handed rotation: (x, y, z) -> (x, z, -y).
# This makes the model's default Z reflection plane a vertical plane.
ROTATE_Z_UP_TO_Y_UP = True

# Diagnostic thresholds; warnings do not remove or modify any geometry.
SYMMETRY_IOU_THRESHOLD = 0.99
NEAR_DUPLICATE_IOU_THRESHOLD = 0.95
# Actual native reader test is CPU-only, but loads the training dependencies.
# One successful sample is a format smoke test; increase with the CLI option.
NATIVE_CHECK_COUNT = 1
# None auto-detects the repository from the script and input folder ancestors.
DECOR_GAN_ROOT = None

# -------------------------------------------------------------------


def read_obj(path: Path):
    """Read the plain triangular OBJ format produced by the GH exporter."""
    vertices, faces = [], []
    with path.open("r", encoding="utf-8-sig", errors="strict") as stream:
        for lineno, line in enumerate(stream, 1):
            parts = line.split("#", 1)[0].split()
            if not parts:
                continue
            if parts[0] == "v":
                if len(parts) < 4:
                    raise ValueError(f"Malformed vertex on line {lineno}")
                vertices.append([float(p) for p in parts[1:4]])
            elif parts[0] == "f":
                if len(parts) != 4:
                    raise ValueError(
                        f"Non-triangular face on line {lineno}; "
                        "triangulate the OBJ in Grasshopper first."
                    )
                ids = []
                for item in parts[1:]:
                    idx = int(item.split("/")[0])
                    ids.append(idx - 1 if idx > 0 else len(vertices) + idx)
                    if idx == 0:
                        raise ValueError(f"Invalid OBJ index on line {lineno}")
                faces.append(ids)

    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 4:
        raise ValueError("Not enough vertices for a solid mesh.")
    if f.ndim != 2 or f.shape[1] != 3 or len(f) < 4:
        raise ValueError("Not enough triangular faces for a solid mesh.")
    if not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
        raise ValueError("Invalid vertex coordinates or face indices.")

    # Merge exactly coincident vertices so separately meshed faces can share edges.
    v, inverse = np.unique(v, axis=0, return_inverse=True)
    f = inverse[f]

    if np.any((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])):
        raise ValueError("Mesh contains a degenerate triangle.")

    # Each edge must have two incident faces, with opposite winding.
    directed = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    undirected = np.sort(directed, axis=1)
    _, edge_ids, counts = np.unique(
        undirected, axis=0, return_inverse=True, return_counts=True
    )
    if np.any(counts != 2):
        raise ValueError("Mesh is open or non-manifold (edge incidence is not 2).")
    direction = np.where(directed[:, 0] < directed[:, 1], 1, -1)
    if np.any(np.bincount(edge_ids, weights=direction) != 0):
        raise ValueError("Mesh has inconsistent face winding.")

    # Remove unused vertices, then centre every shape independently.
    used, remap = np.unique(f, return_inverse=True)
    v = v[used]
    f = remap.reshape(f.shape)
    v = v - (v.min(axis=0) + v.max(axis=0)) / 2.0

    if ROTATE_Z_UP_TO_Y_UP:
        v = v[:, [0, 2, 1]]
        v[:, 2] *= -1

    extent = np.ptp(v, axis=0)
    if np.any(extent <= 0):
        raise ValueError("Mesh extent is zero along at least one axis.")

    t = v[f]
    volume = float(abs(np.einsum("ij,ij->i", t[:, 0],
                                 np.cross(t[:, 1], t[:, 2])).sum()) / 6.0)
    if not math.isfinite(volume) or volume <= 0:
        raise ValueError("Mesh does not enclose a positive volume.")
    return v, f, extent, volume


def solid_voxels(vertices, faces, size, n=RESOLUTION):
    """
    Filled-volume voxelization by ray parity along X.

    Coordinates are converted to a shared voxel grid. Every voxel centre
    is classified as inside/outside by counting triangle crossings.
    Tiny deterministic ray offsets avoid hitting shared triangle edges.
    The meshes must be closed, consistently wound and non-self-intersecting.
    """
    points = vertices * (n / size) + n / 2.0
    if points.min() < 1 or points.max() > n - 1:
        raise ValueError("Geometry touches grid boundary; increase padding.")

    triangles = points[faces]

    # Retry a tiny different ray offset if a numerical edge tie creates odd parity.
    for yoff, zoff in [(2.17e-7, 3.91e-7), (1.13e-5, -2.37e-5)]:
        crossings = np.zeros((n, n, n), dtype=np.bool_)
        bad = False
        for tri in triangles:
            a, b, c = tri
            u, w = b - a, c - a
            det = u[1] * w[2] - u[2] * w[1]
            # Faces parallel to the ray have zero projected area.
            if abs(det) < 1e-14:
                continue

            yl = max(0, int(math.ceil(tri[:, 1].min() - 0.5 - yoff)))
            yh = min(n - 1, int(math.floor(tri[:, 1].max() - 0.5 - yoff)))
            zl = max(0, int(math.ceil(tri[:, 2].min() - 0.5 - zoff)))
            zh = min(n - 1, int(math.floor(tri[:, 2].max() - 0.5 - zoff)))
            if yh < yl or zh < zl:
                continue

            ys = np.arange(yl, yh + 1, dtype=np.float64)[:, None] + 0.5 + yoff - a[1]
            zs = np.arange(zl, zh + 1, dtype=np.float64)[None, :] + 0.5 + zoff - a[2]
            s = (ys * w[2] - zs * w[1]) / det
            t = (u[1] * zs - u[2] * ys) / det
            inside = (s >= 0.0) & (t >= 0.0) & (s + t <= 1.0)
            iy, iz = np.nonzero(inside)
            if not len(iy):
                continue

            x = a[0] + s[iy, iz] * u[0] + t[iy, iz] * w[0]
            ix = np.ceil(x - 0.5).astype(np.int64)
            if np.any(ix < 0) or np.any(ix >= n):
                bad = True
                break
            # One intersection per (y,z) for a nondegenerate projected triangle.
            crossings[ix, iy + yl, iz + zl] ^= True

        if bad or np.any(np.logical_xor.reduce(crossings, axis=0)):
            del crossings
            continue

        # A crossing toggles occupancy for all voxel centres to its right.
        # logical_xor.accumulate permits in-place accumulation, but NumPy
        # may allocate a temporary internally.
        np.logical_xor.accumulate(crossings, axis=0, out=crossings)
        if not np.any(crossings):
            raise ValueError("No occupied voxels; geometry may be below grid resolution.")
        if (crossings[0].any() or crossings[-1].any() or
                crossings[:, 0].any() or crossings[:, -1].any() or
                crossings[:, :, 0].any() or crossings[:, :, -1].any()):
            raise ValueError("Occupied boundary voxels detected.")
        return crossings

    raise ValueError("Ray intersections did not close; check mesh topology.")


def downsample(grid, factor):
    """Binary max pooling, equivalent to DECOR-GAN's occupancy downsampling."""
    n = grid.shape[0]
    if n % factor:
        raise ValueError("Voxel resolution must be divisible by pooling factor.")
    m = n // factor
    return grid.reshape(m, factor, m, factor, m, factor).any(axis=(1, 3, 5))


def binvox_write(path, grid, size):
    """Write BINVOX v1, XZY run ordering, using uint8 value/count pairs."""
    n = grid.shape[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".binvox_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            header = (
                f"#binvox 1\ndim {n} {n} {n}\n"
                f"translate {-size/2:.17g} {-size/2:.17g} {-size/2:.17g}\n"
                f"scale {size:.17g}\ndata\n"
            )
            stream.write(header.encode("ascii"))

            # X is slowest, Y fastest, Z between them. Encode one X plane
            # at a time to keep memory low. Runs may legally end at a plane edge.
            for plane in grid:
                data = plane.T.ravel().astype(np.uint8)
                edges = np.flatnonzero(data[1:] != data[:-1]) + 1
                starts = np.concatenate(([0], edges))
                lengths = np.diff(np.concatenate((starts, [len(data)])))
                chunks = (lengths + 254) // 255
                encoded = np.empty((int(chunks.sum()), 2), dtype=np.uint8)
                encoded[:, 0] = np.repeat(data[starts], chunks)
                encoded[:, 1] = 255
                encoded[np.cumsum(chunks) - 1, 1] = (lengths - 1) % 255 + 1
                stream.write(encoded.tobytes())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def validate_binvox(path, grid):
    """Verify the header and every occupied/unoccupied voxel via RLE decoding."""
    n = grid.shape[0]
    with path.open("rb") as stream:
        if stream.readline().strip() != b"#binvox 1":
            raise ValueError("BINVOX header version invalid.")
        if stream.readline().split() != [
            b"dim", str(n).encode(), str(n).encode(), str(n).encode()
        ]:
            raise ValueError("BINVOX dimensions invalid.")
        if not stream.readline().startswith(b"translate "):
            raise ValueError("BINVOX translation invalid.")
        if not stream.readline().startswith(b"scale "):
            raise ValueError("BINVOX scale invalid.")
        if stream.readline().strip() != b"data":
            raise ValueError("Missing BINVOX data marker.")
        data = np.frombuffer(stream.read(), dtype=np.uint8)
    if len(data) % 2:
        raise ValueError("Invalid BINVOX RLE length.")
    values, counts = data[0::2], data[1::2]
    if np.any(values > 1) or np.any(counts == 0) or int(counts.sum()) != n**3:
        raise ValueError("BINVOX byte counts or occupancy values are invalid.")
    # Decode one X plane at a time: writer intentionally ends runs at each plane.
    ends = np.cumsum(counts, dtype=np.int64)
    for x in range(n):
        start = int(np.searchsorted(ends, x*n*n, side="right"))
        stop = int(np.searchsorted(ends, (x+1)*n*n, side="left")) + 1
        decoded = np.repeat(values[start:stop], counts[start:stop])
        if decoded.size != n*n or not np.array_equal(decoded.reshape(n, n).T, grid[x]):
            raise ValueError(f"BINVOX occupancy round-trip mismatch on slice {x}.")


def binary_iou(a, b):
    """Intersection over union: 1.0 means identical occupied voxel sets."""
    intersection = np.count_nonzero(a & b)
    union = np.count_nonzero(a) + np.count_nonzero(b) - intersection
    return float(intersection / union) if union else 1.0


def z_symmetry_iou(grid, occupied_count=None):
    """Compare occupancy with its reflection across the centre Z plane.

    Do this in X slices to avoid allocating another full 512^3 array.
    """
    occupied = int(grid.sum()) if occupied_count is None else occupied_count
    intersection = sum(np.count_nonzero(plane & plane[:, ::-1]) for plane in grid)
    union = 2 * occupied - intersection
    return float(intersection / union) if union else 1.0


def find_decor_root(explicit_root, input_dir):
    """Find the root loader, not data_preparation's similarly named reader."""
    required = ("main.py", "modelAE.py", "utils.py", "binvox_rw.py")
    if explicit_root is not None:
        root = Path(explicit_root).expanduser().resolve()
        if not all((root / name).is_file() for name in required):
            raise ValueError(f"Not a DECOR-GAN repository root: {root}. "
                             "Expected main.py, modelAE.py, utils.py and binvox_rw.py.")
        return root
    for start in (Path(__file__).resolve().parent, input_dir.resolve()):
        for root in (start, *start.parents):
            if all((root / name).is_file() for name in required):
                return root
    return None


class NativeValidator:
    """Optional smoke test using the user's unmodified local DECOR-GAN modules."""

    def __init__(self, root, count):
        self.root = root
        self.count = count
        self.attempted = 0
        self.reader = None
        self.utils = None
        self.unavailable = ""
        if self.count <= 0:
            self.unavailable = "Native check disabled."
        elif root is None:
            self.unavailable = ("Repository not found. Use --decor-gan-root "
                                "to point to the folder containing main.py.")
        else:
            print(f"Native DECOR-GAN loader check: {root}")
            print(f"  Checking the first {count} successfully voxelized sample(s).")

    def _load_modules(self):
        # Never modify repository files or patch NumPy aliases.
        # This is deliberately the actual import path the user will train with.
        sys.path.insert(0, str(self.root))
        try:
            self.reader = importlib.import_module("binvox_rw")
            self.utils = importlib.import_module("utils")
        finally:
            sys.path.pop(0)
        for mod, filename in ((self.reader, "binvox_rw.py"), (self.utils, "utils.py")):
            module_file = getattr(mod, "__file__", None)
            if module_file is None or Path(module_file).resolve() != (self.root / filename).resolve():
                raise ImportError(f"Imported the wrong {filename}: {module_file}")
        if not callable(getattr(self.reader, "read_as_3d_array", None)):
            raise AttributeError("binvox_rw.read_as_3d_array not found.")
        for name in ("get_vox_from_binvox", "get_vox_from_binvox_1over2"):
            if not callable(getattr(self.utils, name, None)):
                raise AttributeError(f"utils.{name} not found.")

    def check(self, path, grid, fine):
        if self.unavailable:
            return "NOT_RUN", self.unavailable
        if self.attempted >= self.count:
            return "NOT_RUN", "Native sample-check limit reached."
        self.attempted += 1
        if self.reader is None or self.utils is None:
            try:
                self._load_modules()
            except Exception as exc:
                self.reader = self.utils = None
                self.unavailable = f"Native import failed: {type(exc).__name__}: {exc}"
                return "FAILED", self.unavailable
        try:
            # First verify actual 512^3 raw occupancy and XYZ coordinate order.
            with path.open("rb") as stream:
                raw = self.reader.read_as_3d_array(stream, fix_coords=True).data
            if raw.shape != grid.shape or not np.array_equal(raw, grid):
                raise ValueError("Native BINVOX reader produced different occupancy or axes.")
            del raw

            # 256^3 mode: the original loader max-pools 512 -> 256.
            loaded_256 = self.utils.get_vox_from_binvox(str(path))
            expected_256 = downsample(grid, 2)
            if loaded_256.shape != expected_256.shape or not np.array_equal(loaded_256, expected_256):
                raise ValueError("Native 256^3 output differs from expected max pooling.")
            del loaded_256, expected_256

            # Original 128^3 mode: central 128 cube embedded in a 256 cube.
            # The central offset is 64; modelAE crops this padded grid afterwards.
            loaded_128 = self.utils.get_vox_from_binvox_1over2(str(path))
            if loaded_128.shape != (256, 256, 256):
                raise ValueError(f"Native 128 mode unexpected shape: {loaded_128.shape}")
            central = loaded_128[64:192, 64:192, 64:192]
            if not np.array_equal(central, fine):
                raise ValueError("Native central 128^3 occupancy differs from expected max pooling.")
            if np.count_nonzero(loaded_128) != np.count_nonzero(fine):
                raise ValueError("Native 128 mode has nonempty voxels outside the central domain.")
            return "PASS", "Native 512 reader, 256 mode and padded 128 mode agree."
        except Exception as exc:
            # Do not stop otherwise valid exports. A native failure must be
            # resolved before training; in particular older readers use np.bool.
            return "FAILED", f"{type(exc).__name__}: {exc}"


def write_mesh_preview(path, grid, size, marching_cubes):
    """Optional surface OBJ from 128^3 occupancy, in the same model coordinates."""
    vertices, faces, _, _ = marching_cubes(grid.astype(np.float32), level=0.5)
    pitch = size / grid.shape[0]
    vertices = (vertices + 0.5) * pitch - size / 2
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        stream.write("# Marching cubes preview from fine voxel occupancy; not training data.\n")
        for vertex in vertices:
            stream.write("v {:.9g} {:.9g} {:.9g}\n".format(*vertex))
        for face in faces:
            stream.write("f {} {} {}\n".format(*(face + 1)))


def make_preview(path, sample_id, grids):
    """Three views of the same volume at 512, 128 and 32."""
    tile, pad = 160, 12
    rows = ["Front (XY)", "Side (ZY)", "Central XY section"]
    width = 145 + 3 * (tile + pad) + pad
    height = 50 + 3 * (tile + pad) + pad
    image = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(image)
    draw.text((pad, 6), sample_id, fill="#212936")
    for col, grid in enumerate(grids):
        n = grid.shape[0]
        x = 145 + col * (tile + pad)
        draw.text((x, 30), f"{n} x {n} x {n}", fill="#212936")
        panels = [grid.any(axis=2).T, grid.any(axis=0),
                  grid[:, :, n//2].T]
        # Y is vertical; reverse row order for screen coordinates.
        for row, panel in enumerate(panels):
            y = 50 + row * (tile + pad)
            if col == 0:
                draw.text((pad, y + 8), rows[row], fill="#212936")
            pixels = np.where(panel[::-1], 47, 235).astype(np.uint8)
            im = Image.fromarray(pixels).resize((tile, tile), Image.Resampling.NEAREST)
            image.paste(im.convert("RGB"), (x, y))
            draw.rectangle((x, y, x + tile - 1, y + tile - 1), outline="#c4cbd4")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def save_report(path, rows):
    fields = ["sample_id", "source", "status", "message", "extent_x", "extent_y",
              "extent_z", "mesh_volume", "voxel_volume", "volume_error_percent",
              "occupied_512", "occupied_128", "occupied_32",
              "symmetry_z_iou_512", "symmetry_z_iou_128", "symmetry_z_iou_32",
              "duplicate_of_32", "closest_previous_32", "closest_iou_32",
              "native_loader_status", "native_loader_message",
              "binvox_path", "mesh_preview_path", "seconds"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(input_dir, output_dir, limit=None, decor_root=None,
        native_count=NATIVE_CHECK_COUNT, mesh_preview=False):
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input folder does not exist: {input_dir}")
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("Input and output folders must be different.")
    paths = sorted((p for p in input_dir.iterdir()
                    if p.is_file() and p.suffix.lower() == ".obj"),
                   key=lambda p: p.name.casefold())
    if not paths:
        raise ValueError(f"No OBJ files found in {input_dir}")
    ids = [p.stem.casefold() for p in paths]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample filenames (case-insensitive).")
    if not 0.01 <= PADDING_FRACTION < 0.45:
        raise ValueError("PADDING_FRACTION must be between 0.01 and 0.45.")

    if not 0 <= SYMMETRY_IOU_THRESHOLD <= 1 or not 0 <= NEAR_DUPLICATE_IOU_THRESHOLD <= 1:
        raise ValueError("IoU thresholds must be between 0 and 1.")
    root = find_decor_root(decor_root, input_dir) if native_count else None
    validator = NativeValidator(root, native_count)
    if validator.unavailable:
        print("Native loader:", validator.unavailable)
    marching_cubes = None
    if mesh_preview:
        try:
            from skimage.measure import marching_cubes
        except ImportError as exc:
            raise ValueError("--mesh-preview requires scikit-image. "
                             "Run: python -m pip install scikit-image") from exc

    print(f"Scanning {len(paths)} OBJ files for the common voxel domain...")
    rows, valid, max_extent = [], [], 0.0
    # Retain only file paths and dimensions, not every mesh in memory.
    for path in paths:
        try:
            _, _, extent, _ = read_obj(path)
            max_extent = max(max_extent, float(extent.max()))
            valid.append(path)
        except Exception as exc:
            rows.append(dict(sample_id=path.stem, source=str(path),
                             status="FAILED", message=str(exc)))
            print(f"  FAILED {path.name}: {exc}")

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "voxelization_report.csv"
    if not valid:
        save_report(report_path, rows)
        raise ValueError(f"No valid solid meshes. See {report_path}")

    size = max_extent / (1.0 - 2.0 * PADDING_FRACTION)
    domain = {
        "resolution": RESOLUTION,
        "domain_size": size,
        "voxel_pitch": size / RESOLUTION,
        "padding_fraction_each_side": PADDING_FRACTION,
        "mesh_orientation": "Y-up (x,z,-y)" if ROTATE_Z_UP_TO_Y_UP else "original",
        "center": [0, 0, 0],
        "stored_axis_order": "xzy",
        "voxelization": "solid ray parity, voxel-centre sampling",
    }
    domain_path = output_dir / "voxelization_domain.json"
    existing_bins = list(output_dir.glob("*/model_depth_fusion.binvox"))
    if existing_bins:
        if not domain_path.exists():
            raise ValueError("Output already contains BINVOX files without a known "
                             "domain. Choose a new output folder.")
        old = json.loads(domain_path.read_text(encoding="utf-8"))
        if old != domain:
            raise ValueError("Common grid or settings changed. Choose a NEW output "
                             "folder to avoid mixing incompatible voxel scales.")
    domain_path.write_text(json.dumps(domain, indent=2), encoding="utf-8")

    stale = [p.parent.name for p in existing_bins if p.parent.name.casefold() not in ids]
    if stale:
        print("WARNING: output contains samples no longer in input:", ", ".join(stale))

    selected = valid if limit is None else valid[:limit]
    print(f"Common domain: {size:.6g} units; pitch: {size/RESOLUTION:.6g}")
    print(f"Processing {len(selected)} of {len(valid)} valid OBJ files. CPU only.")
    print("Existing output for the same sample is replaced after validation.")
    seen_coarse = {}
    previous_grids = []
    for index, path in enumerate(selected, 1):
        start = time.perf_counter()
        row = dict(sample_id=path.stem, source=str(path))
        grid = fine = coarse = None
        try:
            print(f"[{index}/{len(selected)}] {path.name}", flush=True)
            v, f, extent, volume = read_obj(path)
            grid = solid_voxels(v, f, size)
            fine = downsample(grid, 4)
            coarse = downsample(fine, 4)
            n512 = int(grid.sum())
            n128, n32 = int(fine.sum()), int(coarse.sum())
            volume_voxel = n512 * (size / RESOLUTION)**3
            error_pct = abs(volume_voxel - volume) / volume * 100
            key = hashlib.sha256(np.packbits(coarse).tobytes()).hexdigest()
            duplicate = seen_coarse.get(key, "")
            symmetry_512 = z_symmetry_iou(grid, n512)
            symmetry_128 = z_symmetry_iou(fine, n128)
            symmetry_32 = z_symmetry_iou(coarse, n32)

            closest_id, closest_iou = "", None
            for other_id, other_grid in previous_grids:
                iou = binary_iou(coarse, other_grid)
                if closest_iou is None or iou > closest_iou:
                    closest_id, closest_iou = other_id, iou

            warnings = []
            if min(symmetry_128, symmetry_32) < SYMMETRY_IOU_THRESHOLD:
                warnings.append(
                    f"Z-reflection IoU: fine={symmetry_128:.4f}, coarse={symmetry_32:.4f}; "
                    "inspect orientation or use DECOR-GAN --asymmetry for intentional asymmetry."
                )
            if error_pct > 5.0:
                warnings.append("Voxel volume differs from mesh volume by >5%; inspect.")
            if duplicate:
                warnings.append(f"Identical 32^3 occupancy to {duplicate}.")
            elif closest_iou is not None and closest_iou >= NEAR_DUPLICATE_IOU_THRESHOLD:
                warnings.append(f"Near-identical 32^3 occupancy to {closest_id} (IoU {closest_iou:.4f}).")
            if min(np.ptp(np.argwhere(coarse), axis=0) + 1) < 3:
                warnings.append("Thin dimension spans fewer than 3 coarse voxels.")
            # Validate before replacing the final output.
            dest_dir = output_dir / path.stem
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / "model_depth_fusion.binvox"
            with tempfile.TemporaryDirectory(prefix=".check_", dir=dest_dir) as tmp:
                candidate = Path(tmp) / "model_depth_fusion.binvox"
                binvox_write(candidate, grid, size)
                validate_binvox(candidate, grid)
                # Native check is diagnostic, not a second voxelization method.
                native_status, native_message = validator.check(candidate, grid, fine)
                if native_status == "FAILED":
                    warnings.append("Native DECOR-GAN loader check failed; resolve before training.")
                os.replace(candidate, dest)
            make_preview(output_dir / "_previews" / (path.stem + ".png"),
                         path.stem, [grid, fine, coarse])
            mesh_path = ""
            if marching_cubes is not None:
                try:
                    mesh_dest = output_dir / "_previews" / (path.stem + "_128_surface.obj")
                    write_mesh_preview(mesh_dest, fine, size, marching_cubes)
                    mesh_path = str(mesh_dest)
                except Exception as exc:
                    warnings.append(f"Optional mesh preview failed: {exc}")
            if not duplicate:
                seen_coarse[key] = path.stem
            previous_grids.append((path.stem, coarse.copy()))
            row.update(status="WARNING" if warnings else "OK",
                       message=" ".join(warnings),
                       extent_x=float(extent[0]), extent_y=float(extent[1]),
                       extent_z=float(extent[2]), mesh_volume=volume,
                       voxel_volume=volume_voxel, volume_error_percent=error_pct,
                       occupied_512=n512, occupied_128=n128, occupied_32=n32,
                       symmetry_z_iou_512=round(symmetry_512, 6),
                       symmetry_z_iou_128=round(symmetry_128, 6),
                       symmetry_z_iou_32=round(symmetry_32, 6),
                       duplicate_of_32=duplicate, closest_previous_32=closest_id,
                       closest_iou_32="" if closest_iou is None else round(closest_iou, 6),
                       native_loader_status=native_status,
                       native_loader_message=native_message,
                       binvox_path=str(dest), mesh_preview_path=mesh_path)
            print(f"  {row['status']}: {n32:,} coarse voxels; volume error {error_pct:.2f}%; "
                  f"Z symmetry {symmetry_128:.4f}")
            if native_status != "NOT_RUN":
                print(f"  Native loader {native_status}: {native_message}")
            if warnings:
                print("  " + row["message"])
        except Exception as exc:
            message = str(exc)
            if (output_dir / path.stem / "model_depth_fusion.binvox").exists():
                message += " A BINVOX file exists for this ID; do not use it until checked."
            row.update(status="FAILED", message=message)
            print(f"  FAILED: {message}")
        finally:
            row["seconds"] = round(time.perf_counter() - start, 3)
            rows.append(row)
            save_report(report_path, rows)
            # Do not keep full grids from previous samples.
            del grid, fine, coarse
    print("\nFinished.")
    for status in ("OK", "WARNING", "FAILED"):
        print(f"  {status}: {sum(r['status'] == status for r in rows)}")
    print(f"Output: {output_dir}")
    print(f"Report: {report_path}")
    print(f"Previews: {output_dir / '_previews'}")
    native_pass = sum(r.get("native_loader_status") == "PASS" for r in rows)
    native_fail = sum(r.get("native_loader_status") == "FAILED" for r in rows)
    print(f"Native loader: {native_pass} passed, {native_fail} failed; "
          "remaining samples not tested by the native loader.")
    if native_fail:
        print("IMPORTANT: Resolve native loader failures before training.")
    elif not native_pass:
        print("IMPORTANT: Native loader compatibility has not been verified.")
    if limit is not None:
        print("Limited run; remove --limit to process the entire dataset.")
    if stale:
        print("Review stale outputs before making the training splits.")
    return 0 if not native_fail and all(r["status"] != "FAILED" for r in rows) else 1


def self_test():
    # Rectangular solid with deliberately different dimensions along all axes.
    v = np.array([[-2,-1,-0.5], [2,-1,-0.5], [2,1,-0.5], [-2,1,-0.5],
                  [-2,-1,0.5], [2,-1,0.5], [2,1,0.5], [-2,1,0.5]], dtype=float)
    f = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                  [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "box.obj"
        path.write_text("\n".join(
            ["v " + " ".join(map(str, xyz)) for xyz in v] +
            ["f " + " ".join(str(i+1) for i in tri) for tri in f]
        ), encoding="utf-8")
        vv, ff, extent, volume = read_obj(path)
        assert abs(volume - 8.0) < 1e-9
        grid = solid_voxels(vv, ff, 8.0, n=64)
        assert grid.sum() == 32 * 16 * 8
        occupied = np.argwhere(grid)
        assert np.array_equal(np.ptp(occupied, axis=0) + 1,
                              np.round(extent * 8).astype(int))
        dest = Path(tmp) / "test.binvox"
        binvox_write(dest, grid, 8.0)
        validate_binvox(dest, grid)
        assert downsample(grid, 4).sum() == 8 * 4 * 2
        assert z_symmetry_iou(grid) == 1.0
        coarse = downsample(grid, 4)
        assert binary_iou(coarse, coarse) == 1.0
        near = coarse.copy()
        near[tuple(np.argwhere(near)[0])] = False
        assert NEAR_DUPLICATE_IOU_THRESHOLD <= binary_iou(coarse, near) < 1.0
        shifted = np.roll(coarse, 1, axis=2)
        assert 0 < binary_iou(coarse, shifted) < 1
        assert z_symmetry_iou(shifted) < 1.0
    print("Self-test passed: OBJ parsing, solid occupancy, axis orientation, "
          "max pooling, BINVOX round trip, symmetry and IoU.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=INPUT_FOLDER)
    parser.add_argument("--output", type=Path, default=OUTPUT_FOLDER)
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only first N valid shapes, but scan all for shared scale.")
    parser.add_argument("--decor-gan-root", type=Path, default=DECOR_GAN_ROOT,
                        help="Folder containing the original main.py and root data loaders.")
    parser.add_argument("--native-check-count", type=int, default=NATIVE_CHECK_COUNT,
                        help="Number of successfully voxelized samples to check natively.")
    parser.add_argument("--skip-native-check", action="store_true",
                        help="Do not import the local DECOR-GAN repository.")
    parser.add_argument("--mesh-preview", action="store_true",
                        help="Export optional 128^3 marching-cubes OBJ previews (scikit-image).")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.native_check_count < 0:
        parser.error("--native-check-count cannot be negative.")
    input_dir = args.input.expanduser().resolve()
    output_dir = (args.output.expanduser().resolve() if args.output is not None
                  else input_dir.with_name(input_dir.name + "_voxelized"))
    return run(input_dir, output_dir, args.limit, args.decor_gan_root,
               0 if args.skip_native_check else args.native_check_count, args.mesh_preview)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(1)