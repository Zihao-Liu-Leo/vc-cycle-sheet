"""Spec-compliant Volume Cartographer (`VC3D` / `lasagna` / `vc_reader`) `.tifxyz` surface I/O.

Implements the exact `.tifxyz` format specification (`ScrollPrize/villa/lasagna/tifxyz_format.md`):
  - `x.tif`, `y.tif`, `z.tif`: single-channel `float32` TIFFs of identical shape `(H, W)` storing `(X, Y, Z)`
    global volume coordinates at `[row, col]`.
  - Invalid vertices store sentinel `(-1.0, -1.0, -1.0)` across all three coordinate planes.
  - Strictly enforces `Z > 0` for all valid vertices (official `vc_reader` invalidates `Z <= 0` on load).
  - `mask.tif`: single-channel `uint8` TIFF (`255` = valid, `0` = invalid).
  - Extra `*.tif` files (`cycle_error.tif`, `ridge_lock.tif`, `normal_shift_vx.tif`, `switch_seam_score.tif`):
    single-channel `float32` vertex attribute channels natively recognized by `lasagna` / `VC3D`.
  - `meta.json`: `uuid`, `name`, `type="seg"`, `format="tifxyz"`, `scale=[sx, sy]`, `bbox`, `area_vx2`, `area_cm2`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import uuid

import numpy as np
from PIL import Image
import tifffile

CORE_TIFXYZ_STEMS = {"x", "y", "z", "mask"}


@dataclass
class TifxyzSurface:
    x: np.ndarray                                   # (H, W) float32
    y: np.ndarray                                   # (H, W) float32
    z: np.ndarray                                   # (H, W) float32
    valid_mask: np.ndarray                          # (H, W) bool
    meta: Dict[str, Any] = field(default_factory=dict)
    extra_channels: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def shape(self) -> Tuple[int, int]:
        return int(self.x.shape[0]), int(self.x.shape[1])

    @property
    def scale_xy(self) -> Tuple[float, float]:
        sc = self.meta.get("scale", [0.05, 0.05])
        if isinstance(sc, (list, tuple)) and len(sc) >= 2:
            return float(sc[0]), float(sc[1])
        return 0.05, 0.05

    @property
    def step_col_row_vx(self) -> Tuple[float, float]:
        sx, sy = self.scale_xy
        return 1.0 / max(sx, 1e-8), 1.0 / max(sy, 1e-8)


def compute_quadmesh_area_vx2(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    valid_mask: np.ndarray,
) -> float:
    """Vectorized exact 3D triangulated quad surface area in squared coordinate voxels."""
    if x.shape[0] < 2 or x.shape[1] < 2:
        return 0.0
    q_valid = valid_mask[:-1, :-1] & valid_mask[1:, :-1] & valid_mask[:-1, 1:] & valid_mask[1:, 1:]
    if not np.any(q_valid):
        return 0.0
    pts = np.stack([x, y, z], axis=-1).astype(np.float64)
    p00 = pts[:-1, :-1][q_valid]
    p10 = pts[1:, :-1][q_valid]
    p01 = pts[:-1, 1:][q_valid]
    p11 = pts[1:, 1:][q_valid]
    a1 = 0.5 * np.linalg.norm(np.cross(p10 - p00, p11 - p00), axis=-1)
    a2 = 0.5 * np.linalg.norm(np.cross(p11 - p00, p01 - p00), axis=-1)
    return float(np.sum(a1 + a2))


def _imread_tif_safe(p: Path) -> np.ndarray:
    """Read a TIFF array via `tifffile`, falling back cleanly to `PIL.Image` for LZW TIFFs when `imagecodecs` is absent."""
    try:
        return tifffile.imread(p)
    except ValueError as exc:
        if "imagecodecs" in str(exc):
            from PIL import Image

            with Image.open(p) as im:
                return np.array(im)
        raise


def read_vc3d_tifxyz(tifxyz_dir: str | Path) -> TifxyzSurface:
    """Read a VC3D `.tifxyz` directory following `lasagna/tifxyz_format.md` load semantics."""
    d = Path(tifxyz_dir)
    for req in ("x.tif", "y.tif", "z.tif", "meta.json"):
        if not (d / req).is_file():
            raise FileNotFoundError(f"Missing required .tifxyz file: {d / req}")

    x = _imread_tif_safe(d / "x.tif").astype(np.float32)
    y = _imread_tif_safe(d / "y.tif").astype(np.float32)
    z = _imread_tif_safe(d / "z.tif").astype(np.float32)
    if not (x.ndim == 2 and x.shape == y.shape == z.shape):
        raise ValueError(f"Mismatched or non-2D .tifxyz shapes: x={x.shape}, y={y.shape}, z={z.shape}")

    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))

    # Official load-time validity rules (`tifxyz_format.md` §4.2):
    #   1. Finite coordinates
    #   2. Not sentinel (-1, -1, -1)
    #   3. Z > 0 (since Z <= 0 is invalidated on load by VC3D / vc_reader)
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    not_sentinel = ~((x == -1.0) & (y == -1.0) & (z == -1.0))
    pos_coords = (x >= 0.0) & (y >= 0.0) & (z > 0.0)
    valid = finite & not_sentinel & pos_coords

    mask_p = d / "mask.tif"
    if mask_p.is_file():
        m_img = _imread_tif_safe(mask_p)
        if m_img.shape == x.shape:
            valid = valid & (m_img >= 255)

    x_clean = np.where(valid, x, -1.0).astype(np.float32)
    y_clean = np.where(valid, y, -1.0).astype(np.float32)
    z_clean = np.where(valid, z, -1.0).astype(np.float32)

    extra: Dict[str, np.ndarray] = {}
    for p in sorted(d.glob("*.tif")):
        if p.name.startswith("."):
            continue
        stem = p.stem
        if stem in CORE_TIFXYZ_STEMS:
            continue
        arr = _imread_tif_safe(p)
        if arr.shape[:2] == x.shape:
            extra[stem] = arr.astype(np.float32)

    return TifxyzSurface(
        x=x_clean,
        y=y_clean,
        z=z_clean,
        valid_mask=valid,
        meta=meta,
        extra_channels=extra,
    )


def write_vc3d_tifxyz_from_xyz(
    tifxyz_dir: str | Path,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    valid_mask: np.ndarray,
    scale_xy: Tuple[float, float] = (0.05, 0.05),
    voxel_size_um: float = 2.4,
    segment_uuid: Optional[str] = None,
    extra_channels: Optional[Dict[str, np.ndarray]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write a spec-compliant VC3D `.tifxyz` surface directory (`x.tif`, `y.tif`, `z.tif`, `mask.tif`, `meta.json`)."""
    out = Path(tifxyz_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not (x.ndim == 2 and x.shape == y.shape == z.shape == valid_mask.shape):
        raise ValueError("x, y, z, and valid_mask must be 2D arrays of identical shape")

    # Enforce strict VC3D validity (`finite`, `x >= 0`, `y >= 0`, `z > 0`)
    valid = (
        valid_mask.astype(bool)
        & np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & (x >= 0.0)
        & (y >= 0.0)
        & (z > 0.0)
    )

    x_out = np.where(valid, x, -1.0).astype(np.float32)
    y_out = np.where(valid, y, -1.0).astype(np.float32)
    z_out = np.where(valid, z, -1.0).astype(np.float32)
    mask_u8 = np.where(valid, 255, 0).astype(np.uint8)

    tifffile.imwrite(out / "x.tif", x_out)
    tifffile.imwrite(out / "y.tif", y_out)
    tifffile.imwrite(out / "z.tif", z_out)
    tifffile.imwrite(out / "mask.tif", mask_u8)
    # Human-viewable PNG preview (`.png` extension does NOT collide with `.tif` channel discovery)
    Image.fromarray(mask_u8).save(out / "mask_preview.png", format="PNG")

    if extra_channels:
        for name, arr in extra_channels.items():
            if name in CORE_TIFXYZ_STEMS:
                continue
            if arr.shape != x_out.shape:
                raise ValueError(f"Extra channel '{name}' shape {arr.shape} != {x_out.shape}")
            ch = np.where(valid & np.isfinite(arr), arr, 0.0).astype(np.float32)
            tifffile.imwrite(out / f"{name}.tif", ch)

    area_vx2 = compute_quadmesh_area_vx2(x_out, y_out, z_out, valid)
    area_mm2 = area_vx2 * ((float(voxel_size_um) * 1e-3) ** 2)
    area_cm2 = area_mm2 / 100.0

    if np.any(valid):
        bbox: List[List[float]] = [
            [float(x_out[valid].min()), float(y_out[valid].min()), float(z_out[valid].min())],
            [float(x_out[valid].max()), float(y_out[valid].max()), float(z_out[valid].max())],
        ]
    else:
        bbox = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    seg_id = segment_uuid or out.stem or f"vc_cycle_{uuid.uuid4().hex[:10]}"
    meta: Dict[str, Any] = {
        "uuid": seg_id,
        "name": seg_id,
        "type": "seg",
        "format": "tifxyz",
        "scale": [float(scale_xy[0]), float(scale_xy[1])],
        "bbox": bbox,
        "area_vx2": round(float(area_vx2), 3),
        "area_mm2": round(float(area_mm2), 4),
        "area_cm2": round(float(area_cm2), 4),
        "voxel_size_um": float(voxel_size_um),
        "valid_vertex_fraction": round(float(valid.mean()), 5),
    }
    if extra_meta:
        meta.update(extra_meta)
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def validate_vc3d_tifxyz_dir(tifxyz_dir: str | Path) -> Dict[str, Any]:
    """Programmatically verify 100% compliance with `lasagna/tifxyz_format.md` & `vc_reader`."""
    d = Path(tifxyz_dir)
    issues: List[str] = []
    for req in ("x.tif", "y.tif", "z.tif", "mask.tif", "meta.json"):
        if not (d / req).is_file():
            issues.append(f"missing_{req}")
    if issues:
        return {"ok": False, "issues": issues}

    x = tifffile.imread(d / "x.tif")
    y = tifffile.imread(d / "y.tif")
    z = tifffile.imread(d / "z.tif")
    m = tifffile.imread(d / "mask.tif")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))

    if x.dtype != np.float32 or y.dtype != np.float32 or z.dtype != np.float32:
        issues.append("xyz_not_float32")
    if m.dtype != np.uint8:
        issues.append("mask_not_uint8")
    if not (x.ndim == 2 and x.shape == y.shape == z.shape == m.shape):
        issues.append("shape_mismatch")
    if meta.get("format") != "tifxyz":
        issues.append("meta_format_not_tifxyz")
    sc = meta.get("scale")
    if not (isinstance(sc, list) and len(sc) == 2 and sc[0] > 0 and sc[1] > 0):
        issues.append("invalid_scale")

    valid = m >= 255
    inv = ~valid
    if np.any(valid):
        if not np.all(np.isfinite(x[valid]) & np.isfinite(y[valid]) & np.isfinite(z[valid])):
            issues.append("nonfinite_valid_coords")
        if np.any(z[valid] <= 0.0):
            issues.append("valid_z_le_zero_would_be_dropped_by_vc_reader")
    if np.any(inv):
        if not (np.all(x[inv] == -1.0) and np.all(y[inv] == -1.0) and np.all(z[inv] == -1.0)):
            issues.append("invalid_vertices_not_minus1_sentinel")

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "shape": [int(x.shape[0]), int(x.shape[1])],
        "valid_vertices": int(valid.sum()),
        "total_vertices": int(valid.size),
        "scale": sc,
        "area_cm2": meta.get("area_cm2"),
    }


def write_masked_ply_from_xyz(
    ply_path: str | Path,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    valid_mask: np.ndarray,
    subsample: int = 1,
) -> Tuple[int, int]:
    """Write an ASCII `.ply` triangle mesh containing ONLY valid non-sentinel vertices & quads."""
    xs = x[::subsample, ::subsample]
    ys = y[::subsample, ::subsample]
    zs = z[::subsample, ::subsample]
    vs = valid_mask[::subsample, ::subsample]
    H, W = xs.shape

    vid = np.full((H, W), -1, dtype=np.int32)
    valid_rc = np.argwhere(vs)
    n_verts = int(len(valid_rc))
    if n_verts > 0:
        vid[valid_rc[:, 0], valid_rc[:, 1]] = np.arange(n_verts, dtype=np.int32)

    q00 = vid[:-1, :-1]
    q10 = vid[1:, :-1]
    q01 = vid[:-1, 1:]
    q11 = vid[1:, 1:]
    t1_ok = (q00 >= 0) & (q10 >= 0) & (q11 >= 0)
    t2_ok = (q00 >= 0) & (q11 >= 0) & (q01 >= 0)
    f1 = np.stack([q00[t1_ok], q10[t1_ok], q11[t1_ok]], axis=-1)
    f2 = np.stack([q00[t2_ok], q11[t2_ok], q01[t2_ok]], axis=-1)
    faces = np.concatenate([f1, f2], axis=0) if (len(f1) + len(f2)) > 0 else np.zeros((0, 3), dtype=np.int32)

    p = Path(ply_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = "\n".join([
        "ply",
        "format ascii 1.0",
        f"element vertex {n_verts}",
        "property float x",
        "property float y",
        "property float z",
        f"element face {len(faces)}",
        "property list uchar int vertex_indices",
        "end_header",
    ]) + "\n"

    v_lines = [
        f"{float(xs[r, c]):.3f} {float(ys[r, c]):.3f} {float(zs[r, c]):.3f}"
        for r, c in valid_rc
    ]
    f_lines = [f"3 {int(a)} {int(b)} {int(c)}" for a, b, c in faces]
    p.write_text(header + ("\n".join(v_lines + f_lines) + "\n" if (v_lines or f_lines) else ""), encoding="utf-8")
    return n_verts, int(len(faces))
