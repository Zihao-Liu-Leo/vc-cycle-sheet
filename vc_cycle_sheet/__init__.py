"""vc_cycle_sheet: Pure-geometry 2D Variational Bidirectional Cycle-Consistent Single-Sheet
Unwrapping and VC3D `.tifxyz` Sub-Voxel Label Snapping & Sheet-Switch Auditing.

Open-source contribution for Herculaneum scroll virtual unwrapping using ONLY raw CT OME-Zarr
volumes and the public `scrollprize/surface_m7_nnunet` 3D surface predictor.
"""
from .tifxyz_io import (
    TifxyzSurface,
    read_vc3d_tifxyz,
    validate_vc3d_tifxyz_dir,
    write_masked_ply_from_xyz,
    write_vc3d_tifxyz_from_xyz,
)
from .variational_core import (
    LargeSheetTraceConfig,
    LargeSheetTraceResult,
    TifxyzSnapAuditConfig,
    TifxyzSnapAuditResult,
    snap_and_audit_tifxyz,
    trace_large_sheet_from_seed,
)
from .zarr_stream import (
    OpenScrollZarrStreamer,
    SurfaceM7PurePredictor,
    UmbilicusCurve,
    estimate_umbilicus_from_ct,
    load_umbilicus_curve,
)

__version__ = "3.3.0"

__all__ = [
    "__version__",
    "TifxyzSurface",
    "read_vc3d_tifxyz",
    "write_vc3d_tifxyz_from_xyz",
    "validate_vc3d_tifxyz_dir",
    "write_masked_ply_from_xyz",
    "OpenScrollZarrStreamer",
    "UmbilicusCurve",
    "load_umbilicus_curve",
    "estimate_umbilicus_from_ct",
    "SurfaceM7PurePredictor",
    "LargeSheetTraceConfig",
    "LargeSheetTraceResult",
    "trace_large_sheet_from_seed",
    "TifxyzSnapAuditConfig",
    "TifxyzSnapAuditResult",
    "snap_and_audit_tifxyz",
]
