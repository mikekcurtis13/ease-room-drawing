"""QA validator and 4-view preview renderer for AFMG EASE 5 room models.

Checks:
  - Units ($INSUNITS == 1, inches)
  - Origin and bounding box in feet
  - Face count and per-layer breakdown
  - 3DFACE count (must be 0)
  - Non-planar faces
  - Open edges (watertight check for indoor rooms; skipped with --outdoor)
  - Flipped faces (inward normal consistency and signed volume direction)
  - Enclosed volume (flagged unreliable if faces are flipped, approximate if
    interior objects rest on room surfaces)
  - Generates a 4-view preview PNG with fixed, distinct layer colours

Exits non-zero when any error-level check fails.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import ezdxf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from shapely.geometry import LineString, Polygon

# Allow importing ease_cad when run as `python scripts/check_model.py`
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ease_cad import find_oda_converter

# Fixed, visually distinct preview colours per surface role
LAYER_COLORS: Dict[str, str] = {
    "FLOOR": "#C8A878",           # Warm tan
    "WALLS": "#7A8B99",           # Slate gray-blue
    "CEILING": "#B8C7D9",         # Pale steel
    "STAGE": "#D4882A",           # Rich amber
    "BALCONY": "#8E6B9E",         # Muted purple
    "GLASS": "#38BDF8",           # Bright sky cyan (distinct from FLOOR)
    "ACOUSTIC PANEL": "#4CAF50",  # Leaf green
    "OPENING": "#E040FB",         # Magenta
    "FOH": "#E57373",             # Coral red
    "SOFFIT": "#9FA8DA",          # Soft indigo
    "AUDIENCE": "#DC2626",        # Crimson
}

FALLBACK_PALETTE = [
    "#14B8A6",
    "#F59E0B",
    "#6366F1",
    "#EC4899",
    "#84CC16",
    "#0EA5E9",
]


def layer_color(layer: str) -> str:
    upper = layer.upper()
    if upper in LAYER_COLORS:
        return LAYER_COLORS[upper]
    if upper.startswith("AUDIENCE"):
        return LAYER_COLORS["AUDIENCE"]
    idx = abs(hash(upper)) % len(FALLBACK_PALETTE)
    return FALLBACK_PALETTE[idx]


@dataclass
class ExtractedFace:
    """Geometry extracted from a single DXF POLYLINE polyface entity."""

    layer: str
    vertices: List[Tuple[float, float, float]]  # inches
    triangles: List[Tuple[int, int, int]]       # indices into vertices
    visible_edges: List[Tuple[int, int]]        # directed boundary half-edges
    normal: np.ndarray
    max_planarity_err_in: float

    @property
    def is_audience(self) -> bool:
        return self.layer.upper().startswith("AUDIENCE")


@dataclass
class QAReport:
    path: str
    units_code: int
    units_ok: bool
    face_count: int
    structural_face_count: int
    audience_face_count: int
    three_d_face_count: int
    layer_counts: Dict[str, int]
    bbox_ft: Dict[str, Tuple[float, float]]
    non_planar_faces: int
    open_edges: int
    resting_contact_edges: int
    flipped_edges: int
    inverted_shell: bool
    volume_ft3: Optional[float]
    volume_note: str
    outdoor: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0


def _convert_dwg_to_temp_dxf(dwg_path: Path) -> Tuple[Path, tempfile.TemporaryDirectory]:
    oda = find_oda_converter()
    if oda is None:
        raise FileNotFoundError(
            "Cannot read .dwg directly without ODA File Converter. "
            "Pass the companion .dxf file or install ODA File Converter."
        )
    tmp = tempfile.TemporaryDirectory(prefix="ease_check_")
    in_dir = Path(tmp.name) / "in"
    out_dir = Path(tmp.name) / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    shutil.copy2(dwg_path, in_dir / dwg_path.name)
    cmd = [str(oda), str(in_dir), str(out_dir), "ACAD2018", "DXF", "0", "1", "*.dwg"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    dxf_out = out_dir / (dwg_path.stem + ".dxf")
    if res.returncode != 0 or not dxf_out.is_file():
        tmp.cleanup()
        raise RuntimeError(f"ODA conversion to DXF failed: {res.stderr or res.stdout}")
    return dxf_out, tmp


def _extract_polyface(entity) -> Optional[ExtractedFace]:
    """Extract vertices, triangles, visible boundary edges, normal, and planarity from a POLYLINE polyface."""
    layer = entity.dxf.layer.upper()
    verts: List[Tuple[float, float, float]] = []
    face_records = []

    for v in entity.vertices:
        if v.is_face_record:
            raw = [
                v.dxf.get("vtx0", 0),
                v.dxf.get("vtx1", 0),
                v.dxf.get("vtx2", 0),
                v.dxf.get("vtx3", 0),
            ]
            face_records.append(raw)
        elif v.is_poly_face_mesh_vertex:
            loc = v.dxf.location
            verts.append((float(loc.x), float(loc.y), float(loc.z)))

    if len(verts) < 3 or not face_records:
        return None

    triangles: List[Tuple[int, int, int]] = []
    visible_edges: List[Tuple[int, int]] = []

    for rec in face_records:
        # Filter out trailing 0s
        nonzero = [idx for idx in rec if idx != 0]
        if len(nonzero) < 3:
            continue
        k = len(nonzero)
        abs_idx = [abs(idx) - 1 for idx in nonzero]
        if any(i < 0 or i >= len(verts) for i in abs_idx):
            continue

        # Record visible directed edges (positive vertex index => edge starting at that vertex is visible)
        for i in range(k):
            if nonzero[i] > 0:
                visible_edges.append((abs_idx[i], abs_idx[(i + 1) % k]))

        # Fan-triangulate quad (or keep triangle)
        triangles.append((abs_idx[0], abs_idx[1], abs_idx[2]))
        if k == 4:
            triangles.append((abs_idx[0], abs_idx[2], abs_idx[3]))

    if not triangles:
        return None

    # Compute area-weighted normal from triangles
    arr = np.asarray(verts, dtype=float)
    normal_sum = np.zeros(3, dtype=float)
    for i0, i1, i2 in triangles:
        normal_sum += np.cross(arr[i1] - arr[i0], arr[i2] - arr[i0])
    n_len = float(np.linalg.norm(normal_sum))
    if n_len < 1e-10:
        return None
    normal = normal_sum / n_len

    # Check planarity of all vertices in this polyface
    centroid = arr.mean(axis=0)
    max_dev = float(np.max(np.abs((arr - centroid) @ normal)))

    return ExtractedFace(
        layer=layer,
        vertices=verts,
        triangles=triangles,
        visible_edges=visible_edges,
        normal=normal,
        max_planarity_err_in=max_dev,
    )


def _quantize_pt(pt: Tuple[float, float, float], tol: float = 0.05) -> Tuple[int, int, int]:
    return (
        int(round(pt[0] / tol)),
        int(round(pt[1] / tol)),
        int(round(pt[2] / tol)),
    )


def _face_polygon_2d(face: ExtractedFace):
    """Return (origin, u, v, normal, shapely_polygon) for point/segment-on-face queries."""
    arr = np.asarray(face.vertices, dtype=float)
    origin = arr.mean(axis=0)
    n = face.normal
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    v /= np.linalg.norm(v)

    tris_2d = []
    for i0, i1, i2 in face.triangles:
        pts2 = []
        for idx in (i0, i1, i2):
            d = arr[idx] - origin
            pts2.append((float(d @ u), float(d @ v)))
        p = Polygon(pts2)
        if p.is_valid and p.area > 1e-6:
            tris_2d.append(p)
    if not tris_2d:
        return None
    from shapely.ops import unary_union

    poly = unary_union(tris_2d)
    return origin, u, v, n, poly


def _edge_rests_on_face(
    p0: np.ndarray,
    p1: np.ndarray,
    face_cache,
    plane_tol: float = 0.15,
    poly_tol: float = 0.15,
) -> bool:
    """Return True if segment (p0, p1) lies on the plane and inside `face_cache`."""
    origin, u, v, n, poly = face_cache
    if abs(float((p0 - origin) @ n)) > plane_tol:
        return False
    if abs(float((p1 - origin) @ n)) > plane_tol:
        return False
    d0 = p0 - origin
    d1 = p1 - origin
    seg = LineString([(float(d0 @ u), float(d0 @ v)), (float(d1 @ u), float(d1 @ v))])
    return poly.buffer(poly_tol).covers(seg)


def check_model(
    path: Union[str, Path],
    *,
    outdoor: bool = False,
    preview_path: Optional[Union[str, Path]] = None,
) -> QAReport:
    """Run all QA checks on a DXF or DWG room model and optionally render a 4-view PNG."""
    src = Path(path)
    tmp_ctx = None
    try:
        if src.suffix.lower() == ".dwg":
            dxf_path, tmp_ctx = _convert_dwg_to_temp_dxf(src)
        else:
            dxf_path = src

        doc = ezdxf.readfile(str(dxf_path))
        msp = doc.modelspace()

        units_code = int(doc.header.get("$INSUNITS", 0))
        units_ok = units_code == 1

        three_d_face_count = 0
        faces: List[ExtractedFace] = []
        for ent in msp:
            dxftype = ent.dxftype()
            if dxftype == "3DFACE":
                three_d_face_count += 1
            elif dxftype == "POLYLINE" and ent.is_poly_face_mesh:
                ef = _extract_polyface(ent)
                if ef is not None:
                    faces.append(ef)

        structural = [f for f in faces if not f.is_audience]
        audience = [f for f in faces if f.is_audience]
        layer_counts = dict(sorted(Counter(f.layer for f in faces).items()))

        errors: List[str] = []
        warnings: List[str] = []

        if not units_ok:
            errors.append(f"$INSUNITS is {units_code} (expected 1 = inches).")
        if three_d_face_count > 0:
            errors.append(
                f"Found {three_d_face_count} 3DFACE entities. "
                "EASE models must use POLYLINE polyfaces (run merge_coplanar.py)."
            )
        if not structural:
            errors.append("No structural POLYLINE polyface surfaces found in modelspace.")

        # Bounding box in feet
        all_pts = [pt for f in faces for pt in f.vertices]
        if all_pts:
            arr_all = np.asarray(all_pts, dtype=float) / 12.0
            bbox_ft = {
                "x": (float(arr_all[:, 0].min()), float(arr_all[:, 0].max())),
                "y": (float(arr_all[:, 1].min()), float(arr_all[:, 1].max())),
                "z": (float(arr_all[:, 2].min()), float(arr_all[:, 2].max())),
            }
            x_mid = 0.5 * (bbox_ft["x"][0] + bbox_ft["x"][1])
            x_span = bbox_ft["x"][1] - bbox_ft["x"][0]
            if x_span > 1.0 and abs(x_mid) > max(5.0, 0.25 * x_span):
                warnings.append(
                    f"Room X center is {x_mid:.1f} ft (expected near X = 0 centerline)."
                )
            if abs(bbox_ft["z"][0]) > 2.0:
                warnings.append(
                    f"Lowest Z is {bbox_ft['z'][0]:.1f} ft (expected main floor near Z = 0)."
                )
        else:
            bbox_ft = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)}

        # Planarity check
        non_planar = sum(1 for f in faces if f.max_planarity_err_in > 0.05)
        if non_planar > 0:
            errors.append(f"{non_planar} face(s) exceed 0.05 in planarity tolerance.")

        # Edge connectivity & normal consistency check on structural faces
        # Map undirected quantized edge -> list of (face_idx, qa, qb, p0_in, p1_in)
        edge_map: Dict[
            Tuple[Tuple[int, int, int], Tuple[int, int, int]],
            List[Tuple[int, Tuple[int, int, int], Tuple[int, int, int], np.ndarray, np.ndarray]],
        ] = defaultdict(list)

        for f_idx, f in enumerate(structural):
            for i0, i1 in f.visible_edges:
                p0 = np.asarray(f.vertices[i0], dtype=float)
                p1 = np.asarray(f.vertices[i1], dtype=float)
                qa = _quantize_pt(f.vertices[i0])
                qb = _quantize_pt(f.vertices[i1])
                if qa == qb:
                    continue
                key = (qa, qb) if qa < qb else (qb, qa)
                edge_map[key].append((f_idx, qa, qb, p0, p1))

        # Precompute 2D face caches for resting-on-surface detection
        face_caches = [_face_polygon_2d(f) for f in structural]

        open_edges = 0
        resting_contact_edges = 0
        flipped_edges = 0

        for key, uses in edge_map.items():
            if len(uses) == 1:
                f_idx, _, _, p0, p1 = uses[0]
                # Check if this unmatched edge rests cleanly on another structural face
                rests = False
                for other_idx, fc in enumerate(face_caches):
                    if other_idx == f_idx or fc is None:
                        continue
                    if _edge_rests_on_face(p0, p1, fc):
                        rests = True
                        break
                if rests:
                    resting_contact_edges += 1
                else:
                    open_edges += 1
            elif len(uses) == 2:
                (_, qa0, qb0, _, _), (_, qa1, qb1, _, _) = uses
                # Consistent manifold orientation requires opposite directions
                if qa0 == qa1 and qb0 == qb1:
                    flipped_edges += 1

        if open_edges > 0 and not outdoor:
            errors.append(
                f"{open_edges} open (unmatched) edge(s) found. "
                "Indoor EASE models must be closed (use --outdoor for open-air venues)."
            )
        if flipped_edges > 0:
            errors.append(
                f"{flipped_edges} edge(s) have inconsistent (flipped) face normals."
            )

        # Enclosed volume (inward normals => -sum(v0 . (v1 x v2)) / 6)
        raw_vol_in3 = 0.0
        for f in structural:
            arr = np.asarray(f.vertices, dtype=float)
            for i0, i1, i2 in f.triangles:
                raw_vol_in3 += float(np.dot(arr[i0], np.cross(arr[i1], arr[i2]))) / 6.0

        # For inward-pointing normals, raw_vol_in3 is NEGATIVE; enclosed volume is -raw_vol_in3
        enclosed_vol_ft3 = -raw_vol_in3 / (12.0 ** 3)
        inverted_shell = False

        if structural and not outdoor and flipped_edges == 0 and open_edges == 0:
            if enclosed_vol_ft3 < 0:
                inverted_shell = True
                errors.append(
                    "All shell normals point OUTWARD instead of INTO the room "
                    f"(signed volume {enclosed_vol_ft3:,.0f} ft^3)."
                )

        if outdoor:
            vol_out: Optional[float] = None
            vol_note = "N/A (outdoor open venue)"
        elif flipped_edges > 0 or inverted_shell:
            vol_out = abs(enclosed_vol_ft3)
            vol_note = "UNRELIABLE — fix flipped/inverted face normals first"
        elif open_edges > 0:
            vol_out = abs(enclosed_vol_ft3)
            vol_note = "UNRELIABLE — model has open edges"
        elif resting_contact_edges > 0:
            vol_out = enclosed_vol_ft3
            vol_note = "approximate (interior objects rest on surfaces)"
        else:
            vol_out = enclosed_vol_ft3
            vol_note = "exact (closed manifold)"

        if preview_path is not None and faces:
            render_preview(faces, Path(preview_path), title=src.name)

        return QAReport(
            path=str(src),
            units_code=units_code,
            units_ok=units_ok,
            face_count=len(faces),
            structural_face_count=len(structural),
            audience_face_count=len(audience),
            three_d_face_count=three_d_face_count,
            layer_counts=layer_counts,
            bbox_ft=bbox_ft,
            non_planar_faces=non_planar,
            open_edges=open_edges,
            resting_contact_edges=resting_contact_edges,
            flipped_edges=flipped_edges,
            inverted_shell=inverted_shell,
            volume_ft3=vol_out,
            volume_note=vol_note,
            outdoor=outdoor,
            errors=errors,
            warnings=warnings,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def render_preview(faces: Sequence[ExtractedFace], out_path: Path, title: str = "") -> Path:
    """Render a 4-view PNG preview (Plan, Front Elevation, Side Section, 3D Isometric)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14, 10), dpi=140)
    fig.suptitle(f"EASE Room Model Preview — {title}", fontsize=13, fontweight="bold")

    ax_plan = fig.add_subplot(2, 2, 1)
    ax_front = fig.add_subplot(2, 2, 2)
    ax_side = fig.add_subplot(2, 2, 3)
    ax_3d = fig.add_subplot(2, 2, 4, projection="3d")

    legend_handles = {}

    for f in faces:
        pts_ft = np.asarray(f.vertices, dtype=float) / 12.0
        col = layer_color(f.layer)
        alpha = 0.55 if f.is_audience else (0.28 if f.layer == "CEILING" else 0.45)

        if f.layer not in legend_handles:
            legend_handles[f.layer] = plt.Rectangle((0, 0), 1, 1, facecolor=col, edgecolor="#333333", alpha=0.75)

        # Draw visible edges in orthographic views + shaded triangles in 3D
        tris_3d = []
        for i0, i1, i2 in f.triangles:
            tri = [pts_ft[i0], pts_ft[i1], pts_ft[i2]]
            tris_3d.append(tri)
            # Fill lightly in plan for floor/stage/audience/balcony
            if f.layer in ("FLOOR", "STAGE", "BALCONY") or f.is_audience:
                ax_plan.fill(
                    [p[0] for p in tri],
                    [p[1] for p in tri],
                    color=col,
                    alpha=0.35 if not f.is_audience else 0.55,
                    linewidth=0,
                )

        for i0, i1 in f.visible_edges:
            a, b = pts_ft[i0], pts_ft[i1]
            lw = 1.2 if not f.is_audience else 1.5
            ax_plan.plot([a[0], b[0]], [a[1], b[1]], color=col, linewidth=lw)
            ax_front.plot([a[0], b[0]], [a[2], b[2]], color=col, linewidth=lw)
            ax_side.plot([a[1], b[1]], [a[2], b[2]], color=col, linewidth=lw)

        poly3d = Poly3DCollection(tris_3d, facecolors=col, edgecolors="#222222", linewidths=0.25, alpha=alpha)
        ax_3d.add_collection3d(poly3d)

    # Configure orthographic axes
    for ax, ttl, xl, yl in (
        (ax_plan, "Plan (Top: X vs Y, Stage +Y)", "X (ft)", "Y (ft)"),
        (ax_front, "Front Elevation (X vs Z)", "X (ft)", "Z (ft)"),
        (ax_side, "Side Section (Y vs Z)", "Y (ft)", "Z (ft)"),
    ):
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel(xl, fontsize=9)
        ax.set_ylabel(yl, fontsize=9)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.axhline(0, color="#666666", linewidth=0.6, alpha=0.5)
        ax.axvline(0, color="#666666", linewidth=0.6, alpha=0.5)

    # Configure 3D equal aspect bounds
    all_ft = np.vstack([np.asarray(f.vertices, dtype=float) / 12.0 for f in faces])
    mins = all_ft.min(axis=0)
    maxs = all_ft.max(axis=0)
    centers = 0.5 * (mins + maxs)
    half = max(float(np.max(maxs - mins)) * 0.55, 1.0)
    ax_3d.set_xlim(centers[0] - half, centers[0] + half)
    ax_3d.set_ylim(centers[1] - half, centers[1] + half)
    ax_3d.set_zlim(max(mins[2] - 1.0, centers[2] - half), centers[2] + half)
    ax_3d.set_title("3D Isometric", fontsize=10)
    ax_3d.set_xlabel("X (ft)", fontsize=8)
    ax_3d.set_ylabel("Y (ft)", fontsize=8)
    ax_3d.set_zlabel("Z (ft)", fontsize=8)
    ax_3d.view_init(elev=24, azim=-55)

    if legend_handles:
        fig.legend(
            legend_handles.values(),
            legend_handles.keys(),
            loc="lower center",
            ncol=min(len(legend_handles), 6),
            fontsize=8,
            frameon=True,
        )

    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(str(out_path))
    plt.close(fig)
    return out_path


def _print_report(report: QAReport) -> None:
    status = "PASS" if report.passed else "FAIL"
    print(f"=== EASE Model QA: {status} ===")
    print(f"File:       {report.path}")
    print(f"Units:      $INSUNITS={report.units_code} ({'OK: inches' if report.units_ok else 'ERROR'})")
    print(
        f"Faces:      {report.face_count} total "
        f"({report.structural_face_count} structural, {report.audience_face_count} audience)"
    )
    print(f"3DFACEs:    {report.three_d_face_count}")
    print(
        f"Extents:    X [{report.bbox_ft['x'][0]:.2f}, {report.bbox_ft['x'][1]:.2f}] ft | "
        f"Y [{report.bbox_ft['y'][0]:.2f}, {report.bbox_ft['y'][1]:.2f}] ft | "
        f"Z [{report.bbox_ft['z'][0]:.2f}, {report.bbox_ft['z'][1]:.2f}] ft"
    )
    print(f"Non-planar: {report.non_planar_faces}")
    print(
        f"Edges:      {report.open_edges} open, "
        f"{report.resting_contact_edges} resting-on-surface, "
        f"{report.flipped_edges} flipped"
    )
    if report.volume_ft3 is not None:
        print(f"Volume:     {report.volume_ft3:,.1f} ft^3 ({report.volume_note})")
    else:
        print(f"Volume:     {report.volume_note}")
    print("Layers:")
    for layer, count in report.layer_counts.items():
        print(f"  - {layer}: {count}")
    if report.warnings:
        print("Warnings:")
        for w in report.warnings:
            print(f"  [WARN] {w}")
    if report.errors:
        print("Errors:")
        for e in report.errors:
            print(f"  [ERROR] {e}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate an EASE 5 room model (DXF/DWG) and render a 4-view preview.")
    parser.add_argument("model", help="Path to .dxf or .dwg room model")
    parser.add_argument("--preview", help="Output path for 4-view preview PNG (default: <model>_preview.png)")
    parser.add_argument("--no-preview", action="store_true", help="Skip rendering the preview PNG")
    parser.add_argument("--outdoor", action="store_true", help="Allow open shell (for outdoor venues/stadiums)")
    parser.add_argument("--json", action="store_true", help="Print QA report as JSON")
    args = parser.parse_args(argv)

    model_path = Path(args.model)
    preview = None if args.no_preview else (Path(args.preview) if args.preview else model_path.with_name(model_path.stem + "_preview.png"))

    report = check_model(model_path, outdoor=args.outdoor, preview_path=preview)
    if args.json:
        print(
            json.dumps(
                {
                    "passed": report.passed,
                    "path": report.path,
                    "units_code": report.units_code,
                    "face_count": report.face_count,
                    "structural_face_count": report.structural_face_count,
                    "audience_face_count": report.audience_face_count,
                    "three_d_face_count": report.three_d_face_count,
                    "layer_counts": report.layer_counts,
                    "bbox_ft": report.bbox_ft,
                    "non_planar_faces": report.non_planar_faces,
                    "open_edges": report.open_edges,
                    "resting_contact_edges": report.resting_contact_edges,
                    "flipped_edges": report.flipped_edges,
                    "inverted_shell": report.inverted_shell,
                    "volume_ft3": report.volume_ft3,
                    "volume_note": report.volume_note,
                    "errors": report.errors,
                    "warnings": report.warnings,
                },
                indent=2,
            )
        )
    else:
        _print_report(report)
        if preview is not None and preview.is_file():
            print(f"Preview:    {preview}")

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
