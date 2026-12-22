"""QA validator, revision diff, and 4-view preview renderer for AFMG EASE 5 room models.

Checks:
  - Units ($INSUNITS == 1, inches)
  - Origin and bounding box in feet
  - Face count and per-layer breakdown
  - 3DFACE count (must be 0) and warnings for unmerged MESH/INSERT/3DSOLID
  - Non-planar faces (> 0.05 in) with worst-vertex 3D coordinates
  - Coplanar overlapping structural faces (e.g. GLASS over WALLS without inset)
  - Open edges (watertight check for indoor rooms; skipped with --outdoor)
  - Non-manifold edges shared by >2 faces
  - Flipped faces (inward normal consistency and signed volume direction)
  - Enclosed volume (flagged unreliable if faces are flipped/open, approximate if
    interior objects rest on room surfaces)
  - Optional revision diff (--diff <baseline.dxf|dwg>) against a previous model
  - Generates a 4-view preview PNG with fixed layer colours + defect overlays

Exits non-zero when any error-level check fails.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import ezdxf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ease_cad import (
    _is_convex_ccw_2d,
    _newell_normal,
    _plane_basis,
    _signed_area_2d,
    convert_dwg_to_temp_dxf,
    triangulate_polygon_2d,
)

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
    idx = zlib.crc32(upper.encode("utf-8")) % len(FALLBACK_PALETTE)
    return FALLBACK_PALETTE[idx]


@dataclass
class ExtractedFace:
    """Geometry extracted from a single DXF POLYLINE polyface entity."""

    layer: str
    vertices: List[Tuple[float, float, float]]  # inches
    triangles: List[Tuple[int, int, int]]       # indices into vertices
    boundary_edges: List[Tuple[int, int]]       # directed outer/hole boundary half-edges
    normal: np.ndarray
    max_planarity_err_in: float
    worst_planarity_pt_in: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    face_index: int = 0                         # 0-based index among all extracted polyfaces

    @property
    def is_audience(self) -> bool:
        return self.layer.upper().startswith("AUDIENCE")


def _empty_defects() -> Dict[str, List[Dict[str, Any]]]:
    return {
        "non_planar": [],
        "overlaps": [],
        "open_edges": [],
        "flipped_edges": [],
        "non_manifold_edges": [],
    }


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
    overlapping_faces: int
    open_edges: int
    resting_contact_edges: int
    non_manifold_edges: int
    flipped_edges: int
    inverted_shell: bool
    volume_ft3: Optional[float]
    volume_note: str
    outdoor: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    volume_status: str = "unreliable"  # "exact" | "approximate" | "unreliable" | "na"
    defects: Dict[str, List[Dict[str, Any]]] = field(default_factory=_empty_defects)

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0


def _extract_polyface(entity) -> Optional[ExtractedFace]:
    """Extract vertices, triangles, true boundary half-edges, normal, and planarity."""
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

    arr = np.asarray(verts, dtype=float)
    triangles: List[Tuple[int, int, int]] = []

    for rec in face_records:
        nonzero = [idx for idx in rec if idx != 0]
        if len(nonzero) < 3:
            continue
        abs_idx = [abs(idx) - 1 for idx in nonzero]
        if any(i < 0 or i >= len(verts) for i in abs_idx):
            continue

        if len(abs_idx) == 3:
            triangles.append((abs_idx[0], abs_idx[1], abs_idx[2]))
        elif len(abs_idx) == 4:
            # Handle both convex and concave quads cleanly
            q_pts = [verts[i] for i in abs_idx]
            try:
                qn = _newell_normal(q_pts)
                u, v = _plane_basis(qn)
                q_orig = np.asarray(q_pts, dtype=float).mean(axis=0)
                q_2d = [(float((np.array(p) - q_orig) @ u), float((np.array(p) - q_orig) @ v)) for p in q_pts]
                if _is_convex_ccw_2d(q_2d):
                    triangles.append((abs_idx[0], abs_idx[1], abs_idx[2]))
                    triangles.append((abs_idx[0], abs_idx[2], abs_idx[3]))
                else:
                    if _signed_area_2d(q_2d) < 0:
                        q_2d.reverse()
                        abs_idx.reverse()
                    for t0, t1, t2 in triangulate_polygon_2d(q_2d):
                        triangles.append((abs_idx[t0], abs_idx[t1], abs_idx[t2]))
            except Exception:
                triangles.append((abs_idx[0], abs_idx[1], abs_idx[2]))
                triangles.append((abs_idx[0], abs_idx[2], abs_idx[3]))

    if not triangles:
        return None

    # Compute area-weighted normal
    normal_sum = np.zeros(3, dtype=float)
    for i0, i1, i2 in triangles:
        normal_sum += np.cross(arr[i1] - arr[i0], arr[i2] - arr[i0])
    n_len = float(np.linalg.norm(normal_sum))
    if n_len < 1e-10:
        return None
    normal = normal_sum / n_len

    # Derive true boundary half-edges directly from triangle topology (edges whose reverse is absent)
    half_edge_counts: Counter = Counter()
    for i0, i1, i2 in triangles:
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            if a != b:
                half_edge_counts[(a, b)] += 1

    boundary_edges: List[Tuple[int, int]] = []
    for (a, b), cnt in half_edge_counts.items():
        rev_cnt = half_edge_counts.get((b, a), 0)
        for _ in range(max(0, cnt - rev_cnt)):
            boundary_edges.append((a, b))

    centroid = arr.mean(axis=0)
    devs = np.abs((arr - centroid) @ normal)
    worst_idx = int(np.argmax(devs))
    max_dev = float(devs[worst_idx])
    worst_pt = (float(arr[worst_idx, 0]), float(arr[worst_idx, 1]), float(arr[worst_idx, 2]))

    return ExtractedFace(
        layer=layer,
        vertices=verts,
        triangles=triangles,
        boundary_edges=boundary_edges,
        normal=normal,
        max_planarity_err_in=max_dev,
        worst_planarity_pt_in=worst_pt,
    )


class _VertexClusterer:
    """Tolerance-based 3D vertex clustering via 27-neighbor spatial hash (no grid aliasing)."""

    def __init__(self, tol: float = 0.05) -> None:
        self.tol = float(tol)
        self.cell_size = max(self.tol * 2.0, 0.05)
        self.grid: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
        self.coords: List[np.ndarray] = []

    def get_id(self, pt: Tuple[float, float, float]) -> int:
        v = np.array(pt, dtype=float)
        cx = int(math.floor(v[0] / self.cell_size))
        cy = int(math.floor(v[1] / self.cell_size))
        cz = int(math.floor(v[2] / self.cell_size))

        best_id = -1
        best_d = self.tol
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for cid in self.grid.get((cx + dx, cy + dy, cz + dz), ()):
                        d = float(np.linalg.norm(v - self.coords[cid]))
                        if d <= best_d:
                            best_d = d
                            best_id = cid
        if best_id >= 0:
            return best_id

        new_id = len(self.coords)
        self.coords.append(v)
        self.grid[(cx, cy, cz)].append(new_id)
        return new_id


@dataclass
class _FaceCache:
    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    normal: np.ndarray
    poly: object
    poly_buf: object


def _build_face_cache(face: ExtractedFace, buf_tol: float = 0.02) -> Optional[_FaceCache]:
    arr = np.asarray(face.vertices, dtype=float)
    origin = arr.mean(axis=0)
    n = face.normal
    u, v = _plane_basis(n)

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
    poly = unary_union(tris_2d)
    return _FaceCache(origin=origin, u=u, v=v, normal=n, poly=poly, poly_buf=poly.buffer(buf_tol))


def _edge_rests_on_face(
    p0: np.ndarray,
    p1: np.ndarray,
    edge_face_normal: np.ndarray,
    fc: _FaceCache,
    plane_tol: float = 0.05,
) -> bool:
    """Return True if segment (p0, p1) rests cleanly on a non-coplanar supporting face."""
    # Never let coplanar overlapping faces mask each other's open edges
    if abs(float(np.dot(edge_face_normal, fc.normal))) >= 0.99:
        return False
    if abs(float((p0 - fc.origin) @ fc.normal)) > plane_tol:
        return False
    if abs(float((p1 - fc.origin) @ fc.normal)) > plane_tol:
        return False
    d0 = p0 - fc.origin
    d1 = p1 - fc.origin
    seg = LineString([(float(d0 @ fc.u), float(d0 @ fc.v)), (float(d1 @ fc.u), float(d1 @ fc.v))])
    return bool(fc.poly_buf.covers(seg))


def _detect_coplanar_overlaps(
    structural: Sequence[ExtractedFace],
    caches: Sequence[Optional[_FaceCache]],
    plane_tol_in: float = 0.1,
    area_tol_in2: float = 0.05,
) -> List[Tuple[int, int, float, List[float]]]:
    """Return list of (face_i, face_j, overlap_area_in2, point_ft) for coplanar overlapping structural faces."""
    overlaps: List[Tuple[int, int, float, List[float]]] = []
    n = len(structural)
    for i in range(n):
        fi = structural[i]
        ci = caches[i]
        if ci is None:
            continue
        for j in range(i + 1, n):
            fj = structural[j]
            cj = caches[j]
            if cj is None:
                continue
            if abs(float(np.dot(fi.normal, fj.normal))) < 0.999:
                continue
            if abs(float(np.dot(cj.origin - ci.origin, ci.normal))) > plane_tol_in:
                continue
            # Project face j triangles into face i's (u, v) frame
            arr_j = np.asarray(fj.vertices, dtype=float)
            tris_j = []
            for a, b, c in fj.triangles:
                pts2 = [
                    (float((arr_j[idx] - ci.origin) @ ci.u), float((arr_j[idx] - ci.origin) @ ci.v))
                    for idx in (a, b, c)
                ]
                p = Polygon(pts2)
                if p.is_valid and p.area > 1e-6:
                    tris_j.append(p)
            if not tris_j:
                continue
            poly_j_in_i = unary_union(tris_j)
            inter = ci.poly.intersection(poly_j_in_i)
            if inter.area > area_tol_in2:
                # representative_point() stays strictly inside concave/disconnected overlaps
                rp = inter.representative_point()
                pt_in = ci.origin + float(rp.x) * ci.u + float(rp.y) * ci.v
                overlaps.append((i, j, float(inter.area), _pt_in_to_ft(pt_in)))
    return overlaps


def _pt_in_to_ft(pt: Sequence[float]) -> List[float]:
    return [float(pt[0] / 12.0), float(pt[1] / 12.0), float(pt[2] / 12.0)]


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
            dxf_path, tmp_ctx = convert_dwg_to_temp_dxf(src)
        else:
            dxf_path = src

        doc = ezdxf.readfile(str(dxf_path))
        msp = doc.modelspace()

        units_code = int(doc.header.get("$INSUNITS", 0))
        units_ok = units_code == 1

        three_d_face_count = 0
        unmerged_other = Counter()
        faces: List[ExtractedFace] = []
        for ent in msp:
            dxftype = ent.dxftype()
            if dxftype == "3DFACE":
                three_d_face_count += 1
            elif dxftype == "POLYLINE" and ent.is_poly_face_mesh:
                ef = _extract_polyface(ent)
                if ef is not None:
                    ef.face_index = len(faces)
                    faces.append(ef)
            elif dxftype in ("MESH", "INSERT", "3DSOLID", "SURFACE", "BODY"):
                unmerged_other[dxftype] += 1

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
        if unmerged_other:
            summary = ", ".join(f"{cnt} {et}" for et, cnt in sorted(unmerged_other.items()))
            warnings.append(f"Modelspace contains unmerged non-polyface entities: {summary}.")
        if not structural:
            errors.append("No structural POLYLINE polyface surfaces found in modelspace.")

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

        defects = _empty_defects()

        for f in faces:
            if f.max_planarity_err_in > 0.05:
                defects["non_planar"].append(
                    {
                        "face_index": int(f.face_index),
                        "layer": f.layer,
                        "max_err_in": float(f.max_planarity_err_in),
                        "worst_vertex_ft": _pt_in_to_ft(f.worst_planarity_pt_in),
                    }
                )
        non_planar = len(defects["non_planar"])
        if non_planar > 0:
            errors.append(f"{non_planar} face(s) exceed 0.05 in planarity tolerance.")

        # Precompute 2D face caches once
        face_caches = [_build_face_cache(f) for f in structural]

        # Coplanar overlap detection between structural faces
        overlaps = _detect_coplanar_overlaps(structural, face_caches)
        for i, j, area_in2, pt_ft in overlaps:
            defects["overlaps"].append(
                {
                    "face_indices": [int(structural[i].face_index), int(structural[j].face_index)],
                    "layers": [structural[i].layer, structural[j].layer],
                    "area_ft2": float(area_in2 / 144.0),
                    "point_ft": pt_ft,
                }
            )
        if overlaps:
            errors.append(
                f"{len(overlaps)} coplanar overlapping structural face pair(s) found "
                "(use face_with_insets or prism skip_sides)."
            )

        # Edge connectivity & normal consistency via tolerance-based vertex clustering
        clusterer = _VertexClusterer(tol=0.05)
        edge_map: Dict[
            Tuple[int, int],
            List[Tuple[int, int, int, np.ndarray, np.ndarray]],
        ] = defaultdict(list)

        for f_idx, f in enumerate(structural):
            for i0, i1 in f.boundary_edges:
                p0 = np.asarray(f.vertices[i0], dtype=float)
                p1 = np.asarray(f.vertices[i1], dtype=float)
                va = clusterer.get_id(f.vertices[i0])
                vb = clusterer.get_id(f.vertices[i1])
                if va == vb:
                    continue
                key = (va, vb) if va < vb else (vb, va)
                edge_map[key].append((f_idx, va, vb, p0, p1))

        open_edges = 0
        resting_contact_edges = 0
        non_manifold_edges = 0
        flipped_edges = 0

        for key, uses in edge_map.items():
            if len(uses) == 1:
                f_idx, _, _, p0, p1 = uses[0]
                rests = False
                for other_idx, fc in enumerate(face_caches):
                    if other_idx == f_idx or fc is None:
                        continue
                    if _edge_rests_on_face(p0, p1, structural[f_idx].normal, fc):
                        rests = True
                        break
                if rests:
                    resting_contact_edges += 1
                else:
                    open_edges += 1
                    if not outdoor:
                        defects["open_edges"].append(
                            {
                                "face_index": int(structural[f_idx].face_index),
                                "layer": structural[f_idx].layer,
                                "p0_ft": _pt_in_to_ft(p0),
                                "p1_ft": _pt_in_to_ft(p1),
                                "length_ft": float(np.linalg.norm(p1 - p0) / 12.0),
                            }
                        )
            elif len(uses) == 2:
                (f0, va0, vb0, p0, p1), (f1, va1, vb1, _, _) = uses
                if va0 == va1 and vb0 == vb1:
                    flipped_edges += 1
                    defects["flipped_edges"].append(
                        {
                            "face_indices": [int(structural[f0].face_index), int(structural[f1].face_index)],
                            "layers": [structural[f0].layer, structural[f1].layer],
                            "p0_ft": _pt_in_to_ft(p0),
                            "p1_ft": _pt_in_to_ft(p1),
                            "length_ft": float(np.linalg.norm(p1 - p0) / 12.0),
                        }
                    )
            else:
                non_manifold_edges += 1
                p0, p1 = uses[0][3], uses[0][4]
                defects["non_manifold_edges"].append(
                    {
                        "face_indices": [int(structural[u[0]].face_index) for u in uses],
                        "layers": [structural[u[0]].layer for u in uses],
                        "face_count": len(uses),
                        "p0_ft": _pt_in_to_ft(p0),
                        "p1_ft": _pt_in_to_ft(p1),
                        "length_ft": float(np.linalg.norm(p1 - p0) / 12.0),
                    }
                )

        if open_edges > 0 and not outdoor:
            errors.append(
                f"{open_edges} open (unmatched) edge(s) found. "
                "Indoor EASE models must be closed (use --outdoor for open-air venues)."
            )
        if non_manifold_edges > 0:
            errors.append(
                f"{non_manifold_edges} non-manifold edge(s) shared by 3 or more faces."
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

        enclosed_vol_ft3 = -raw_vol_in3 / (12.0 ** 3)
        inverted_shell = False

        if structural and not outdoor and flipped_edges == 0 and open_edges == 0 and non_manifold_edges == 0:
            if enclosed_vol_ft3 < 0:
                inverted_shell = True
                errors.append(
                    "All shell normals point OUTWARD instead of INTO the room "
                    f"(signed volume {enclosed_vol_ft3:,.0f} ft^3)."
                )

        if outdoor:
            vol_out: Optional[float] = None
            vol_status = "na"
            vol_note = "N/A (outdoor open venue)"
        elif not structural:
            vol_out = None
            vol_status = "unreliable"
            vol_note = "UNRELIABLE — no structural faces"
        elif flipped_edges > 0 or inverted_shell:
            vol_out = abs(enclosed_vol_ft3)
            vol_status = "unreliable"
            vol_note = "UNRELIABLE — fix flipped/inverted face normals first"
        elif open_edges > 0 or non_manifold_edges > 0:
            vol_out = abs(enclosed_vol_ft3)
            vol_status = "unreliable"
            vol_note = "UNRELIABLE — model has open or non-manifold edges"
        elif overlaps:
            vol_out = abs(enclosed_vol_ft3)
            vol_status = "unreliable"
            vol_note = "UNRELIABLE — model has overlapping coplanar faces"
        elif resting_contact_edges > 0:
            vol_out = enclosed_vol_ft3
            vol_status = "approximate"
            vol_note = "approximate (interior objects rest on surfaces)"
        else:
            vol_out = enclosed_vol_ft3
            vol_status = "exact"
            vol_note = "exact (closed manifold)"

        if preview_path is not None and faces:
            render_preview(faces, Path(preview_path), title=src.name, defects=defects)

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
            overlapping_faces=len(overlaps),
            open_edges=open_edges,
            resting_contact_edges=resting_contact_edges,
            non_manifold_edges=non_manifold_edges,
            flipped_edges=flipped_edges,
            inverted_shell=inverted_shell,
            volume_ft3=vol_out,
            volume_note=vol_note,
            outdoor=outdoor,
            errors=errors,
            warnings=warnings,
            volume_status=vol_status,
            defects=defects,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def diff_models(baseline: QAReport, current: QAReport) -> Dict[str, Any]:
    """Compare two QAReports (baseline revision vs. current revision)."""
    all_layers = sorted(set(baseline.layer_counts) | set(current.layer_counts))
    layer_count_deltas: Dict[str, Dict[str, int]] = {}
    added_layers: List[str] = []
    removed_layers: List[str] = []
    changed_count_layers: List[str] = []
    unchanged_count_layers: List[str] = []

    for lyr in all_layers:
        b_cnt = int(baseline.layer_counts.get(lyr, 0))
        c_cnt = int(current.layer_counts.get(lyr, 0))
        delta = c_cnt - b_cnt
        layer_count_deltas[lyr] = {"baseline": b_cnt, "current": c_cnt, "delta": delta}
        if b_cnt == 0 and c_cnt > 0:
            added_layers.append(lyr)
        elif b_cnt > 0 and c_cnt == 0:
            removed_layers.append(lyr)
        elif delta != 0:
            changed_count_layers.append(lyr)
        else:
            unchanged_count_layers.append(lyr)

    dims_valid = (
        baseline.units_ok
        and current.units_ok
        and baseline.face_count > 0
        and current.face_count > 0
    )
    bbox_deltas_ft: Optional[Dict[str, float]] = None
    if dims_valid:
        bbox_deltas_ft = {
            "x_min": round(float(current.bbox_ft["x"][0] - baseline.bbox_ft["x"][0]), 3),
            "x_max": round(float(current.bbox_ft["x"][1] - baseline.bbox_ft["x"][1]), 3),
            "y_min": round(float(current.bbox_ft["y"][0] - baseline.bbox_ft["y"][0]), 3),
            "y_max": round(float(current.bbox_ft["y"][1] - baseline.bbox_ft["y"][1]), 3),
            "z_min": round(float(current.bbox_ft["z"][0] - baseline.bbox_ft["z"][0]), 3),
            "z_max": round(float(current.bbox_ft["z"][1] - baseline.bbox_ft["z"][1]), 3),
        }

    vol_delta_ft3: Optional[float] = None
    vol_delta_pct: Optional[float] = None
    if (
        baseline.units_ok
        and current.units_ok
        and baseline.volume_status == "exact"
        and current.volume_status == "exact"
        and baseline.volume_ft3 is not None
        and current.volume_ft3 is not None
    ):
        vol_delta_ft3 = round(float(current.volume_ft3 - baseline.volume_ft3), 1)
        if abs(baseline.volume_ft3) > 1e-6:
            vol_delta_pct = round(float((current.volume_ft3 - baseline.volume_ft3) / baseline.volume_ft3 * 100.0), 2)
        vol_diff_note = "exact"
    elif not (baseline.units_ok and current.units_ok):
        vol_diff_note = "suppressed (invalid units on one or both models)"
    elif baseline.volume_status == "na" or current.volume_status == "na":
        vol_diff_note = "N/A (outdoor)"
    elif "unreliable" in (baseline.volume_status, current.volume_status):
        vol_diff_note = "suppressed (unreliable volume on one or both models)"
    else:
        vol_diff_note = "suppressed (approximate volume — interior objects rest on surfaces)"

    b_status = "PASS" if baseline.passed else "FAIL"
    c_status = "PASS" if current.passed else "FAIL"

    return {
        "baseline_path": baseline.path,
        "current_path": current.path,
        "status_transition": f"{b_status} -> {c_status}",
        "face_count_delta": int(current.face_count - baseline.face_count),
        "structural_face_count_delta": int(current.structural_face_count - baseline.structural_face_count),
        "audience_face_count_delta": int(current.audience_face_count - baseline.audience_face_count),
        "added_layers": added_layers,
        "removed_layers": removed_layers,
        "changed_count_layers": changed_count_layers,
        "unchanged_count_layers": unchanged_count_layers,
        "layer_count_deltas": layer_count_deltas,
        "bbox_deltas_ft": bbox_deltas_ft,
        "volume_delta_ft3": vol_delta_ft3,
        "volume_delta_pct": vol_delta_pct,
        "volume_diff_note": vol_diff_note,
    }


def _plot_defect_edges(
    ax_plan,
    ax_front,
    ax_side,
    ax_3d,
    edges: Sequence[Dict[str, Any]],
    *,
    color: str,
    linestyle: str,
    marker: str,
    label: str,
    legend_handles: Dict[str, Any],
    zorder: int = 100,
) -> None:
    """Draw highlighted defect edges on all 4 views, marking point-collapsed projections."""
    if not edges:
        return
    legend_handles[label] = plt.Line2D(
        [0],
        [0],
        color=color,
        linewidth=2.4,
        linestyle=linestyle,
        marker=marker,
        markersize=4.5,
    )
    for e in edges:
        a = e["p0_ft"]
        b = e["p1_ft"]
        for ax, u0, u1, v0, v1 in (
            (ax_plan, a[0], b[0], a[1], b[1]),
            (ax_front, a[0], b[0], a[2], b[2]),
            (ax_side, a[1], b[1], a[2], b[2]),
        ):
            if math.hypot(u1 - u0, v1 - v0) < 1e-3:
                ax.plot([u0], [v0], color=color, marker=marker, markersize=5.5, linestyle="None", zorder=zorder)
            else:
                ax.plot(
                    [u0, u1],
                    [v0, v1],
                    color=color,
                    linewidth=2.4,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=3.5,
                    zorder=zorder,
                )
        ax_3d.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            [a[2], b[2]],
            color=color,
            linewidth=2.2,
            linestyle=linestyle,
            zorder=zorder,
        )


def render_preview(
    faces: Sequence[ExtractedFace],
    out_path: Path,
    title: str = "",
    *,
    defects: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Path:
    """Render a 4-view PNG preview (Plan, Front Elevation, Side Section, 3D Isometric)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14, 10), dpi=140)
    fig.suptitle(f"EASE Room Model Preview — {title}", fontsize=13, fontweight="bold")

    ax_plan = fig.add_subplot(2, 2, 1)
    ax_front = fig.add_subplot(2, 2, 2)
    ax_side = fig.add_subplot(2, 2, 3)
    ax_3d = fig.add_subplot(2, 2, 4, projection="3d")

    legend_handles: Dict[str, Any] = {}

    for f in faces:
        pts_ft = np.asarray(f.vertices, dtype=float) / 12.0
        col = layer_color(f.layer)
        alpha = 0.55 if f.is_audience else (0.28 if f.layer == "CEILING" else 0.45)

        if f.layer not in legend_handles:
            legend_handles[f.layer] = plt.Rectangle((0, 0), 1, 1, facecolor=col, edgecolor="#333333", alpha=0.75)

        tris_3d = []
        for i0, i1, i2 in f.triangles:
            tri = [pts_ft[i0], pts_ft[i1], pts_ft[i2]]
            tris_3d.append(tri)
            if f.layer in ("FLOOR", "STAGE", "BALCONY") or f.is_audience:
                ax_plan.fill(
                    [p[0] for p in tri],
                    [p[1] for p in tri],
                    color=col,
                    alpha=0.35 if not f.is_audience else 0.55,
                    linewidth=0,
                )

        for i0, i1 in f.boundary_edges:
            a, b = pts_ft[i0], pts_ft[i1]
            lw = 1.2 if not f.is_audience else 1.5
            ax_plan.plot([a[0], b[0]], [a[1], b[1]], color=col, linewidth=lw)
            ax_front.plot([a[0], b[0]], [a[2], b[2]], color=col, linewidth=lw)
            ax_side.plot([a[1], b[1]], [a[2], b[2]], color=col, linewidth=lw)

        poly3d = Poly3DCollection(tris_3d, facecolors=col, edgecolors="#222222", linewidths=0.25, alpha=alpha)
        ax_3d.add_collection3d(poly3d)

    if defects:
        overlay_zorder = len(faces) + 100
        _plot_defect_edges(
            ax_plan,
            ax_front,
            ax_side,
            ax_3d,
            defects.get("open_edges", []),
            color="#FF1E00",
            linestyle="--",
            marker="o",
            label="DEFECT: OPEN EDGE",
            legend_handles=legend_handles,
            zorder=overlay_zorder,
        )
        _plot_defect_edges(
            ax_plan,
            ax_front,
            ax_side,
            ax_3d,
            list(defects.get("flipped_edges", [])) + list(defects.get("non_manifold_edges", [])),
            color="#111111",
            linestyle=":",
            marker="x",
            label="DEFECT: FLIPPED / NON-MANIFOLD",
            legend_handles=legend_handles,
            zorder=overlay_zorder + 1,
        )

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


def _fmt_pt(pt: Sequence[float]) -> str:
    return f"({pt[0]:.2f}, {pt[1]:.2f}, {pt[2]:.2f})"


def _print_defects(defects: Dict[str, List[Dict[str, Any]]], max_items: int = 10) -> None:
    specs = (
        (
            "non_planar",
            "Non-planar faces",
            lambda d: f"face #{d['face_index']} [{d['layer']}] err={d['max_err_in']:.3f} in at {_fmt_pt(d['worst_vertex_ft'])} ft",
        ),
        (
            "overlaps",
            "Coplanar overlaps",
            lambda d: f"faces #{d['face_indices'][0]}/#{d['face_indices'][1]} [{'/'.join(d['layers'])}] {d['area_ft2']:.2f} ft^2 at {_fmt_pt(d['point_ft'])} ft",
        ),
        (
            "open_edges",
            "Open edges",
            lambda d: f"[{d['layer']}] {_fmt_pt(d['p0_ft'])} -> {_fmt_pt(d['p1_ft'])} ft (len {d['length_ft']:.2f} ft)",
        ),
        (
            "flipped_edges",
            "Flipped edges",
            lambda d: f"[{'/'.join(d['layers'])}] {_fmt_pt(d['p0_ft'])} -> {_fmt_pt(d['p1_ft'])} ft (len {d['length_ft']:.2f} ft)",
        ),
        (
            "non_manifold_edges",
            "Non-manifold edges",
            lambda d: f"[{'/'.join(d['layers'])}] ({d['face_count']} faces) {_fmt_pt(d['p0_ft'])} -> {_fmt_pt(d['p1_ft'])} ft",
        ),
    )

    sections: List[Tuple[str, List[str]]] = []
    for key, title, fmt in specs:
        items = defects.get(key) or []
        if not items:
            continue
        lines = [fmt(item) for item in items[:max_items]]
        if len(items) > max_items:
            lines.append(f"... and {len(items) - max_items} more (use --json for full list)")
        sections.append((title, lines))

    if not sections:
        return

    print("Defect locations (ft):")
    for title, lines in sections:
        print(f"  {title}:")
        for ln in lines:
            print(f"    - {ln}")


def _print_diff(diff: Dict[str, Any]) -> None:
    print("=== Revision Diff ===")
    print(f"Baseline:   {diff['baseline_path']}")
    print(f"QA status:  {diff['status_transition']}")
    print(
        f"Faces:      {diff['face_count_delta']:+d} total "
        f"({diff['structural_face_count_delta']:+d} structural, {diff['audience_face_count_delta']:+d} audience)"
    )
    if diff["bbox_deltas_ft"] is not None:
        bd = diff["bbox_deltas_ft"]
        print(
            f"Extents Δ:  X [{bd['x_min']:+.2f}, {bd['x_max']:+.2f}] ft | "
            f"Y [{bd['y_min']:+.2f}, {bd['y_max']:+.2f}] ft | "
            f"Z [{bd['z_min']:+.2f}, {bd['z_max']:+.2f}] ft"
        )
    else:
        print("Extents Δ:  suppressed (empty model or invalid units)")
    if diff["volume_delta_ft3"] is not None:
        pct = f" ({diff['volume_delta_pct']:+.2f}%)" if diff["volume_delta_pct"] is not None else ""
        print(f"Volume Δ:   {diff['volume_delta_ft3']:+,.1f} ft^3{pct}")
    else:
        print(f"Volume Δ:   {diff['volume_diff_note']}")
    print("Layer counts (count-only):")
    for lyr, info in diff["layer_count_deltas"].items():
        tag = ""
        if lyr in diff["added_layers"]:
            tag = " [ADDED]"
        elif lyr in diff["removed_layers"]:
            tag = " [REMOVED]"
        elif info["delta"] == 0:
            tag = " [unchanged count]"
        print(f"  - {lyr}: {info['baseline']} -> {info['current']} ({info['delta']:+d}){tag}")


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
    print(f"Non-planar: {report.non_planar_faces} | Overlaps: {report.overlapping_faces}")
    print(
        f"Edges:      {report.open_edges} open, "
        f"{report.resting_contact_edges} resting-on-surface, "
        f"{report.non_manifold_edges} non-manifold, "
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
    _print_defects(report.defects)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate an EASE 5 room model (DXF/DWG) and render a 4-view preview.")
    parser.add_argument("model", help="Path to .dxf or .dwg room model")
    parser.add_argument("--preview", help="Output path for 4-view preview PNG (default: <model>_preview.png unless --json)")
    parser.add_argument("--no-preview", action="store_true", help="Skip rendering the preview PNG")
    parser.add_argument("--outdoor", action="store_true", help="Allow open shell (for outdoor venues/stadiums)")
    parser.add_argument("--diff", metavar="BASELINE", help="Compare against a baseline .dxf or .dwg revision")
    parser.add_argument("--json", action="store_true", help="Print QA report as JSON")
    args = parser.parse_args(argv)

    model_path = Path(args.model)
    baseline_path: Optional[Path] = None
    if args.diff:
        baseline_path = Path(args.diff)
        if not baseline_path.is_file():
            parser.error(f"--diff baseline file not found: {baseline_path}")

    if args.no_preview or (args.json and not args.preview):
        preview = None
    elif args.preview:
        preview = Path(args.preview)
    else:
        preview = model_path.with_name(model_path.stem + "_preview.png")

    report = check_model(model_path, outdoor=args.outdoor, preview_path=preview)
    diff_result: Optional[Dict[str, Any]] = None
    if baseline_path is not None:
        baseline_report = check_model(baseline_path, outdoor=args.outdoor, preview_path=None)
        diff_result = diff_models(baseline_report, report)

    if args.json:
        payload: Dict[str, Any] = {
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
            "overlapping_faces": report.overlapping_faces,
            "open_edges": report.open_edges,
            "resting_contact_edges": report.resting_contact_edges,
            "non_manifold_edges": report.non_manifold_edges,
            "flipped_edges": report.flipped_edges,
            "inverted_shell": report.inverted_shell,
            "volume_ft3": report.volume_ft3,
            "volume_status": report.volume_status,
            "volume_note": report.volume_note,
            "errors": report.errors,
            "warnings": report.warnings,
            "defects": report.defects,
        }
        if diff_result is not None:
            payload["diff"] = diff_result
        print(json.dumps(payload, indent=2))
    else:
        _print_report(report)
        if diff_result is not None:
            _print_diff(diff_result)
        if preview is not None and preview.is_file():
            print(f"Preview:    {preview}")

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
