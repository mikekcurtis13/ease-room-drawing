"""Core 3D room model builder for AFMG EASE 5 (DXF/DWG R2018).

Builds clean, acoustically relevant room models with one POLYLINE polyface
entity per flat surface, inward-pointing normals, automatic T-junction welding,
and optional DWG conversion via ODA File Converter.

Coordinate convention (EASE 5 standard):
    X = 0   Room centerline (+X house right, -X house left)
    Y = 0   Downstage edge (+Y stage / upstage, -Y house / audience)
    Z = 0   Main audience floor (+Z up)
    Units:  Input defaults to feet ("ft"); DXF/DWG is written in inches (R2018).
"""

from __future__ import annotations

import glob
import math
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple, Union

import ezdxf
import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

Point2D = Tuple[float, float]
Point3D = Tuple[float, float, float]
ZSpec = Union[float, int, Callable[[float, float], float]]

UNIT_TO_INCHES = {
    "in": 1.0,
    "inch": 1.0,
    "inches": 1.0,
    "ft": 12.0,
    "foot": 12.0,
    "feet": 12.0,
    "m": 39.37007874015748,
    "meter": 39.37007874015748,
    "meters": 39.37007874015748,
    "mm": 1.0 / 25.4,
    "cm": 1.0 / 2.54,
}

# Standard DXF AutoCAD Color Index (ACI) per surface role
LAYER_ACI_COLORS = {
    "FLOOR": 32,
    "WALLS": 7,
    "CEILING": 8,
    "STAGE": 42,
    "BALCONY": 52,
    "GLASS": 4,
    "ACOUSTIC PANEL": 3,
    "OPENING": 6,
    "FOH": 30,
    "SOFFIT": 9,
    "AUDIENCE": 1,
}


class ODANotFoundError(FileNotFoundError):
    """Raised when ODA File Converter cannot be located."""


@dataclass
class Face:
    """A single planar surface (outer ring + optional coplanar interior holes)."""

    outer: List[Point3D]
    layer: str
    holes: List[List[Point3D]] = field(default_factory=list)

    @property
    def is_audience(self) -> bool:
        return self.layer.upper().startswith("AUDIENCE")


def _clean_ring_3d(pts: Sequence[Point3D], tol: float = 1e-6) -> List[Point3D]:
    """Remove consecutive duplicate points and closing repeat."""
    cleaned: List[Point3D] = []
    for p in pts:
        pt = (float(p[0]), float(p[1]), float(p[2]))
        if not cleaned or _dist3(cleaned[-1], pt) > tol:
            cleaned.append(pt)
    if len(cleaned) > 1 and _dist3(cleaned[0], cleaned[-1]) <= tol:
        cleaned.pop()
    return cleaned


def _dist3(a: Point3D, b: Point3D) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _signed_area_2d(pts: Sequence[Point2D]) -> float:
    """Return signed area of a 2D polygon (>0 CCW, <0 CW)."""
    n = len(pts)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    return 0.5 * area


def _newell_normal(pts: Sequence[Point3D]) -> np.ndarray:
    """Compute unit normal of a 3D polygon using Newell's method."""
    arr = np.asarray(pts, dtype=float)
    n = len(arr)
    if n < 3:
        raise ValueError("A face requires at least 3 vertices.")
    nxt = np.roll(arr, -1, axis=0)
    normal = np.array(
        [
            np.sum((arr[:, 1] - nxt[:, 1]) * (arr[:, 2] + nxt[:, 2])),
            np.sum((arr[:, 2] - nxt[:, 2]) * (arr[:, 0] + nxt[:, 0])),
            np.sum((arr[:, 0] - nxt[:, 0]) * (arr[:, 1] + nxt[:, 1])),
        ],
        dtype=float,
    )
    norm = np.linalg.norm(normal)
    if norm < 1e-10:
        raise ValueError(f"Degenerate (zero-area) polygon: {pts[:4]}")
    return normal / norm


def _plane_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build orthonormal (u, v) basis perpendicular to unit normal."""
    n = normal / np.linalg.norm(normal)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, n)
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    v = v / np.linalg.norm(v)
    return u, v


def _check_planarity(pts: Sequence[Point3D], tol_in: float = 0.05) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return (origin, unit_normal, max_deviation_in); raise if non-planar."""
    arr = np.asarray(pts, dtype=float)
    origin = arr.mean(axis=0)
    normal = _newell_normal(pts)
    deviations = np.abs((arr - origin) @ normal)
    max_dev = float(deviations.max())
    if max_dev > tol_in:
        raise ValueError(
            f"Face is non-planar (max deviation {max_dev:.4f} in > {tol_in} in). "
            "Split curved or warped surfaces into flat facets."
        )
    return origin, normal, max_dev


def _point_in_triangle_2d(
    p: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
    eps: float = 1e-9,
) -> bool:
    """Return True if 2D point p lies inside or on triangle (a, b, c) (CCW)."""
    def cross(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])

    c1 = cross(a, b, p)
    c2 = cross(b, c, p)
    c3 = cross(c, a, p)
    return c1 >= -eps and c2 >= -eps and c3 >= -eps


def _bridge_holes(
    outer: List[Tuple[float, float]],
    holes: List[List[Tuple[float, float]]],
) -> Tuple[List[Tuple[float, float]], List[int]]:
    """Merge holes into an outer CCW polygon using mutually visible bridge edges.

    Returns (combined_2d_coords, original_vertex_index_per_combined_vertex) where
    original indices map into the concatenated vertex list:
        outer (0..len(outer)-1), hole0 (...), hole1 (...), ...
    """
    poly: List[Tuple[float, float]] = list(outer)
    idxs: List[int] = list(range(len(outer)))

    if not holes:
        return poly, idxs

    # Compute starting global index for each hole
    hole_entries = []
    offset = len(outer)
    for h in holes:
        # Ensure hole is CW in 2D
        h_pts = list(h)
        h_idx = list(range(offset, offset + len(h_pts)))
        if _signed_area_2d(h_pts) > 0:
            h_pts.reverse()
            h_idx.reverse()
        max_i = max(range(len(h_pts)), key=lambda i: h_pts[i][0])
        hole_entries.append((h_pts[max_i][0], h_pts, h_idx, max_i))
        offset += len(h_pts)

    # Process holes from rightmost vertex to leftmost
    hole_entries.sort(key=lambda item: item[0], reverse=True)

    for _, h_pts, h_idx, m_idx in hole_entries:
        m_pt = h_pts[m_idx]
        # Find nearest visible vertex on current outer polygon with x >= m_pt.x
        best_o = _find_bridge_vertex(poly, m_pt)

        # Rotate hole so it starts at m_idx
        h_pts_rot = h_pts[m_idx:] + h_pts[:m_idx]
        h_idx_rot = h_idx[m_idx:] + h_idx[:m_idx]

        # Splice hole into outer polygon at best_o
        poly = (
            poly[: best_o + 1]
            + h_pts_rot
            + [h_pts_rot[0], poly[best_o]]
            + poly[best_o + 1 :]
        )
        idxs = (
            idxs[: best_o + 1]
            + h_idx_rot
            + [h_idx_rot[0], idxs[best_o]]
            + idxs[best_o + 1 :]
        )

    return poly, idxs


def _segments_intersect_proper(
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
    d: Tuple[float, float],
    eps: float = 1e-9,
) -> bool:
    """Return True if segments ab and cd intersect strictly inside both segments."""
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    return (o1 * o2 < -eps) and (o3 * o4 < -eps)


def _find_bridge_vertex(poly: List[Tuple[float, float]], m_pt: Tuple[float, float]) -> int:
    """Find a vertex index on `poly` mutually visible from hole vertex `m_pt`."""
    n = len(poly)
    # Candidate vertices sorted by distance to m_pt (preferring x >= m_pt[0])
    candidates = sorted(
        range(n),
        key=lambda i: (
            0 if poly[i][0] >= m_pt[0] - 1e-9 else 1,
            (poly[i][0] - m_pt[0]) ** 2 + (poly[i][1] - m_pt[1]) ** 2,
        ),
    )
    for idx in candidates:
        target = poly[idx]
        blocked = False
        for i in range(n):
            j = (i + 1) % n
            if i == idx or j == idx:
                continue
            if _segments_intersect_proper(m_pt, target, poly[i], poly[j]):
                blocked = True
                break
        if not blocked:
            return idx
    return candidates[0]


def _ear_clip_triangulate(
    pts_2d: List[Tuple[float, float]],
    orig_indices: List[int],
) -> List[Tuple[int, int, int]]:
    """Ear-clipping triangulation of a simple (possibly bridge-merged) CCW 2D polygon.

    Returns list of triangles as triples of original vertex indices.
    """
    n = len(pts_2d)
    if n < 3:
        return []
    if n == 3:
        return [(orig_indices[0], orig_indices[1], orig_indices[2])]

    # Work on index list into pts_2d
    verts = list(range(n))
    triangles: List[Tuple[int, int, int]] = []
    max_iters = n * n * 2
    iters = 0

    while len(verts) > 3 and iters < max_iters:
        iters += 1
        ear_found = False
        m = len(verts)
        for i in range(m):
            prev_v = verts[(i - 1) % m]
            curr_v = verts[i]
            next_v = verts[(i + 1) % m]

            a = pts_2d[prev_v]
            b = pts_2d[curr_v]
            c = pts_2d[next_v]

            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-10:
                continue  # reflex or collinear

            # Ensure no other vertex lies inside triangle (a, b, c)
            contains_other = False
            for j in range(m):
                test_v = verts[j]
                if test_v in (prev_v, curr_v, next_v):
                    continue
                p = pts_2d[test_v]
                # Skip duplicate bridge vertices at same coordinates as triangle corners
                if (
                    (p[0] - a[0]) ** 2 + (p[1] - a[1]) ** 2 < 1e-12
                    or (p[0] - b[0]) ** 2 + (p[1] - b[1]) ** 2 < 1e-12
                    or (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 < 1e-12
                ):
                    continue
                if _point_in_triangle_2d(p, a, b, c):
                    contains_other = True
                    break

            if not contains_other:
                t = (orig_indices[prev_v], orig_indices[curr_v], orig_indices[next_v])
                if len({t[0], t[1], t[2]}) == 3:
                    triangles.append(t)
                verts.pop(i)
                ear_found = True
                break

        if not ear_found:
            # Fallback: remove any collinear/zero-area vertex to make progress
            removed = False
            for i in range(m):
                a = pts_2d[verts[(i - 1) % m]]
                b = pts_2d[verts[i]]
                c = pts_2d[verts[(i + 1) % m]]
                cross = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
                if cross <= 1e-8:
                    verts.pop(i)
                    removed = True
                    break
            if not removed:
                # Last resort: clip the sharpest convex corner
                best_i = 0
                best_cross = -1.0
                for i in range(m):
                    a = pts_2d[verts[(i - 1) % m]]
                    b = pts_2d[verts[i]]
                    c = pts_2d[verts[(i + 1) % m]]
                    cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
                    if cross > best_cross:
                        best_cross = cross
                        best_i = i
                prev_v = verts[(best_i - 1) % m]
                curr_v = verts[best_i]
                next_v = verts[(best_i + 1) % m]
                t = (orig_indices[prev_v], orig_indices[curr_v], orig_indices[next_v])
                if len({t[0], t[1], t[2]}) == 3:
                    triangles.append(t)
                verts.pop(best_i)

    if len(verts) == 3:
        t = (orig_indices[verts[0]], orig_indices[verts[1]], orig_indices[verts[2]])
        if len({t[0], t[1], t[2]}) == 3:
            triangles.append(t)

    return triangles


def _write_face_as_polyface(msp, face: Face) -> None:
    """Write a single Face as ONE DXF POLYLINE polyface entity.

    - 3 or 4 vertices with no holes: single polyface record, all edges visible.
    - >4 vertices or holes: triangulated inside ONE polyface entity with
      internal edges marked invisible (negative DXF vertex indices) and
      true boundary edges marked visible (positive indices).
    """
    pf = msp.add_polyface(dxfattribs={"layer": face.layer})
    outer = face.outer
    holes = face.holes

    if not holes and len(outer) in (3, 4):
        pf.append_face(outer, dxfattribs={"layer": face.layer})
        return

    # Project outer + holes to local 2D plane for triangulation
    origin, normal, _ = _check_planarity(outer, tol_in=0.25)
    u, v = _plane_basis(normal)

    def to_2d(p: Point3D) -> Tuple[float, float]:
        d = np.array(p, dtype=float) - origin
        return (float(d @ u), float(d @ v))

    all_pts_3d: List[Point3D] = list(outer)
    outer_2d = [to_2d(p) for p in outer]
    holes_2d: List[List[Tuple[float, float]]] = []
    for h in holes:
        all_pts_3d.extend(h)
        holes_2d.append([to_2d(p) for p in h])

    # Collect boundary directed edges (as unordered pairs of global vertex indices)
    boundary_edges = set()
    n_out = len(outer)
    for i in range(n_out):
        a, b = i, (i + 1) % n_out
        boundary_edges.add((min(a, b), max(a, b)))
    offset = n_out
    for h in holes:
        nh = len(h)
        for i in range(nh):
            a, b = offset + i, offset + (i + 1) % nh
            boundary_edges.add((min(a, b), max(a, b)))
        offset += nh

    # Ensure outer_2d is CCW for ear-clipping (keep track if reversed)
    reversed_outer = False
    if _signed_area_2d(outer_2d) < 0:
        # Should not happen since (u, v, normal) is right-handed and normal comes from outer
        reversed_outer = True
        outer_2d = list(reversed(outer_2d))

    merged_2d, merged_idx = _bridge_holes(outer_2d, holes_2d)
    if reversed_outer:
        # Remap outer indices back
        merged_idx = [
            (n_out - 1 - idx) if idx < n_out else idx for idx in merged_idx
        ]

    tris = _ear_clip_triangulate(merged_2d, merged_idx)
    if not tris:
        return

    # Add all vertices once to the polyface, then emit face records with edge visibility
    # ezdxf polyface vertex indices are 1-based; negative index hides the edge starting at that vertex.
    pf_verts = []
    vertex_flags = (
        ezdxf.const.VTX_3D_POLYFACE_MESH_VERTEX | ezdxf.const.VTX_3D_POLYGON_MESH_VERTEX
    )
    face_record_flags = ezdxf.const.VTX_3D_POLYFACE_MESH_VERTEX

    for pt in all_pts_3d:
        vtx = pf.append_vertex(
            pt,
            dxfattribs={
                "layer": face.layer,
                "flags": vertex_flags,
            },
        )
        pf_verts.append(vtx)

    for i0, i1, i2 in tris:
        # Verify triangle winding matches face normal
        p0 = np.array(all_pts_3d[i0])
        p1 = np.array(all_pts_3d[i1])
        p2 = np.array(all_pts_3d[i2])
        tri_n = np.cross(p1 - p0, p2 - p0)
        if np.linalg.norm(tri_n) < 1e-10:
            continue
        if float(tri_n @ normal) < 0:
            i1, i2 = i2, i1

        e01 = (min(i0, i1), max(i0, i1))
        e12 = (min(i1, i2), max(i1, i2))
        e20 = (min(i2, i0), max(i2, i0))

        # 1-based DXF polyface indices; negative means the edge starting at this vertex is invisible
        v0 = (i0 + 1) if e01 in boundary_edges else -(i0 + 1)
        v1 = (i1 + 1) if e12 in boundary_edges else -(i1 + 1)
        v2 = (i2 + 1) if e20 in boundary_edges else -(i2 + 1)

        pf.append_vertex(
            (0.0, 0.0, 0.0),
            dxfattribs={
                "layer": face.layer,
                "vtx0": v0,
                "vtx1": v1,
                "vtx2": v2,
            },
        )
        # Polyface.append_vertex() ORs in the coordinate-vertex bit (64); clear it for face records (128 only).
        pf.vertices[-1].dxf.flags = face_record_flags


def find_oda_converter() -> Optional[Path]:
    """Locate ODA File Converter across Windows, macOS, and Linux.

    Checks `ODA_FILE_CONVERTER` environment variable first, then searches
    standard installation directories and selects the newest version.
    """
    env_path = os.environ.get("ODA_FILE_CONVERTER")
    if env_path:
        p = Path(env_path).expanduser()
        if p.is_file():
            return p

    system = platform.system()
    candidates: List[Path] = []

    if system == "Windows":
        for root in (
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        ):
            if not root:
                continue
            pattern = os.path.join(root, "ODA", "ODAFileConverter*", "ODAFileConverter.exe")
            for match in glob.glob(pattern):
                candidates.append(Path(match))
        # Sort descending so highest version number comes first
        candidates.sort(key=lambda p: p.parent.name, reverse=True)
    elif system == "Darwin":
        mac_paths = [
            Path("/Applications/ODAFileConverter.app/Contents/MacOS/ODAFileConverter"),
            Path.home() / "Applications/ODAFileConverter.app/Contents/MacOS/ODAFileConverter",
        ]
        candidates.extend(p for p in mac_paths if p.is_file())
    else:
        which = shutil.which("ODAFileConverter")
        if which:
            candidates.append(Path(which))
        for p in (Path("/usr/bin/ODAFileConverter"), Path("/usr/local/bin/ODAFileConverter")):
            if p.is_file():
                candidates.append(p)

    return candidates[0] if candidates else None


def convert_dxf_to_dwg(
    dxf_path: Union[str, Path],
    dwg_path: Union[str, Path],
    acad_version: str = "ACAD2018",
) -> Path:
    """Convert a DXF file to DWG using ODA File Converter."""
    oda = find_oda_converter()
    if oda is None:
        raise ODANotFoundError(
            "ODA File Converter not found. Install it from "
            "https://www.opendesign.com/guestfiles/oda_file_converter "
            "or set the ODA_FILE_CONVERTER environment variable to the executable path."
        )

    dxf_path = Path(dxf_path).resolve()
    dwg_path = Path(dwg_path).resolve()
    dwg_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="ease_oda_") as tmp:
        in_dir = Path(tmp) / "in"
        out_dir = Path(tmp) / "out"
        in_dir.mkdir()
        out_dir.mkdir()

        tmp_dxf = in_dir / dxf_path.name
        shutil.copy2(dxf_path, tmp_dxf)

        cmd = [
            str(oda),
            str(in_dir),
            str(out_dir),
            acad_version,
            "DWG",
            "0",  # recurse = no
            "1",  # audit = yes
            "*.dxf",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        produced = out_dir / (dxf_path.stem + ".dwg")
        if result.returncode != 0 or not produced.is_file():
            raise RuntimeError(
                f"ODA File Converter failed (exit {result.returncode}): "
                f"{result.stderr or result.stdout}"
            )
        shutil.copy2(produced, dwg_path)
    return dwg_path


class RoomModel:
    """Builder for clean AFMG EASE 5 3D room models."""

    def __init__(self, units: str = "ft", weld_tol_in: float = 0.05) -> None:
        unit_key = units.lower().strip()
        if unit_key not in UNIT_TO_INCHES:
            raise ValueError(f"Unsupported units '{units}'. Use one of: ft, in, m, cm, mm.")
        self.units = unit_key
        self.scale = UNIT_TO_INCHES[unit_key]
        self.weld_tol_in = float(weld_tol_in)
        self.faces: List[Face] = []

    def _to_in_pt(self, pt: Sequence[float]) -> Point3D:
        return (
            float(pt[0]) * self.scale,
            float(pt[1]) * self.scale,
            float(pt[2]) * self.scale,
        )

    def _eval_z(self, z_spec: ZSpec, x: float, y: float) -> float:
        return float(z_spec(x, y)) if callable(z_spec) else float(z_spec)

    def face(
        self,
        pts: Sequence[Sequence[float]],
        layer: str,
        *,
        normal: Optional[Sequence[float]] = None,
        inside_point: Optional[Sequence[float]] = None,
        ensure_planar: bool = True,
    ) -> Face:
        """Add a single flat polygon face on `layer`.

        Args:
            pts: Sequence of (x, y, z) vertices in model units.
            layer: DXF layer name (e.g. "FLOOR", "WALLS", "CEILING", "GLASS").
            normal: Optional target normal vector (dx, dy, dz) to orient winding.
            inside_point: Optional point inside the room to orient normal toward.
            ensure_planar: Validate planarity (default True).
        """
        pts_in = _clean_ring_3d([self._to_in_pt(p) for p in pts])
        if len(pts_in) < 3:
            raise ValueError(f"Face on layer '{layer}' needs at least 3 distinct vertices.")

        if ensure_planar:
            origin, cur_n, _ = _check_planarity(pts_in)
        else:
            origin = np.asarray(pts_in, dtype=float).mean(axis=0)
            cur_n = _newell_normal(pts_in)

        if normal is not None:
            target = np.asarray(normal, dtype=float)
            if float(cur_n @ target) < 0:
                pts_in.reverse()
        elif inside_point is not None:
            ip = np.asarray(self._to_in_pt(inside_point), dtype=float)
            if float(cur_n @ (ip - origin)) < 0:
                pts_in.reverse()

        f = Face(outer=pts_in, layer=layer.upper())
        self.faces.append(f)
        return f

    def face_with_insets(
        self,
        outer_pts: Sequence[Sequence[float]],
        layer: str,
        insets: Sequence[Tuple[Sequence[Sequence[float]], str]],
        *,
        normal: Optional[Sequence[float]] = None,
        inside_point: Optional[Sequence[float]] = None,
    ) -> List[Face]:
        """Add a flat host face with one or more flush coplanar insets (glass, acoustic panels).

        The inset areas are cleanly subtracted from the host face so there is
        no overlapping geometry, and each inset is emitted on its own layer with
        the exact same normal direction.
        """
        outer_in = _clean_ring_3d([self._to_in_pt(p) for p in outer_pts])
        origin, cur_n, _ = _check_planarity(outer_in)

        if normal is not None:
            if float(cur_n @ np.asarray(normal, dtype=float)) < 0:
                outer_in.reverse()
                cur_n = -cur_n
        elif inside_point is not None:
            ip = np.asarray(self._to_in_pt(inside_point), dtype=float)
            if float(cur_n @ (ip - origin)) < 0:
                outer_in.reverse()
                cur_n = -cur_n

        u, v = _plane_basis(cur_n)

        def to_2d(pt_in: Point3D) -> Tuple[float, float]:
            d = np.array(pt_in, dtype=float) - origin
            return (float(d @ u), float(d @ v))

        def to_3d(pt_2d: Tuple[float, float]) -> Point3D:
            p = origin + pt_2d[0] * u + pt_2d[1] * v
            return (float(p[0]), float(p[1]), float(p[2]))

        outer_poly = Polygon([to_2d(p) for p in outer_in])
        if not outer_poly.is_valid:
            outer_poly = outer_poly.buffer(0)

        inset_polys = []
        created: List[Face] = []
        for inset_pts, inset_layer in insets:
            in_pts_3d = _clean_ring_3d([self._to_in_pt(p) for p in inset_pts])
            # Verify coplanarity with host face
            for p in in_pts_3d:
                dev = abs(float((np.array(p) - origin) @ cur_n))
                if dev > 0.1:
                    raise ValueError(
                        f"Inset on layer '{inset_layer}' is not coplanar with host face "
                        f"(offset {dev:.3f} in)."
                    )
            ipoly = Polygon([to_2d(p) for p in in_pts_3d])
            if not ipoly.is_valid:
                ipoly = ipoly.buffer(0)
            clipped = ipoly.intersection(outer_poly)
            if clipped.is_empty:
                continue
            inset_polys.append(clipped)
            created.extend(self._emit_shapely_geom(clipped, inset_layer.upper(), to_3d, cur_n))

        host_geom = outer_poly.difference(unary_union(inset_polys)) if inset_polys else outer_poly
        created.extend(self._emit_shapely_geom(host_geom, layer.upper(), to_3d, cur_n))
        return created

    def _emit_shapely_geom(
        self,
        geom,
        layer: str,
        to_3d: Callable[[Tuple[float, float]], Point3D],
        target_normal: np.ndarray,
    ) -> List[Face]:
        """Convert a Shapely Polygon/MultiPolygon into Face objects."""
        polys: List[Polygon] = []
        if isinstance(geom, Polygon):
            polys = [geom]
        elif isinstance(geom, MultiPolygon):
            polys = list(geom.geoms)
        elif hasattr(geom, "geoms"):
            polys = [g for g in geom.geoms if isinstance(g, Polygon)]

        out_faces: List[Face] = []
        for poly in polys:
            if poly.area < 1e-4:
                continue
            ext_2d = list(poly.exterior.coords)[:-1]
            if _signed_area_2d(ext_2d) < 0:
                ext_2d.reverse()
            outer_3d = _clean_ring_3d([to_3d(p) for p in ext_2d])
            if len(outer_3d) < 3:
                continue
            if float(_newell_normal(outer_3d) @ target_normal) < 0:
                outer_3d.reverse()

            hole_rings: List[List[Point3D]] = []
            for interior in poly.interiors:
                h_2d = list(interior.coords)[:-1]
                if _signed_area_2d(h_2d) > 0:
                    h_2d.reverse()
                h_3d = _clean_ring_3d([to_3d(p) for p in h_2d])
                if len(h_3d) >= 3:
                    hole_rings.append(h_3d)

            f = Face(outer=outer_3d, layer=layer, holes=hole_rings)
            self.faces.append(f)
            out_faces.append(f)
        return out_faces

    def wall(
        self,
        p0: Point2D,
        p1: Point2D,
        z_bottom: Union[ZSpec, Tuple[float, float]] = 0.0,
        z_top: Union[ZSpec, Tuple[float, float]] = 20.0,
        layer: str = "WALLS",
        *,
        normal: Optional[Sequence[float]] = None,
        inside_point: Optional[Sequence[float]] = None,
        gable_points: Optional[Sequence[Point3D]] = None,
    ) -> Face:
        """Build a vertical wall from 2D point p0 to p1.

        `z_bottom` and `z_top` may be scalars, (z_at_p0, z_at_p1) pairs, or
        callables f(x, y) -> z. Use `gable_points` for intermediate peaks along
        the top edge (e.g. a gable roof ridge).
        """
        x0, y0 = float(p0[0]), float(p0[1])
        x1, y1 = float(p1[0]), float(p1[1])

        if isinstance(z_bottom, (tuple, list)) and len(z_bottom) == 2:
            zb0, zb1 = float(z_bottom[0]), float(z_bottom[1])
        else:
            zb0 = self._eval_z(z_bottom, x0, y0)
            zb1 = self._eval_z(z_bottom, x1, y1)

        if isinstance(z_top, (tuple, list)) and len(z_top) == 2:
            zt0, zt1 = float(z_top[0]), float(z_top[1])
        else:
            zt0 = self._eval_z(z_top, x0, y0)
            zt1 = self._eval_z(z_top, x1, y1)

        pts: List[Point3D] = [(x0, y0, zb0), (x1, y1, zb1), (x1, y1, zt1)]
        if gable_points:
            # Sort intermediate gable points from p1 back toward p0
            dx, dy = x1 - x0, y1 - y0
            seg_len_sq = dx * dx + dy * dy
            ordered = sorted(
                gable_points,
                key=lambda gp: ((gp[0] - x0) * dx + (gp[1] - y0) * dy) / max(seg_len_sq, 1e-12),
                reverse=True,
            )
            pts.extend((float(gp[0]), float(gp[1]), float(gp[2])) for gp in ordered)
        pts.append((x0, y0, zt0))

        return self.face(pts, layer=layer, normal=normal, inside_point=inside_point)

    def walls_around(
        self,
        outline: Sequence[Point2D],
        z_bottom: ZSpec = 0.0,
        z_top: ZSpec = 20.0,
        layer: str = "WALLS",
        *,
        ridge_x: Optional[float] = None,
        ridge_y: Optional[float] = None,
        outward: bool = False,
    ) -> List[Face]:
        """Build vertical walls around an entire 2D room perimeter.

        Derives each wall's inward normal from the outline's signed area, so it
        is safe for concave, L-shaped, T-shaped, and notched rooms where a
        single interior reference point would flip walls.

        If `ridge_x` or `ridge_y` is given (e.g. a gable ridge along X=0), any
        wall segment crossing that line automatically gets a top peak vertex
        evaluated from `z_top(x, y)`.
        """
        ring = [(float(p[0]), float(p[1])) for p in outline]
        if len(ring) > 1 and math.hypot(ring[0][0] - ring[-1][0], ring[0][1] - ring[-1][1]) < 1e-9:
            ring.pop()
        if len(ring) < 3:
            raise ValueError("walls_around requires an outline with at least 3 points.")

        area = _signed_area_2d(ring)
        if abs(area) < 1e-9:
            raise ValueError("walls_around outline has zero area.")
        ccw = area > 0

        created: List[Face] = []
        n = len(ring)
        for i in range(n):
            p0 = ring[i]
            p1 = ring[(i + 1) % n]
            dx = p1[0] - p0[0]
            dy = p1[1] - p0[1]
            if math.hypot(dx, dy) < 1e-9:
                continue

            # For a CCW outline, left-hand normal (-dy, dx, 0) points inward.
            inward_n = (-dy, dx, 0.0) if ccw else (dy, -dx, 0.0)
            target_n = (-inward_n[0], -inward_n[1], 0.0) if outward else inward_n

            gables: List[Point3D] = []
            if ridge_x is not None:
                if (p0[0] - ridge_x) * (p1[0] - ridge_x) < 0:
                    t = (ridge_x - p0[0]) / (p1[0] - p0[0])
                    ry = p0[1] + t * (p1[1] - p0[1])
                    gables.append((ridge_x, ry, self._eval_z(z_top, ridge_x, ry)))
            if ridge_y is not None:
                if (p0[1] - ridge_y) * (p1[1] - ridge_y) < 0:
                    t = (ridge_y - p0[1]) / (p1[1] - p0[1])
                    rx = p0[0] + t * (p1[0] - p0[0])
                    gables.append((rx, ridge_y, self._eval_z(z_top, rx, ridge_y)))

            created.append(
                self.wall(
                    p0,
                    p1,
                    z_bottom=z_bottom,
                    z_top=z_top,
                    layer=layer,
                    normal=target_n,
                    gable_points=gables or None,
                )
            )
        return created

    def floor(
        self,
        outline: Sequence[Point2D],
        z: ZSpec = 0.0,
        layer: str = "FLOOR",
    ) -> Face:
        """Add a horizontal or sloped floor face (normal pointing +Z into the room)."""
        pts = [(float(x), float(y), self._eval_z(z, float(x), float(y))) for x, y in outline]
        return self.face(pts, layer=layer, normal=(0.0, 0.0, 1.0))

    def ceiling(
        self,
        outline: Sequence[Point2D],
        z: ZSpec = 20.0,
        layer: str = "CEILING",
    ) -> Face:
        """Add a horizontal or sloped ceiling face (normal pointing -Z into the room)."""
        pts = [(float(x), float(y), self._eval_z(z, float(x), float(y))) for x, y in outline]
        return self.face(pts, layer=layer, normal=(0.0, 0.0, -1.0))

    def prism(
        self,
        outline: Sequence[Point2D],
        z_bottom: ZSpec,
        z_top: ZSpec,
        layer: str = "STAGE",
        *,
        include_top: bool = True,
        include_bottom: bool = False,
    ) -> List[Face]:
        """Add a solid prism (stage, riser, FOH desk, balcony mass) inside the room.

        Normals point outward from the prism (into the room air volume).
        """
        created: List[Face] = []
        created.extend(
            self.walls_around(outline, z_bottom=z_bottom, z_top=z_top, layer=layer, outward=True)
        )
        if include_top:
            created.append(self.floor(outline, z=z_top, layer=layer))
        if include_bottom:
            created.append(self.ceiling(outline, z=z_bottom, layer=layer))
        return created

    def audience(
        self,
        outline: Sequence[Point2D],
        z: ZSpec = 0.0,
        layer: str = "AUDIENCE",
    ) -> Face:
        """Add an audience listening area face at floor level (EASE adds ear height)."""
        layer_name = layer.upper()
        if not layer_name.startswith("AUDIENCE"):
            layer_name = f"AUDIENCE {layer_name}"
        return self.floor(outline, z=z, layer=layer_name)

    def weld_t_junctions(self, tol_in: Optional[float] = None) -> int:
        """Split edges wherever another face's vertex lies on an edge interior.

        Returns the number of T-junction vertex insertions performed.
        """
        tol = self.weld_tol_in if tol_in is None else float(tol_in)
        structural = [f for f in self.faces if not f.is_audience]

        # Gather all unique vertices across structural faces
        all_verts: List[np.ndarray] = []
        for f in structural:
            for ring in [f.outer] + f.holes:
                for p in ring:
                    all_verts.append(np.array(p, dtype=float))
        if not all_verts:
            return 0

        verts_arr = np.vstack(all_verts)
        # Deduplicate vertices within tol
        unique_verts: List[np.ndarray] = []
        for v in verts_arr:
            if not any(np.linalg.norm(v - uv) <= tol for uv in unique_verts):
                unique_verts.append(v)

        insertions = 0

        def weld_ring(ring: List[Point3D]) -> List[Point3D]:
            nonlocal insertions
            n = len(ring)
            new_ring: List[Point3D] = []
            for i in range(n):
                a = np.array(ring[i], dtype=float)
                b = np.array(ring[(i + 1) % n], dtype=float)
                ab = b - a
                seg_len = float(np.linalg.norm(ab))
                new_ring.append(ring[i])
                if seg_len <= tol * 2:
                    continue
                ab_dir = ab / seg_len
                mids: List[Tuple[float, Point3D]] = []
                for v in unique_verts:
                    ap = v - a
                    t = float(ap @ ab_dir)
                    if t <= tol or t >= seg_len - tol:
                        continue
                    proj = a + t * ab_dir
                    if float(np.linalg.norm(v - proj)) <= tol:
                        mids.append((t, (float(v[0]), float(v[1]), float(v[2]))))
                if mids:
                    mids.sort(key=lambda item: item[0])
                    for _, pt in mids:
                        if _dist3(new_ring[-1], pt) > tol:
                            new_ring.append(pt)
                            insertions += 1
            return new_ring

        for f in structural:
            f.outer = weld_ring(f.outer)
            f.holes = [weld_ring(h) for h in f.holes]

        return insertions

    def to_dxf(self, weld: bool = True) -> ezdxf.document.Drawing:
        """Build and return an ezdxf R2018 Drawing in inches."""
        if weld:
            self.weld_t_junctions()

        doc = ezdxf.new("R2018")
        doc.header["$INSUNITS"] = 1  # Inches
        doc.header["$MEASUREMENT"] = 0  # Imperial

        # Create layers with clean ACI colors
        seen_layers = {f.layer for f in self.faces}
        for layer_name in sorted(seen_layers):
            color = _layer_aci(layer_name)
            if layer_name not in doc.layers:
                doc.layers.add(layer_name, color=color)

        msp = doc.modelspace()
        for f in self.faces:
            _write_face_as_polyface(msp, f)

        return doc

    def save_dxf(self, path: Union[str, Path], weld: bool = True) -> Path:
        """Save the room model as a DXF R2018 file (inches)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        doc = self.to_dxf(weld=weld)
        doc.saveas(str(out))
        return out

    def save(
        self,
        dwg_or_dxf_path: Union[str, Path],
        *,
        weld: bool = True,
        require_dwg: bool = False,
    ) -> Tuple[Path, Optional[Path]]:
        """Save DXF (always) and DWG (via ODA File Converter if available).

        Returns `(dxf_path, dwg_path_or_None)`.
        """
        target = Path(dwg_or_dxf_path)
        if target.suffix.lower() == ".dxf":
            dxf_path = self.save_dxf(target, weld=weld)
            return dxf_path, None

        dxf_path = target.with_suffix(".dxf")
        dwg_path = target.with_suffix(".dwg")
        self.save_dxf(dxf_path, weld=weld)

        try:
            convert_dxf_to_dwg(dxf_path, dwg_path)
            return dxf_path, dwg_path
        except ODANotFoundError as exc:
            if require_dwg:
                raise
            print(f"[ease_cad] WARNING: {exc}")
            print(f"[ease_cad] Saved DXF only: {dxf_path}")
            return dxf_path, None


def _layer_aci(layer_name: str) -> int:
    upper = layer_name.upper()
    if upper in LAYER_ACI_COLORS:
        return LAYER_ACI_COLORS[upper]
    if upper.startswith("AUDIENCE"):
        return LAYER_ACI_COLORS["AUDIENCE"]
    return 7
