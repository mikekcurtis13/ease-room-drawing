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

import copy
import glob
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import ezdxf
import numpy as np
from shapely.geometry import MultiPolygon, Point, Polygon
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


def _dist3(a: Point3D, b: Point3D) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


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
    if len(arr) < 3:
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
    norm = float(np.linalg.norm(normal))
    if norm < 1e-10:
        raise ValueError(f"Degenerate (zero-area) polygon: {pts[:4]}")
    return normal / norm


def _plane_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build right-handed orthonormal (u, v) basis perpendicular to unit normal."""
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


def _is_convex_ccw_2d(pts: Sequence[Point2D], eps: float = 1e-9) -> bool:
    """Return True if a 2D polygon is strictly convex (all turns same sign)."""
    n = len(pts)
    if n < 3:
        return False
    sign = 0.0
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        c = pts[(i + 2) % n]
        cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(cross) <= eps:
            continue
        if sign == 0.0:
            sign = cross
        elif cross * sign < 0:
            return False
    return sign != 0.0


def _cross2(a: Point2D, b: Point2D, c: Point2D) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _point_in_triangle_strict(p: Point2D, a: Point2D, b: Point2D, c: Point2D, eps: float = 1e-9) -> bool:
    """Return True if p is inside or on boundary of CCW triangle (a, b, c) excluding exact corners."""
    for corner in (a, b, c):
        if (p[0] - corner[0]) ** 2 + (p[1] - corner[1]) ** 2 <= eps * eps:
            return False
    c1 = _cross2(a, b, p)
    c2 = _cross2(b, c, p)
    c3 = _cross2(c, a, p)
    return c1 >= -eps and c2 >= -eps and c3 >= -eps


def _in_cone(prev_pt: Point2D, curr_pt: Point2D, next_pt: Point2D, target: Point2D, eps: float = 1e-9) -> bool:
    """Return True if ray curr_pt -> target lies strictly inside the interior angular cone at curr_pt."""
    if _cross2(prev_pt, curr_pt, next_pt) >= -eps:
        return _cross2(prev_pt, curr_pt, target) >= -eps and _cross2(curr_pt, next_pt, target) >= -eps
    return not (_cross2(curr_pt, next_pt, target) < -eps and _cross2(prev_pt, curr_pt, target) < -eps)


def _find_eberly_bridge(poly: List[Point2D], m_pt: Point2D) -> int:
    """Find a valid outer polygon vertex index mutually visible from rightmost hole vertex `m_pt`.

    Implements David Eberly's algorithm (horizontal +X ray to nearest visible edge,
    reflex-vertex triangle filtering, and interior angular-cone validation for
    repeated bridge vertices).
    """
    n = len(poly)
    eps = 1e-9

    best_x = float("inf")
    best_edge = -1
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        if (a[1] <= m_pt[1] + eps and b[1] >= m_pt[1] - eps) or (b[1] <= m_pt[1] + eps and a[1] >= m_pt[1] - eps):
            dy = b[1] - a[1]
            if abs(dy) < eps:
                if abs(a[1] - m_pt[1]) <= eps:
                    for vx in (a[0], b[0]):
                        if vx >= m_pt[0] - eps and vx < best_x:
                            best_x = vx
                            best_edge = i
                continue
            t = (m_pt[1] - a[1]) / dy
            if -eps <= t <= 1.0 + eps:
                ix = a[0] + t * (b[0] - a[0])
                if ix >= m_pt[0] - eps and ix < best_x:
                    best_x = ix
                    best_edge = i

    if best_edge == -1:
        candidates = sorted(range(n), key=lambda i: (poly[i][0] - m_pt[0]) ** 2 + (poly[i][1] - m_pt[1]) ** 2)
        for idx in candidates:
            if _in_cone(poly[(idx - 1) % n], poly[idx], poly[(idx + 1) % n], m_pt):
                return idx
        return candidates[0]

    I = (best_x, m_pt[1])
    a_idx = best_edge
    b_idx = (best_edge + 1) % n
    p_idx = a_idx if poly[a_idx][0] >= poly[b_idx][0] else b_idx
    P = poly[p_idx]

    for idx in range(n):
        if math.hypot(poly[idx][0] - I[0], poly[idx][1] - I[1]) <= 1e-7:
            if _in_cone(poly[(idx - 1) % n], poly[idx], poly[(idx + 1) % n], m_pt):
                return idx

    tri_area = _cross2(m_pt, I, P)
    best_r = None
    best_angle = float("inf")
    best_dist_sq = float("inf")

    if abs(tri_area) > eps:
        t_a, t_b, t_c = (m_pt, I, P) if tri_area > 0 else (m_pt, P, I)
        for i in range(n):
            v = poly[i]
            if math.hypot(v[0] - P[0], v[1] - P[1]) <= 1e-7:
                continue
            prev_v = poly[(i - 1) % n]
            next_v = poly[(i + 1) % n]
            if _cross2(prev_v, v, next_v) >= -eps:
                continue
            if not _point_in_triangle_strict(v, t_a, t_b, t_c):
                continue
            if not _in_cone(prev_v, v, next_v, m_pt):
                continue
            dx = v[0] - m_pt[0]
            dy = v[1] - m_pt[1]
            ang = abs(math.atan2(dy, dx))
            dist_sq = dx * dx + dy * dy
            if (ang < best_angle - 1e-9) or (abs(ang - best_angle) <= 1e-9 and dist_sq < best_dist_sq):
                best_angle = ang
                best_dist_sq = dist_sq
                best_r = i

    chosen = best_r if best_r is not None else p_idx
    chosen_pt = poly[chosen]

    matching = [i for i in range(n) if math.hypot(poly[i][0] - chosen_pt[0], poly[i][1] - chosen_pt[1]) <= 1e-7]
    for idx in matching:
        if _in_cone(poly[(idx - 1) % n], poly[idx], poly[(idx + 1) % n], m_pt):
            return idx
    return chosen


def _bridge_holes(
    outer: List[Point2D],
    holes: List[List[Point2D]],
) -> Tuple[List[Point2D], List[int]]:
    """Merge CW holes into a CCW outer polygon using Eberly's visibility bridges."""
    poly: List[Point2D] = list(outer)
    idxs: List[int] = list(range(len(outer)))

    if not holes:
        return poly, idxs

    hole_entries = []
    offset = len(outer)
    for h in holes:
        h_pts = list(h)
        h_idx = list(range(offset, offset + len(h_pts)))
        if _signed_area_2d(h_pts) > 0:
            h_pts.reverse()
            h_idx.reverse()
        max_i = max(range(len(h_pts)), key=lambda i: (h_pts[i][0], h_pts[i][1]))
        hole_entries.append((h_pts[max_i][0], h_pts, h_idx, max_i))
        offset += len(h_pts)

    hole_entries.sort(key=lambda item: item[0], reverse=True)

    for _, h_pts, h_idx, m_idx in hole_entries:
        m_pt = h_pts[m_idx]
        best_o = _find_eberly_bridge(poly, m_pt)

        h_pts_rot = h_pts[m_idx:] + h_pts[:m_idx]
        h_idx_rot = h_idx[m_idx:] + h_idx[:m_idx]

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


def _ear_clip_triangulate(
    pts_2d: List[Point2D],
    orig_indices: List[int],
    valid_poly: Optional[Polygon] = None,
) -> List[Tuple[int, int, int]]:
    """Validated ear-clipping triangulation of a CCW 2D polygon (with optional bridged holes).

    Raises ValueError rather than emitting corrupt overlapping geometry.
    """
    n = len(pts_2d)
    if n < 3:
        return []
    if n == 3:
        if _cross2(pts_2d[0], pts_2d[1], pts_2d[2]) > 1e-10:
            return [(orig_indices[0], orig_indices[1], orig_indices[2])]
        return []

    verts = list(range(n))
    triangles: List[Tuple[int, int, int]] = []
    max_iters = n * n * 3
    iters = 0

    def _is_valid_ear(prev_v: int, curr_v: int, next_v: int, m: int) -> bool:
        a, b, c = pts_2d[prev_v], pts_2d[curr_v], pts_2d[next_v]
        cross = _cross2(a, b, c)
        if cross <= 1e-10:
            return False

        for j in range(m):
            test_v = verts[j]
            if test_v in (prev_v, curr_v, next_v):
                continue
            p = pts_2d[test_v]
            if (
                (p[0] - a[0]) ** 2 + (p[1] - a[1]) ** 2 < 1e-12
                or (p[0] - b[0]) ** 2 + (p[1] - b[1]) ** 2 < 1e-12
                or (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 < 1e-12
            ):
                continue
            if _point_in_triangle_strict(p, a, b, c, eps=1e-9):
                return False

        if valid_poly is not None:
            cx = (a[0] + b[0] + c[0]) / 3.0
            cy = (a[1] + b[1] + c[1]) / 3.0
            if not valid_poly.covers(Point(cx, cy)):
                return False

        return True

    while len(verts) > 3 and iters < max_iters:
        iters += 1
        ear_found = False
        m = len(verts)

        for i in range(m):
            p0 = pts_2d[verts[i]]
            p1 = pts_2d[verts[(i + 1) % m]]
            if (p0[0] - p1[0]) ** 2 + (p0[1] - p1[1]) ** 2 < 1e-12:
                verts.pop(i)
                ear_found = True
                break
        if ear_found:
            continue

        for i in range(m):
            prev_v = verts[(i - 1) % m]
            curr_v = verts[i]
            next_v = verts[(i + 1) % m]
            if _is_valid_ear(prev_v, curr_v, next_v, m):
                t = (orig_indices[prev_v], orig_indices[curr_v], orig_indices[next_v])
                if len({t[0], t[1], t[2]}) == 3:
                    triangles.append(t)
                verts.pop(i)
                ear_found = True
                break

        if not ear_found:
            # Remove 180-degree zero-area bridge spikes where prev == next
            removed = False
            for i in range(m):
                a = pts_2d[verts[(i - 1) % m]]
                c = pts_2d[verts[(i + 1) % m]]
                if (a[0] - c[0]) ** 2 + (a[1] - c[1]) ** 2 < 1e-12:
                    verts.pop(i)
                    removed = True
                    break
            if removed:
                continue

            # Relax diagonal-only collinearity (strict interior check + centroid inside valid_poly)
            for i in range(m):
                prev_v = verts[(i - 1) % m]
                curr_v = verts[i]
                next_v = verts[(i + 1) % m]
                a, b, c = pts_2d[prev_v], pts_2d[curr_v], pts_2d[next_v]
                if _cross2(a, b, c) <= 1e-10:
                    continue
                if valid_poly is not None:
                    cx = (a[0] + b[0] + c[0]) / 3.0
                    cy = (a[1] + b[1] + c[1]) / 3.0
                    if not valid_poly.covers(Point(cx, cy)):
                        continue
                strictly_inside = False
                for j in range(m):
                    tv = verts[j]
                    if tv in (prev_v, curr_v, next_v):
                        continue
                    p = pts_2d[tv]
                    if (
                        _cross2(a, b, p) > 1e-9
                        and _cross2(b, c, p) > 1e-9
                        and _cross2(c, a, p) > 1e-9
                    ):
                        strictly_inside = True
                        break
                if not strictly_inside:
                    t = (orig_indices[prev_v], orig_indices[curr_v], orig_indices[next_v])
                    if len({t[0], t[1], t[2]}) == 3:
                        triangles.append(t)
                    verts.pop(i)
                    ear_found = True
                    break

            if not ear_found:
                raise ValueError(
                    "Triangulation failed: unable to find a valid ear without creating overlapping geometry."
                )

    if len(verts) == 3:
        a, b, c = pts_2d[verts[0]], pts_2d[verts[1]], pts_2d[verts[2]]
        if _cross2(a, b, c) > 1e-10:
            t = (orig_indices[verts[0]], orig_indices[verts[1]], orig_indices[verts[2]])
            if len({t[0], t[1], t[2]}) == 3:
                triangles.append(t)

    return triangles


def triangulate_polygon_2d(
    outer_2d: List[Point2D],
    holes_2d: Optional[List[List[Point2D]]] = None,
) -> List[Tuple[int, int, int]]:
    """Triangulate a 2D CCW polygon with optional CW holes and verify area conservation.

    Returns triangles as 0-based indices into `outer_2d + sum(holes_2d, [])`.
    Raises ValueError if triangulated area diverges from `outer - holes`.
    """
    holes_2d = holes_2d or []
    valid_poly = Polygon(outer_2d, holes_2d)
    if not valid_poly.is_valid:
        valid_poly = valid_poly.buffer(0)
    expected_area = float(valid_poly.area)
    if expected_area <= 1e-6:
        return []

    all_pts = list(outer_2d)
    for h in holes_2d:
        all_pts.extend(h)

    merged_2d, merged_idx = _bridge_holes(outer_2d, holes_2d)
    tris = _ear_clip_triangulate(merged_2d, merged_idx, valid_poly=valid_poly)

    tri_area = 0.0
    for i0, i1, i2 in tris:
        a = 0.5 * _cross2(all_pts[i0], all_pts[i1], all_pts[i2])
        if a < -1e-6:
            raise ValueError("Triangulation produced an inverted triangle.")
        tri_area += a

    if abs(tri_area - expected_area) > max(1e-2, 1e-3 * expected_area):
        raise ValueError(
            f"Triangulation area mismatch: got {tri_area:.4f} in^2 vs expected {expected_area:.4f} in^2."
        )
    return tris


def _write_face_as_polyface(msp, face: Face) -> None:
    """Write a single Face as ONE DXF POLYLINE polyface entity.

    - 3-vertex or strictly convex 4-vertex polygon with no holes: single polyface record.
    - Concave quad, >4 vertices, or polygon with holes: validated triangulation inside
      ONE polyface entity with internal edges invisible (negative indices), boundary edges
      visible (positive indices), and DXF group codes 71/72 set.
    """
    pf = msp.add_polyface(dxfattribs={"layer": face.layer})
    outer = face.outer
    holes = face.holes

    origin, normal, _ = _check_planarity(outer, tol_in=0.05)
    u, v = _plane_basis(normal)

    def to_2d(p: Point3D) -> Point2D:
        d = np.array(p, dtype=float) - origin
        return (float(d @ u), float(d @ v))

    outer_2d = [to_2d(p) for p in outer]

    if not holes and (len(outer) == 3 or (len(outer) == 4 and _is_convex_ccw_2d(outer_2d))):
        pf.append_face(outer, dxfattribs={"layer": face.layer})
        return

    all_pts_3d: List[Point3D] = list(outer)
    holes_2d: List[List[Point2D]] = []
    for h in holes:
        all_pts_3d.extend(h)
        holes_2d.append([to_2d(p) for p in h])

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

    if _signed_area_2d(outer_2d) < 0:
        raise ValueError(f"Face on layer '{face.layer}' has inverted 2D projection.")

    tris = triangulate_polygon_2d(outer_2d, holes_2d)
    if not tris:
        return

    vertex_flags = (
        ezdxf.const.VTX_3D_POLYFACE_MESH_VERTEX | ezdxf.const.VTX_3D_POLYGON_MESH_VERTEX
    )
    face_record_flags = ezdxf.const.VTX_3D_POLYFACE_MESH_VERTEX  # 128 only (face record)

    for pt in all_pts_3d:
        pf.append_vertex(
            pt,
            dxfattribs={
                "layer": face.layer,
                "flags": vertex_flags,
            },
        )

    emitted = 0
    for i0, i1, i2 in tris:
        p0 = np.array(all_pts_3d[i0])
        p1 = np.array(all_pts_3d[i1])
        p2 = np.array(all_pts_3d[i2])
        tri_n = np.cross(p1 - p0, p2 - p0)
        if np.linalg.norm(tri_n) < 1e-10:
            continue
        if float(tri_n @ normal) < 0:
            raise ValueError(f"Face on layer '{face.layer}' produced an inverted 3D triangle.")

        e01 = (min(i0, i1), max(i0, i1))
        e12 = (min(i1, i2), max(i1, i2))
        e20 = (min(i2, i0), max(i2, i0))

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
        pf.vertices[-1].dxf.flags = face_record_flags
        emitted += 1

    pf.dxf.m_count = len(all_pts_3d)
    pf.dxf.n_count = emitted


def _version_sort_key(path: Path) -> Tuple[int, ...]:
    nums = [int(m) for m in re.findall(r"\d+", path.parent.name)]
    return tuple(nums) if nums else (0,)


def find_oda_converter() -> Optional[Path]:
    """Locate ODA File Converter across Windows, macOS, and Linux."""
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
        candidates.sort(key=_version_sort_key, reverse=True)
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
        for match in sorted(glob.glob("/opt/ODAFileConverter*/ODAFileConverter"), reverse=True):
            candidates.append(Path(match))

    return candidates[0] if candidates else None


def _oda_env() -> Dict[str, str]:
    env = os.environ.copy()
    if platform.system() == "Linux" and not env.get("DISPLAY"):
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    return env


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

        shutil.copy2(dxf_path, in_dir / dxf_path.name)
        cmd = [
            str(oda),
            str(in_dir),
            str(out_dir),
            acad_version,
            "DWG",
            "0",
            "1",
            f"*{dxf_path.suffix}",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False, env=_oda_env())
        produced = out_dir / (dxf_path.stem + ".dwg")
        if result.returncode != 0 or not produced.is_file():
            raise RuntimeError(
                f"ODA File Converter failed (exit {result.returncode}): "
                f"{result.stderr or result.stdout}"
            )
        shutil.copy2(produced, dwg_path)
    return dwg_path


def convert_dwg_to_temp_dxf(dwg_path: Union[str, Path]) -> Tuple[Path, tempfile.TemporaryDirectory]:
    """Convert a DWG file to a temporary DXF using ODA File Converter.

    Caller must clean up the returned TemporaryDirectory.
    """
    oda = find_oda_converter()
    if oda is None:
        raise ODANotFoundError(
            "ODA File Converter is required to read .dwg files. "
            "Pass a .dxf file or install ODA File Converter."
        )
    src = Path(dwg_path).resolve()
    tmp = tempfile.TemporaryDirectory(prefix="ease_dwg_")
    try:
        in_dir = Path(tmp.name) / "in"
        out_dir = Path(tmp.name) / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        shutil.copy2(src, in_dir / src.name)
        cmd = [
            str(oda),
            str(in_dir),
            str(out_dir),
            "ACAD2018",
            "DXF",
            "0",
            "1",
            f"*{src.suffix}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, env=_oda_env())
        dxf_out = out_dir / (src.stem + ".dxf")
        if res.returncode != 0 or not dxf_out.is_file():
            raise RuntimeError(f"ODA conversion to DXF failed: {res.stderr or res.stdout}")
        return dxf_out, tmp
    except Exception:
        tmp.cleanup()
        raise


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
        """Add a single flat polygon face on `layer`."""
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
        """Add a flat host face with one or more flush coplanar insets (glass, acoustic panels)."""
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

        def to_2d(pt_in: Point3D) -> Point2D:
            d = np.array(pt_in, dtype=float) - origin
            return (float(d @ u), float(d @ v))

        def to_3d(pt_2d: Point2D) -> Point3D:
            p = origin + pt_2d[0] * u + pt_2d[1] * v
            return (float(p[0]), float(p[1]), float(p[2]))

        outer_poly = Polygon([to_2d(p) for p in outer_in])
        if not outer_poly.is_valid:
            outer_poly = outer_poly.buffer(0)

        claimed = Polygon()
        inset_polys = []
        created: List[Face] = []
        for inset_pts, inset_layer in insets:
            in_pts_3d = _clean_ring_3d([self._to_in_pt(p) for p in inset_pts])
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
            if not claimed.is_empty:
                clipped = clipped.difference(claimed)
            polygonal = _only_polygons(clipped)
            if polygonal is None or polygonal.area < 1e-4:
                continue
            claimed = unary_union([claimed, polygonal]) if not claimed.is_empty else polygonal
            inset_polys.append(polygonal)
            created.extend(self._emit_shapely_geom(polygonal, inset_layer.upper(), to_3d, cur_n))

        host_geom = outer_poly.difference(unary_union(inset_polys)) if inset_polys else outer_poly
        created.extend(self._emit_shapely_geom(host_geom, layer.upper(), to_3d, cur_n))
        return created

    def _emit_shapely_geom(
        self,
        geom,
        layer: str,
        to_3d: Callable[[Point2D], Point3D],
        target_normal: np.ndarray,
    ) -> List[Face]:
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
    ) -> Optional[Face]:
        """Build a vertical wall from 2D point p0 to p1. Returns None if wall has zero height."""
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

        if abs(zt0 - zb0) < 1e-6 and abs(zt1 - zb1) < 1e-6 and not gable_points:
            return None

        pts: List[Point3D] = [(x0, y0, zb0), (x1, y1, zb1), (x1, y1, zt1)]
        if gable_points:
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
        skip_edges: Optional[Sequence[int]] = None,
    ) -> List[Face]:
        """Build vertical walls around an entire 2D room perimeter.

        Derives each wall's inward normal from the outline's signed area, so it
        is safe for concave, L-shaped, T-shaped, and notched rooms.
        Use `skip_edges` (0-based edge indices) to omit a side flush with an existing wall.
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
        skip_set = set(skip_edges or ())

        created: List[Face] = []
        n = len(ring)
        for i in range(n):
            if i in skip_set:
                continue
            p0 = ring[i]
            p1 = ring[(i + 1) % n]
            dx = p1[0] - p0[0]
            dy = p1[1] - p0[1]
            if math.hypot(dx, dy) < 1e-9:
                continue

            inward_n = (-dy, dx, 0.0) if ccw else (dy, -dx, 0.0)
            target_n = (-inward_n[0], -inward_n[1], 0.0) if outward else inward_n

            gables: List[Point3D] = []
            if ridge_x is not None and (p0[0] - ridge_x) * (p1[0] - ridge_x) < 0:
                t = (ridge_x - p0[0]) / (p1[0] - p0[0])
                ry = p0[1] + t * (p1[1] - p0[1])
                gables.append((ridge_x, ry, self._eval_z(z_top, ridge_x, ry)))
            if ridge_y is not None and (p0[1] - ridge_y) * (p1[1] - ridge_y) < 0:
                t = (ridge_y - p0[1]) / (p1[1] - p0[1])
                rx = p0[0] + t * (p1[0] - p0[0])
                gables.append((rx, ridge_y, self._eval_z(z_top, rx, ridge_y)))

            f = self.wall(
                p0,
                p1,
                z_bottom=z_bottom,
                z_top=z_top,
                layer=layer,
                normal=target_n,
                gable_points=gables or None,
            )
            if f is not None:
                created.append(f)
        return created

    def floor(self, outline: Sequence[Point2D], z: ZSpec = 0.0, layer: str = "FLOOR") -> Face:
        """Add a horizontal or sloped floor face (normal pointing +Z into the room)."""
        pts = [(float(x), float(y), self._eval_z(z, float(x), float(y))) for x, y in outline]
        return self.face(pts, layer=layer, normal=(0.0, 0.0, 1.0))

    def ceiling(self, outline: Sequence[Point2D], z: ZSpec = 20.0, layer: str = "CEILING") -> Face:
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
        skip_sides: Optional[Sequence[int]] = None,
    ) -> List[Face]:
        """Add a solid prism (stage, riser, FOH desk, balcony mass) inside the room.

        Normals point outward from the prism (into the room air volume).
        Pass `skip_sides` (0-based outline edge indices) when a side of the prism
        sits flush against a room wall to avoid coplanar overlapping faces.
        """
        created: List[Face] = []
        created.extend(
            self.walls_around(
                outline,
                z_bottom=z_bottom,
                z_top=z_top,
                layer=layer,
                outward=True,
                skip_edges=skip_sides,
            )
        )
        if include_top:
            created.append(self.floor(outline, z=z_top, layer=layer))
        if include_bottom:
            created.append(self.ceiling(outline, z=z_bottom, layer=layer))
        return created

    def audience(self, outline: Sequence[Point2D], z: ZSpec = 0.0, layer: str = "AUDIENCE") -> Face:
        """Add an audience listening area face at floor level (EASE adds ear height)."""
        layer_name = layer.upper()
        if not layer_name.startswith("AUDIENCE"):
            layer_name = f"AUDIENCE {layer_name}"
        return self.floor(outline, z=z, layer=layer_name)

    def _weld_faces(self, faces: List[Face], tol_in: Optional[float] = None) -> Tuple[List[Face], int]:
        """Return a welded copy of `faces` using spatial hashing (does not mutate self.faces)."""
        tol = self.weld_tol_in if tol_in is None else float(tol_in)
        cell_size = max(tol * 2.0, 0.1)
        out_faces = copy.deepcopy(faces)
        structural = [f for f in out_faces if not f.is_audience]

        grid: Dict[Tuple[int, int, int], List[np.ndarray]] = defaultdict(list)

        def cell_of(v: np.ndarray) -> Tuple[int, int, int]:
            return (
                int(math.floor(v[0] / cell_size)),
                int(math.floor(v[1] / cell_size)),
                int(math.floor(v[2] / cell_size)),
            )

        for f in structural:
            for ring in [f.outer] + f.holes:
                for p in ring:
                    v = np.array(p, dtype=float)
                    cx, cy, cz = cell_of(v)
                    dup = False
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            for dz in (-1, 0, 1):
                                for uv in grid.get((cx + dx, cy + dy, cz + dz), ()):
                                    if float(np.linalg.norm(v - uv)) <= tol:
                                        dup = True
                                        break
                                if dup:
                                    break
                            if dup:
                                break
                        if dup:
                            break
                    if not dup:
                        grid[(cx, cy, cz)].append(v)

        if not grid:
            return out_faces, 0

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

                lo = np.minimum(a, b) - tol
                hi = np.maximum(a, b) + tol
                c0 = cell_of(lo)
                c1 = cell_of(hi)

                mids: List[Tuple[float, Point3D]] = []
                n_cells = (c1[0] - c0[0] + 1) * (c1[1] - c0[1] + 1) * (c1[2] - c0[2] + 1)
                if n_cells > len(grid):
                    # Long edges sloped in 2-3 axes (hip lines, raked soffits) span billions
                    # of cells; scanning the occupied cells is far cheaper there.
                    candidates = (
                        v
                        for key, vs in grid.items()
                        if c0[0] <= key[0] <= c1[0] and c0[1] <= key[1] <= c1[1] and c0[2] <= key[2] <= c1[2]
                        for v in vs
                    )
                else:
                    candidates = (
                        v
                        for ix in range(c0[0], c1[0] + 1)
                        for iy in range(c0[1], c1[1] + 1)
                        for iz in range(c0[2], c1[2] + 1)
                        for v in grid.get((ix, iy, iz), ())
                    )
                for v in candidates:
                    ap = v - a
                    t = float(ap @ ab_dir)
                    if t <= tol or t >= seg_len - tol:
                        continue
                    proj = a + t * ab_dir
                    if float(np.linalg.norm(v - proj)) <= tol:
                        mids.append((t, (float(proj[0]), float(proj[1]), float(proj[2]))))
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

        return out_faces, insertions

    def weld_t_junctions(self, tol_in: Optional[float] = None) -> int:
        """Weld T-junctions on `self.faces` in place and return insertion count."""
        welded, count = self._weld_faces(self.faces, tol_in=tol_in)
        self.faces = welded
        return count

    def to_dxf(self, weld: bool = True) -> ezdxf.document.Drawing:
        """Build and return an audited ezdxf R2018 Drawing in inches."""
        export_faces = self._weld_faces(self.faces)[0] if weld else self.faces

        doc = ezdxf.new("R2018")
        doc.header["$INSUNITS"] = 1  # Inches
        doc.header["$MEASUREMENT"] = 0  # Imperial

        seen_layers = {f.layer for f in export_faces}
        for layer_name in sorted(seen_layers):
            color = _layer_aci(layer_name)
            if layer_name not in doc.layers:
                doc.layers.add(layer_name, color=color)

        msp = doc.modelspace()
        for f in export_faces:
            _write_face_as_polyface(msp, f)

        doc.audit()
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


def _only_polygons(geom):
    if geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom
    if isinstance(geom, MultiPolygon):
        return geom
    if hasattr(geom, "geoms"):
        polys = [g for g in geom.geoms if isinstance(g, Polygon) and g.area > 1e-6]
        if not polys:
            return None
        return unary_union(polys)
    return None


def _layer_aci(layer_name: str) -> int:
    upper = layer_name.upper()
    if upper in LAYER_ACI_COLORS:
        return LAYER_ACI_COLORS[upper]
    if upper.startswith("AUDIENCE"):
        return LAYER_ACI_COLORS["AUDIENCE"]
    return 7
