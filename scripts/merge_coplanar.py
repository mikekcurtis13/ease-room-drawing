"""Convert triangle-soup 3D CAD meshes into clean one-face-per-surface EASE models.

Reads 3DFACE, MESH, and POLYLINE polyface entities from DXF (or DWG via ODA),
groups coplanar facets by layer and plane, merges them into clean polygons
(preserving interior holes), applies optional unit conversion, re-origin,
Z-rotation, and layer mapping, and writes a clean R2018 DXF/DWG in inches.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import ezdxf
import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ease_cad import (
    Face,
    RoomModel,
    UNIT_TO_INCHES,
    _clean_ring_3d,
    _newell_normal,
    _plane_basis,
    _signed_area_2d,
    find_oda_converter,
)

INSUNITS_TO_UNIT = {
    1: "in",
    2: "ft",
    4: "mm",
    5: "cm",
    6: "m",
}


def _convert_dwg_to_temp_dxf(dwg_path: Path) -> Tuple[Path, tempfile.TemporaryDirectory]:
    oda = find_oda_converter()
    if oda is None:
        raise FileNotFoundError(
            "ODA File Converter is required to read .dwg files. "
            "Convert to .dxf first or install ODA File Converter."
        )
    tmp = tempfile.TemporaryDirectory(prefix="ease_merge_")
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
        raise RuntimeError(f"ODA conversion failed: {res.stderr or res.stdout}")
    return dxf_out, tmp


def _extract_raw_triangles(doc: ezdxf.document.Drawing) -> List[Tuple[str, np.ndarray]]:
    """Extract (layer, 3x3_triangle_coords) from 3DFACE, MESH, and POLYLINE polyfaces."""
    msp = doc.modelspace()
    tris: List[Tuple[str, np.ndarray]] = []

    def add_poly(layer: str, pts: Sequence[Tuple[float, float, float]]) -> None:
        cleaned = _clean_ring_3d(pts)
        if len(cleaned) < 3:
            return
        arr = np.asarray(cleaned, dtype=float)
        for i in range(1, len(arr) - 1):
            tri = np.array([arr[0], arr[i], arr[i + 1]], dtype=float)
            if np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])) > 1e-8:
                tris.append((layer, tri))

    for ent in msp:
        dxftype = ent.dxftype()
        layer = ent.dxf.layer
        if dxftype == "3DFACE":
            pts = [
                (ent.dxf.vtx0.x, ent.dxf.vtx0.y, ent.dxf.vtx0.z),
                (ent.dxf.vtx1.x, ent.dxf.vtx1.y, ent.dxf.vtx1.z),
                (ent.dxf.vtx2.x, ent.dxf.vtx2.y, ent.dxf.vtx2.z),
                (ent.dxf.vtx3.x, ent.dxf.vtx3.y, ent.dxf.vtx3.z),
            ]
            add_poly(layer, pts)
        elif dxftype == "POLYLINE" and ent.is_poly_face_mesh:
            verts = []
            recs = []
            for v in ent.vertices:
                if v.is_face_record:
                    raw = [
                        v.dxf.get("vtx0", 0),
                        v.dxf.get("vtx1", 0),
                        v.dxf.get("vtx2", 0),
                        v.dxf.get("vtx3", 0),
                    ]
                    recs.append([abs(i) - 1 for i in raw if i != 0])
                elif v.is_poly_face_mesh_vertex:
                    loc = v.dxf.location
                    verts.append((float(loc.x), float(loc.y), float(loc.z)))
            for rec in recs:
                if len(rec) >= 3 and all(0 <= i < len(verts) for i in rec):
                    add_poly(layer, [verts[i] for i in rec])
        elif dxftype == "MESH":
            with ent.edit_data() as mesh_data:
                verts = [(float(v[0]), float(v[1]), float(v[2])) for v in mesh_data.vertices]
                for face_idx in mesh_data.faces:
                    if len(face_idx) >= 3:
                        add_poly(layer, [verts[i] for i in face_idx])

    return tris


def _transform_tris(
    tris: List[Tuple[str, np.ndarray]],
    scale_to_in: float,
    origin: Tuple[float, float, float],
    rotate_z_deg: float,
) -> List[Tuple[str, np.ndarray]]:
    """Shift by origin (in input units), rotate around Z, and scale to inches."""
    ox, oy, oz = origin
    rad = math.radians(rotate_z_deg)
    c, s = math.cos(rad), math.sin(rad)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    shift = np.array([ox, oy, oz], dtype=float)

    out: List[Tuple[str, np.ndarray]] = []
    for layer, tri in tris:
        pts = (tri - shift) @ rot.T * scale_to_in
        out.append((layer, pts))
    return out


def merge_coplanar(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    in_units: Optional[str] = None,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotate_z_deg: float = 0.0,
    layer_map: Optional[Dict[str, str]] = None,
    normal_tol_deg: float = 1.0,
    plane_tol_in: float = 0.25,
    simplify_tol_in: float = 0.05,
    flip_normals: bool = False,
) -> Dict[str, int]:
    """Merge coplanar triangles in `input_path` and save a clean EASE model to `output_path`."""
    src = Path(input_path)
    tmp_ctx = None
    try:
        if src.suffix.lower() == ".dwg":
            dxf_src, tmp_ctx = _convert_dwg_to_temp_dxf(src)
        else:
            dxf_src = src

        doc = ezdxf.readfile(str(dxf_src))
        if in_units is None:
            ins = int(doc.header.get("$INSUNITS", 1))
            in_units = INSUNITS_TO_UNIT.get(ins, "in")
        scale_to_in = UNIT_TO_INCHES[in_units.lower()]

        raw_tris = _extract_raw_triangles(doc)
        if not raw_tris:
            raise ValueError(f"No 3DFACE, MESH, or POLYLINE polyface geometry found in {src}")

        lmap = {k.upper(): v.upper() for k, v in (layer_map or {}).items()}
        mapped_tris = [(lmap.get(layer.upper(), layer.upper()), tri) for layer, tri in raw_tris]
        tris_in = _transform_tris(mapped_tris, scale_to_in, origin, rotate_z_deg)

        # Group coplanar triangles by (layer, plane cluster)
        cos_tol = math.cos(math.radians(normal_tol_deg))
        clusters: List[Dict] = []

        for layer, tri in tris_in:
            if flip_normals:
                tri = tri[[0, 2, 1]]
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            n_len = float(np.linalg.norm(n))
            if n_len < 1e-8:
                continue
            n = n / n_len
            d = float(np.dot(n, tri[0]))

            matched = None
            for cl in clusters:
                if cl["layer"] != layer:
                    continue
                if float(np.dot(cl["normal"], n)) >= cos_tol and abs(cl["d"] - d) <= plane_tol_in:
                    matched = cl
                    break
            if matched is None:
                clusters.append({"layer": layer, "normal": n, "d": d, "tris": [tri]})
            else:
                matched["tris"].append(tri)

        # Build clean RoomModel in inches
        model = RoomModel(units="in")
        for cl in clusters:
            n = cl["normal"]
            u, v = _plane_basis(n)
            ref_origin = cl["d"] * n

            polys_2d = []
            for tri in cl["tris"]:
                pts_2d = [
                    (float(np.dot(p - ref_origin, u)), float(np.dot(p - ref_origin, v)))
                    for p in tri
                ]
                poly = Polygon(pts_2d)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if poly.area > 1e-4:
                    polys_2d.append(poly)

            if not polys_2d:
                continue

            merged = unary_union(polys_2d)
            if simplify_tol_in > 0:
                merged = merged.simplify(simplify_tol_in, preserve_topology=True)

            def to_3d(pt_2d: Tuple[float, float]) -> Tuple[float, float, float]:
                p = ref_origin + pt_2d[0] * u + pt_2d[1] * v
                return (float(p[0]), float(p[1]), float(p[2]))

            poly_list: List[Polygon] = []
            if isinstance(merged, Polygon):
                poly_list = [merged]
            elif isinstance(merged, MultiPolygon):
                poly_list = list(merged.geoms)
            elif hasattr(merged, "geoms"):
                poly_list = [g for g in merged.geoms if isinstance(g, Polygon)]

            for poly in poly_list:
                if poly.area < 1e-3:
                    continue
                ext_2d = list(poly.exterior.coords)[:-1]
                if _signed_area_2d(ext_2d) < 0:
                    ext_2d.reverse()
                outer_3d = _clean_ring_3d([to_3d(p) for p in ext_2d])
                if len(outer_3d) < 3:
                    continue
                if float(np.dot(_newell_normal(outer_3d), n)) < 0:
                    outer_3d.reverse()

                holes_3d = []
                for interior in poly.interiors:
                    h_2d = list(interior.coords)[:-1]
                    if _signed_area_2d(h_2d) > 0:
                        h_2d.reverse()
                    h_3d = _clean_ring_3d([to_3d(p) for p in h_2d])
                    if len(h_3d) >= 3:
                        holes_3d.append(h_3d)

                model.faces.append(Face(outer=outer_3d, layer=cl["layer"], holes=holes_3d))

        model.save(output_path, weld=True, require_dwg=False)
        return {
            "input_triangles": len(raw_tris),
            "output_faces": len(model.faces),
            "plane_clusters": len(clusters),
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _parse_layer_map(spec: Optional[str]) -> Dict[str, str]:
    if not spec:
        return {}
    p = Path(spec)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    mapping: Dict[str, str] = {}
    for pair in spec.split(","):
        if "=" in pair:
            k, v = pair.split("=", 1)
            mapping[k.strip()] = v.strip()
    return mapping


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge coplanar 3DFACE/mesh triangles into a clean one-face-per-surface EASE room model."
    )
    parser.add_argument("input", help="Input DXF or DWG file (triangle soup)")
    parser.add_argument("output", help="Output DXF or DWG path")
    parser.add_argument("--in-units", choices=["in", "ft", "m", "cm", "mm"], help="Override input file units")
    parser.add_argument("--origin", default="0,0,0", help="New origin x,y,z in input units (default: 0,0,0)")
    parser.add_argument("--rotate-z", type=float, default=0.0, help="Z-axis rotation in degrees after shifting origin")
    parser.add_argument("--layer-map", help="JSON file or comma-separated Old=New pairs")
    parser.add_argument("--flip-normals", action="store_true", help="Flip all triangle normals (e.g. outward -> inward)")
    args = parser.parse_args(argv)

    ox, oy, oz = (float(x.strip()) for x in args.origin.split(","))
    stats = merge_coplanar(
        args.input,
        args.output,
        in_units=args.in_units,
        origin=(ox, oy, oz),
        rotate_z_deg=args.rotate_z,
        layer_map=_parse_layer_map(args.layer_map),
        flip_normals=args.flip_normals,
    )
    print(
        f"Merged {stats['input_triangles']} input triangles into "
        f"{stats['output_faces']} clean polyfaces ({stats['plane_clusters']} planes) -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
