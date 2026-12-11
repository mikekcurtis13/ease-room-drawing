"""Convert SketchUp (.skp) or exported Wavefront (.obj) geometry to DXF for EASE.

Supports two paths:
1. Direct `.skp` reading via the SketchUp C API shared library (`SketchUpAPI`),
   with explicit ctypes ABI prototypes and recursive Group/ComponentInstance
   transform traversal.
2. Direct `.obj` mesh conversion (exported from SketchUp Free/Pro, Blender,
   Rhino, or Revit via File > Export > 3D Model > OBJ) into DXF 3DFACEs with
   concave polygon ear-clipping and full multi-word layer/material names.

After conversion, run `scripts/merge_coplanar.py` to collapse triangles into
clean one-face-per-surface POLYLINE polyfaces and align the EASE origin.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import os
import platform
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import ezdxf
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ease_cad import _newell_normal, _plane_basis, _signed_area_2d, triangulate_polygon_2d


def find_sketchup_api() -> Optional[Path]:
    """Locate SketchUp C API library if installed."""
    env = os.environ.get("SKETCHUP_SDK_LIB")
    if env:
        p = Path(env).expanduser()
        if p.is_file():
            return p

    system = platform.system()
    candidates: List[Path] = []
    if system == "Darwin":
        for match in sorted(
            glob.glob("/Applications/SketchUp*/SketchUp.app/Contents/Frameworks/SketchUpAPI.framework/SketchUpAPI"),
            reverse=True,
        ):
            candidates.append(Path(match))
        candidates.append(Path("/Library/Frameworks/SketchUpAPI.framework/SketchUpAPI"))
    elif system == "Windows":
        for root in (
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        ):
            if root:
                candidates.extend(sorted(Path(root).glob("SketchUp/SketchUp */SketchUpAPI.dll"), reverse=True))
    for c in candidates:
        if c.is_file():
            return c
    return None


def _sanitize_layer(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("_", "-", " ") else "_" for ch in name).strip()
    return cleaned.upper() or "WALLS"


def convert_obj_to_dxf(obj_path: Path, out_dxf: Path, scale_to_in: float = 1.0) -> int:
    """Convert a Wavefront .obj file to a DXF of 3DFACEs (handles concave faces & multi-word layers)."""
    verts: List[Tuple[float, float, float]] = []
    cur_layer = "WALLS"

    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 1
    msp = doc.modelspace()
    face_count = 0

    for line_no, raw in enumerate(obj_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            verts.append(
                (
                    float(parts[1]) * scale_to_in,
                    float(parts[2]) * scale_to_in,
                    float(parts[3]) * scale_to_in,
                )
            )
        elif tag in ("g", "o", "usemtl") and len(parts) >= 2:
            cur_layer = _sanitize_layer(" ".join(parts[1:]))
            if cur_layer not in doc.layers:
                doc.layers.add(cur_layer)
        elif tag == "f" and len(parts) >= 4:
            idxs = []
            for tok in parts[1:]:
                vi = int(tok.split("/")[0])
                resolved = vi - 1 if vi > 0 else len(verts) + vi
                if resolved < 0 or resolved >= len(verts):
                    raise ValueError(
                        f"{obj_path.name}:{line_no}: vertex index {vi} out of range (have {len(verts)} vertices)."
                    )
                idxs.append(resolved)

            poly_pts = [verts[i] for i in idxs]
            if len(poly_pts) == 3:
                msp.add_3dface([poly_pts[0], poly_pts[1], poly_pts[2], poly_pts[2]], dxfattribs={"layer": cur_layer})
                face_count += 1
            else:
                try:
                    n = _newell_normal(poly_pts)
                    u, v = _plane_basis(n)
                    orig = np.asarray(poly_pts, dtype=float).mean(axis=0)
                    pts_2d = [(float((np.array(p) - orig) @ u), float((np.array(p) - orig) @ v)) for p in poly_pts]
                    rev = False
                    if _signed_area_2d(pts_2d) < 0:
                        pts_2d.reverse()
                        rev = True
                    tris = triangulate_polygon_2d(pts_2d)
                    for i0, i1, i2 in tris:
                        if rev:
                            m = len(poly_pts) - 1
                            i0, i1, i2 = m - i0, m - i1, m - i2
                        p0, p1, p2 = poly_pts[i0], poly_pts[i1], poly_pts[i2]
                        msp.add_3dface([p0, p1, p2, p2], dxfattribs={"layer": cur_layer})
                        face_count += 1
                except Exception:
                    for i in range(1, len(poly_pts) - 1):
                        p0, p1, p2 = poly_pts[0], poly_pts[i], poly_pts[i + 1]
                        msp.add_3dface([p0, p1, p2, p2], dxfattribs={"layer": cur_layer})
                        face_count += 1

    out_dxf.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(out_dxf))
    return face_count


class _SUPoint3D(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double)]


class _SUTransformation(ctypes.Structure):
    _fields_ = [("values", ctypes.c_double * 16)]


def _configure_su_prototypes(lib: ctypes.CDLL) -> None:
    """Declare explicit ctypes argtypes/restype to prevent 64-bit pointer truncation."""
    c_res = ctypes.c_int
    c_vp = ctypes.c_void_p
    c_vpp = ctypes.POINTER(ctypes.c_void_p)
    c_sz = ctypes.c_size_t
    c_szp = ctypes.POINTER(ctypes.c_size_t)

    lib.SUInitialize.argtypes = []
    lib.SUInitialize.restype = None
    lib.SUTerminate.argtypes = []
    lib.SUTerminate.restype = None

    lib.SUModelCreateFromFile.argtypes = [c_vpp, ctypes.c_char_p]
    lib.SUModelCreateFromFile.restype = c_res
    lib.SUModelRelease.argtypes = [c_vpp]
    lib.SUModelRelease.restype = c_res
    lib.SUModelGetEntities.argtypes = [c_vp, c_vpp]
    lib.SUModelGetEntities.restype = c_res

    lib.SUEntitiesGetNumFaces.argtypes = [c_vp, c_szp]
    lib.SUEntitiesGetNumFaces.restype = c_res
    lib.SUEntitiesGetFaces.argtypes = [c_vp, c_sz, c_vpp, c_szp]
    lib.SUEntitiesGetFaces.restype = c_res

    lib.SUEntitiesGetNumGroups.argtypes = [c_vp, c_szp]
    lib.SUEntitiesGetNumGroups.restype = c_res
    lib.SUEntitiesGetGroups.argtypes = [c_vp, c_sz, c_vpp, c_szp]
    lib.SUEntitiesGetGroups.restype = c_res
    lib.SUGroupGetEntities.argtypes = [c_vp, c_vpp]
    lib.SUGroupGetEntities.restype = c_res
    lib.SUGroupGetTransform.argtypes = [c_vp, ctypes.POINTER(_SUTransformation)]
    lib.SUGroupGetTransform.restype = c_res

    lib.SUEntitiesGetNumInstances.argtypes = [c_vp, c_szp]
    lib.SUEntitiesGetNumInstances.restype = c_res
    lib.SUEntitiesGetInstances.argtypes = [c_vp, c_sz, c_vpp, c_szp]
    lib.SUEntitiesGetInstances.restype = c_res
    lib.SUComponentInstanceGetDefinition.argtypes = [c_vp, c_vpp]
    lib.SUComponentInstanceGetDefinition.restype = c_res
    lib.SUComponentInstanceGetTransform.argtypes = [c_vp, ctypes.POINTER(_SUTransformation)]
    lib.SUComponentInstanceGetTransform.restype = c_res
    lib.SUComponentDefinitionGetEntities.argtypes = [c_vp, c_vpp]
    lib.SUComponentDefinitionGetEntities.restype = c_res

    lib.SUMeshHelperCreate.argtypes = [c_vpp, c_vp]
    lib.SUMeshHelperCreate.restype = c_res
    lib.SUMeshHelperRelease.argtypes = [c_vpp]
    lib.SUMeshHelperRelease.restype = c_res
    lib.SUMeshHelperGetNumVertices.argtypes = [c_vp, c_szp]
    lib.SUMeshHelperGetNumVertices.restype = c_res
    lib.SUMeshHelperGetNumTriangles.argtypes = [c_vp, c_szp]
    lib.SUMeshHelperGetNumTriangles.restype = c_res
    lib.SUMeshHelperGetVertices.argtypes = [c_vp, c_sz, ctypes.POINTER(_SUPoint3D), c_szp]
    lib.SUMeshHelperGetVertices.restype = c_res
    lib.SUMeshHelperGetVertexIndices.argtypes = [c_vp, c_sz, c_szp, c_szp]
    lib.SUMeshHelperGetVertexIndices.restype = c_res


def _su_mat(tr: _SUTransformation) -> np.ndarray:
    """Convert SketchUp column-major 16-double transform to 4x4 numpy matrix."""
    return np.array(list(tr.values), dtype=float).reshape((4, 4), order="F")


def _apply_mat(mat: np.ndarray, pt: Tuple[float, float, float]) -> Tuple[float, float, float]:
    v = mat @ np.array([pt[0], pt[1], pt[2], 1.0], dtype=float)
    w = v[3] if abs(v[3]) > 1e-12 else 1.0
    return (float(v[0] / w), float(v[1] / w), float(v[2] / w))


def convert_skp_via_api(skp_path: Path, out_dxf: Path) -> int:
    """Read a SketchUp .skp file (including nested Groups/Components) via SketchUp C API."""
    api_path = find_sketchup_api()
    if api_path is None:
        raise RuntimeError(
            "SketchUp C API library (SketchUpAPI) was not found.\n"
            "Options:\n"
            "  1. Set SKETCHUP_SDK_LIB to your SketchUpAPI.dll / SketchUpAPI.framework binary.\n"
            "  2. Or export the model from SketchUp as 3D DXF/DWG or OBJ, then pass the .obj\n"
            "     to `skp_to_dxf.py` or pass the .dxf directly to `scripts/merge_coplanar.py`."
        )

    if platform.system() == "Windows" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(api_path.parent))

    lib = ctypes.CDLL(str(api_path))
    _configure_su_prototypes(lib)
    lib.SUInitialize()
    model = ctypes.c_void_p()
    try:
        res = lib.SUModelCreateFromFile(ctypes.byref(model), str(skp_path).encode("utf-8"))
        if res != 0 or not model.value:
            raise RuntimeError(f"SketchUpAPI SUModelCreateFromFile failed with error code {res}.")

        root_entities = ctypes.c_void_p()
        if lib.SUModelGetEntities(model, ctypes.byref(root_entities)) != 0:
            raise RuntimeError("SketchUpAPI SUModelGetEntities failed.")

        doc = ezdxf.new("R2018")
        doc.header["$INSUNITS"] = 1  # SketchUp internal units are inches
        msp = doc.modelspace()
        written = 0

        def walk_entities(entities_handle: ctypes.c_void_p, xform: np.ndarray, depth: int = 0) -> None:
            nonlocal written
            if depth > 16 or not entities_handle.value:
                return

            # 1. Faces at this level
            num_faces = ctypes.c_size_t(0)
            if lib.SUEntitiesGetNumFaces(entities_handle, ctypes.byref(num_faces)) == 0 and num_faces.value > 0:
                faces_arr = (ctypes.c_void_p * num_faces.value)()
                got = ctypes.c_size_t(0)
                if lib.SUEntitiesGetFaces(entities_handle, num_faces.value, faces_arr, ctypes.byref(got)) == 0:
                    for i in range(got.value):
                        mesh = ctypes.c_void_p()
                        if lib.SUMeshHelperCreate(ctypes.byref(mesh), ctypes.c_void_p(faces_arr[i])) != 0 or not mesh.value:
                            continue
                        try:
                            nv = ctypes.c_size_t(0)
                            nt = ctypes.c_size_t(0)
                            if (
                                lib.SUMeshHelperGetNumVertices(mesh, ctypes.byref(nv)) != 0
                                or lib.SUMeshHelperGetNumTriangles(mesh, ctypes.byref(nt)) != 0
                                or nv.value == 0
                                or nt.value == 0
                            ):
                                continue
                            pts = (_SUPoint3D * nv.value)()
                            idx = (ctypes.c_size_t * (nt.value * 3))()
                            got_v = ctypes.c_size_t(0)
                            got_i = ctypes.c_size_t(0)
                            if (
                                lib.SUMeshHelperGetVertices(mesh, nv.value, pts, ctypes.byref(got_v)) != 0
                                or lib.SUMeshHelperGetVertexIndices(mesh, nt.value * 3, idx, ctypes.byref(got_i)) != 0
                            ):
                                continue
                            for t in range(nt.value):
                                a, b, c = idx[t * 3], idx[t * 3 + 1], idx[t * 3 + 2]
                                pa = _apply_mat(xform, (pts[a].x, pts[a].y, pts[a].z))
                                pb = _apply_mat(xform, (pts[b].x, pts[b].y, pts[b].z))
                                pc = _apply_mat(xform, (pts[c].x, pts[c].y, pts[c].z))
                                msp.add_3dface([pa, pb, pc, pc], dxfattribs={"layer": "SKETCHUP"})
                                written += 1
                        finally:
                            lib.SUMeshHelperRelease(ctypes.byref(mesh))

            # 2. Nested Groups
            num_groups = ctypes.c_size_t(0)
            if lib.SUEntitiesGetNumGroups(entities_handle, ctypes.byref(num_groups)) == 0 and num_groups.value > 0:
                groups_arr = (ctypes.c_void_p * num_groups.value)()
                got_g = ctypes.c_size_t(0)
                if lib.SUEntitiesGetGroups(entities_handle, num_groups.value, groups_arr, ctypes.byref(got_g)) == 0:
                    for i in range(got_g.value):
                        g_handle = ctypes.c_void_p(groups_arr[i])
                        tr = _SUTransformation()
                        sub_ent = ctypes.c_void_p()
                        if (
                            lib.SUGroupGetTransform(g_handle, ctypes.byref(tr)) == 0
                            and lib.SUGroupGetEntities(g_handle, ctypes.byref(sub_ent)) == 0
                        ):
                            walk_entities(sub_ent, xform @ _su_mat(tr), depth + 1)

            # 3. Nested ComponentInstances
            num_inst = ctypes.c_size_t(0)
            if lib.SUEntitiesGetNumInstances(entities_handle, ctypes.byref(num_inst)) == 0 and num_inst.value > 0:
                inst_arr = (ctypes.c_void_p * num_inst.value)()
                got_inst = ctypes.c_size_t(0)
                if lib.SUEntitiesGetInstances(entities_handle, num_inst.value, inst_arr, ctypes.byref(got_inst)) == 0:
                    for i in range(got_inst.value):
                        inst_h = ctypes.c_void_p(inst_arr[i])
                        tr = _SUTransformation()
                        defn = ctypes.c_void_p()
                        sub_ent = ctypes.c_void_p()
                        if (
                            lib.SUComponentInstanceGetTransform(inst_h, ctypes.byref(tr)) == 0
                            and lib.SUComponentInstanceGetDefinition(inst_h, ctypes.byref(defn)) == 0
                            and lib.SUComponentDefinitionGetEntities(defn, ctypes.byref(sub_ent)) == 0
                        ):
                            walk_entities(sub_ent, xform @ _su_mat(tr), depth + 1)

        walk_entities(root_entities, np.eye(4, dtype=float))
        if written == 0:
            raise RuntimeError("No face geometry found in SketchUp model.")

        out_dxf.parent.mkdir(parents=True, exist_ok=True)
        doc.saveas(str(out_dxf))
        return written
    finally:
        if model.value:
            lib.SUModelRelease(ctypes.byref(model))
        lib.SUTerminate()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Convert SketchUp (.skp) or Wavefront (.obj) to raw DXF.")
    parser.add_argument("input", help="Input .skp or .obj file")
    parser.add_argument("output", help="Output .dxf file (then run merge_coplanar.py)")
    parser.add_argument("--obj-units", choices=["in", "ft", "m"], default="in", help="Units of .obj file (default: in)")
    args = parser.parse_args(argv)

    src = Path(args.input)
    out = Path(args.output)
    ext = src.suffix.lower()
    if ext == ".obj":
        scale = {"in": 1.0, "ft": 12.0, "m": 39.37007874015748}[args.obj_units]
        n = convert_obj_to_dxf(src, out, scale_to_in=scale)
        print(f"Converted {n} triangles from {src.name} -> {out}")
        print(f"Next step: python scripts/merge_coplanar.py {out} clean_room.dwg")
        return 0
    if ext == ".skp":
        n = convert_skp_via_api(src, out)
        print(f"Converted {n} triangles from {src.name} -> {out}")
        print(f"Next step: python scripts/merge_coplanar.py {out} clean_room.dwg")
        return 0
    print(f"Unsupported input extension '{ext}'. Expected .skp or .obj.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
