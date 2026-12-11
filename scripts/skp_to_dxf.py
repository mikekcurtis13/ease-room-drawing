"""Convert SketchUp (.skp) or exported Wavefront (.obj) geometry to DXF for EASE.

Supports two paths:
1. Direct `.skp` reading via the SketchUp C API shared library (`SketchUpAPI`),
   when installed (set `SKETCHUP_SDK_LIB` or place `SketchUpAPI.dll` /
   `SketchUpAPI.framework` in a standard location).
2. Direct `.obj` mesh conversion (exported from SketchUp Free/Pro via
   File > Export > 3D Model > OBJ) into DXF 3DFACEs ready for `merge_coplanar.py`.

After conversion, run `scripts/merge_coplanar.py` to collapse triangles into
clean one-face-per-surface POLYLINE polyfaces and align the EASE origin.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import platform
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import ezdxf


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
        candidates.extend(
            [
                Path("/Applications/SketchUp 2025/SketchUp.app/Contents/Frameworks/SketchUpAPI.framework/SketchUpAPI"),
                Path("/Applications/SketchUp 2024/SketchUp.app/Contents/Frameworks/SketchUpAPI.framework/SketchUpAPI"),
                Path("/Library/Frameworks/SketchUpAPI.framework/SketchUpAPI"),
            ]
        )
    elif system == "Windows":
        for root in (
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        ):
            if root:
                candidates.extend(Path(root).glob("SketchUp/SketchUp */SketchUpAPI.dll"))
    for c in candidates:
        if c.is_file():
            return c
    return None


def convert_obj_to_dxf(obj_path: Path, out_dxf: Path, scale_to_in: float = 1.0) -> int:
    """Convert a Wavefront .obj file (e.g. exported from SketchUp) to a DXF of 3DFACEs."""
    verts: List[Tuple[float, float, float]] = []
    cur_layer = "WALLS"

    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 1
    msp = doc.modelspace()
    face_count = 0

    for raw in obj_path.read_text(encoding="utf-8", errors="replace").splitlines():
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
            cur_layer = "".join(ch if ch.isalnum() or ch in ("_", "-", " ") else "_" for ch in parts[1]).upper()
            if cur_layer not in doc.layers:
                doc.layers.add(cur_layer)
        elif tag == "f" and len(parts) >= 4:
            idxs = []
            for tok in parts[1:]:
                vi = int(tok.split("/")[0])
                idxs.append(vi - 1 if vi > 0 else len(verts) + vi)
            # Fan-triangulate polygons with >3 vertices
            for i in range(1, len(idxs) - 1):
                p0, p1, p2 = verts[idxs[0]], verts[idxs[i]], verts[idxs[i + 1]]
                msp.add_3dface([p0, p1, p2, p2], dxfattribs={"layer": cur_layer})
                face_count += 1

    out_dxf.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(out_dxf))
    return face_count


def convert_skp_via_api(skp_path: Path, out_dxf: Path) -> int:
    """Read a SketchUp .skp file using the SketchUp C API (SketchUpAPI)."""
    api_path = find_sketchup_api()
    if api_path is None:
        raise RuntimeError(
            "SketchUp C API library (SketchUpAPI) was not found.\n"
            "Options:\n"
            "  1. Set SKETCHUP_SDK_LIB to your SketchUpAPI.dll / SketchUpAPI.framework binary.\n"
            "  2. Or export the model from SketchUp as 3D DXF/DWG or OBJ, then pass the .obj\n"
            "     to `skp_to_dxf.py` or pass the .dxf directly to `scripts/merge_coplanar.py`."
        )

    lib = ctypes.CDLL(str(api_path))
    lib.SUInitialize()
    try:
        model = ctypes.c_void_p()
        res = lib.SUModelCreateFromFile(ctypes.byref(model), str(skp_path).encode("utf-8"))
        if res != 0:
            raise RuntimeError(f"SketchUpAPI SUModelCreateFromFile failed with error code {res}.")

        entities = ctypes.c_void_p()
        lib.SUModelGetEntities(model, ctypes.byref(entities))

        num_faces = ctypes.c_size_t(0)
        lib.SUEntitiesGetNumFaces(entities, ctypes.byref(num_faces))
        if num_faces.value == 0:
            lib.SUModelRelease(ctypes.byref(model))
            raise RuntimeError(
                "No top-level faces found in SketchUp model (geometry may be nested in "
                "groups/components — explode in SketchUp or export to 3D DXF/OBJ)."
            )

        faces_arr = (ctypes.c_void_p * num_faces.value)()
        got = ctypes.c_size_t(0)
        lib.SUEntitiesGetFaces(entities, num_faces.value, faces_arr, ctypes.byref(got))

        class SUPoint3D(ctypes.Structure):
            _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double)]

        doc = ezdxf.new("R2018")
        doc.header["$INSUNITS"] = 1  # SketchUp internal units are inches
        msp = doc.modelspace()
        written = 0

        for i in range(got.value):
            mesh = ctypes.c_void_p()
            if lib.SUMeshHelperCreate(ctypes.byref(mesh), faces_arr[i]) != 0:
                continue
            try:
                nv = ctypes.c_size_t(0)
                nt = ctypes.c_size_t(0)
                lib.SUMeshHelperGetNumVertices(mesh, ctypes.byref(nv))
                lib.SUMeshHelperGetNumTriangles(mesh, ctypes.byref(nt))
                if nv.value == 0 or nt.value == 0:
                    continue
                pts = (SUPoint3D * nv.value)()
                idx = (ctypes.c_size_t * (nt.value * 3))()
                got_v = ctypes.c_size_t(0)
                got_i = ctypes.c_size_t(0)
                lib.SUMeshHelperGetVertices(mesh, nv.value, pts, ctypes.byref(got_v))
                lib.SUMeshHelperGetVertexIndices(mesh, nt.value * 3, idx, ctypes.byref(got_i))
                for t in range(nt.value):
                    a, b, c = idx[t * 3], idx[t * 3 + 1], idx[t * 3 + 2]
                    pa = (pts[a].x, pts[a].y, pts[a].z)
                    pb = (pts[b].x, pts[b].y, pts[b].z)
                    pc = (pts[c].x, pts[c].y, pts[c].z)
                    msp.add_3dface([pa, pb, pc, pc], dxfattribs={"layer": "SKETCHUP"})
                    written += 1
            finally:
                lib.SUMeshHelperRelease(ctypes.byref(mesh))

        lib.SUModelRelease(ctypes.byref(model))
        out_dxf.parent.mkdir(parents=True, exist_ok=True)
        doc.saveas(str(out_dxf))
        return written
    finally:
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
