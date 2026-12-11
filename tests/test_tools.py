"""Tests for inspect_cad.py, skp_to_dxf.py, and merge_coplanar.py edge cases."""

from pathlib import Path
import sys

import ezdxf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from inspect_cad import _extract_2d_segments, _format_dimension_text
from merge_coplanar import merge_coplanar
from skp_to_dxf import convert_obj_to_dxf


def test_inspect_cad_mirrored_lwpolyline_wcs():
    """Mirrored LWPOLYLINE (extrusion=(0,0,-1)) must extract WCS X coordinates."""
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 2  # feet
    msp = doc.modelspace()
    msp.add_lwpolyline([(10, 0), (20, 0)], dxfattribs={"layer": "A-WALL", "extrusion": (0, 0, -1)})
    segs = _extract_2d_segments(msp, scale_ft=1.0)
    assert len(segs) == 1
    _, a, b = segs[0]
    # Under extrusion=(0,0,-1), OCS +X maps to WCS -X
    assert abs(a[0] - (-10.0)) < 1e-4
    assert abs(b[0] - (-20.0)) < 1e-4


def test_inspect_cad_dimension_placeholder_expansion():
    doc = ezdxf.new("R2018")
    msp = doc.modelspace()
    dim = msp.add_linear_dim(base=(0, 5), p1=(0, 0), p2=(240, 0), text="<> CLEAR")
    dim.render()
    formatted = _format_dimension_text(dim.dimension, scale_ft=1.0 / 12.0)
    assert "<>" not in formatted
    assert "20.00 ft" in formatted


def test_obj_multiword_layer_and_concave_face(tmp_path: Path):
    obj = tmp_path / "l_shape.obj"
    obj.write_text(
        "usemtl Acoustic Panel\n"
        "v 0 0 0\n"
        "v 10 0 0\n"
        "v 10 5 0\n"
        "v 5 5 0\n"
        "v 5 10 0\n"
        "v 0 10 0\n"
        "f 1 2 3 4 5 6\n",
        encoding="utf-8",
    )
    out_dxf = tmp_path / "out.dxf"
    n_tris = convert_obj_to_dxf(obj, out_dxf, scale_to_in=12.0)
    assert n_tris == 4
    doc = ezdxf.readfile(str(out_dxf))
    layers = {e.dxf.layer for e in doc.modelspace()}
    assert "ACOUSTIC PANEL" in layers


def test_merge_coplanar_explodes_insert_and_large_offset(tmp_path: Path):
    """INSERT blocks at large offsets (500 ft) must merge cleanly without shattering."""
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 2  # feet
    blk = doc.blocks.new("WALL_BLK")
    blk.add_3dface([(0, 0, 0), (10, 0, 0), (10, 0, 10), (0, 0, 0)], dxfattribs={"layer": "WALLS"})
    blk.add_3dface([(0, 0, 0), (10, 0, 10), (0, 0, 10), (0, 0, 0)], dxfattribs={"layer": "WALLS"})
    doc.modelspace().add_blockref("WALL_BLK", (500, 500, 0))

    raw = tmp_path / "blk.dxf"
    out = tmp_path / "merged.dxf"
    doc.saveas(str(raw))

    stats = merge_coplanar(raw, out, in_units="ft", origin=(500, 500, 0))
    assert stats["input_triangles"] == 2
    assert stats["output_faces"] == 1
