"""Tests for ease_cad.py room builder (gabled room, L-shaped room, insets, welding)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "examples"))

from check_model import check_model
from ease_cad import RoomModel
from build_example_room import build_example


def test_gabled_room_with_stage_glass_inset_and_audience(tmp_path: Path):
    dxf_path = build_example(tmp_path)
    preview = tmp_path / "preview.png"
    report = check_model(dxf_path, preview_path=preview)

    assert report.passed, f"Expected PASS, got errors: {report.errors}"
    assert report.units_ok
    assert report.three_d_face_count == 0
    assert report.non_planar_faces == 0
    assert report.open_edges == 0
    assert report.flipped_edges == 0
    assert "GLASS" in report.layer_counts
    assert "STAGE" in report.layer_counts
    assert "AUDIENCE" in report.layer_counts
    assert "approximate" in report.volume_note
    assert preview.is_file() and preview.stat().st_size > 1000


def test_l_shaped_concave_room_walls_around(tmp_path: Path):
    """Concave L-shaped room must orient every wall inward without flipped edges."""
    m = RoomModel(units="ft")
    # L-shaped room: 60x40 minus a 30x20 notch
    l_outline = [
        (-30.0, -40.0),
        (30.0, -40.0),
        (30.0, -20.0),
        (0.0, -20.0),
        (0.0, 0.0),
        (-30.0, 0.0),
    ]
    height = 16.0
    m.floor(l_outline, z=0.0, layer="FLOOR")
    m.ceiling(l_outline, z=height, layer="CEILING")
    m.walls_around(l_outline, z_bottom=0.0, z_top=height, layer="WALLS")

    dxf_path = tmp_path / "l_room.dxf"
    m.save_dxf(dxf_path)

    report = check_model(dxf_path)
    assert report.passed, f"L-shaped room failed: {report.errors}"
    assert report.flipped_edges == 0
    assert report.open_edges == 0
    assert not report.inverted_shell
    # Exact area = (60*20) + (30*20) = 1800 ft^2; volume = 1800 * 16 = 28,800 ft^3
    assert report.volume_ft3 is not None
    assert abs(report.volume_ft3 - 28800.0) < 5.0


def test_skill_md_template_builds_closed_passing_model(tmp_path: Path):
    m = RoomModel(units="ft")
    outline = [(-25, -60), (25, -60), (25, 18), (-25, 18)]

    def roof_z(x, y):
        return 24.0 - (6.0 / 25.0) * abs(x)

    m.floor(outline, z=0.0, layer="FLOOR")
    m.walls_around(outline, z_bottom=0.0, z_top=roof_z, layer="WALLS", ridge_x=0.0)
    m.ceiling([(-25, -60), (0, -60), (0, 18), (-25, 18)], z=roof_z, layer="CEILING")
    m.ceiling([(0, -60), (25, -60), (25, 18), (0, 18)], z=roof_z, layer="CEILING")
    m.prism([(-20, 0), (20, 0), (20, 18), (-20, 18)], z_bottom=0.0, z_top=3.0, layer="STAGE", skip_sides=[2])
    m.audience([(-22, -56), (22, -56), (22, -4), (-22, -4)], z=0.0, layer="AUDIENCE")

    dxf_path = tmp_path / "template.dxf"
    m.save_dxf(dxf_path)

    report = check_model(dxf_path)
    assert report.passed, f"Template failed: {report.errors}"
    assert report.open_edges == 0
    assert report.flipped_edges == 0
    assert report.overlapping_faces == 0
    assert report.non_manifold_edges == 0


def _polyface_area_ft2(entity) -> float:
    import numpy as np
    from check_model import _extract_polyface

    ef = _extract_polyface(entity)
    assert ef is not None
    arr = np.asarray(ef.vertices, dtype=float) / 12.0
    area = 0.0
    for i0, i1, i2 in ef.triangles:
        area += 0.5 * float(np.linalg.norm(np.cross(arr[i1] - arr[i0], arr[i2] - arr[i0])))
    return area


def test_multi_hole_stacked_windows_exact_area_and_audit(tmp_path: Path):
    """Two stacked 4x1 ft windows in a 10x10 ft wall must yield exactly 92 ft^2 WALLS + 8 ft^2 GLASS."""
    import ezdxf

    m = RoomModel(units="ft")
    wall_outer = [(0, 0, 0), (10, 0, 0), (10, 0, 10), (0, 0, 10)]
    win1 = [(3, 0, 1), (7, 0, 1), (7, 0, 2), (3, 0, 2)]
    win2 = [(3, 0, 3), (7, 0, 3), (7, 0, 4), (3, 0, 4)]
    m.face_with_insets(wall_outer, "WALLS", [(win1, "GLASS"), (win2, "GLASS")], normal=(0, -1, 0))

    dxf_path = tmp_path / "two_windows.dxf"
    doc = m.to_dxf()
    auditor = doc.audit()
    assert len(auditor.errors) == 0
    doc.saveas(str(dxf_path))

    reloaded = ezdxf.readfile(str(dxf_path))
    walls_area = 0.0
    glass_area = 0.0
    for ent in reloaded.modelspace():
        if ent.dxftype() == "POLYLINE" and ent.is_poly_face_mesh:
            assert ent.dxf.m_count > 0
            assert ent.dxf.n_count > 0
            a = _polyface_area_ft2(ent)
            if ent.dxf.layer == "WALLS":
                walls_area += a
            elif ent.dxf.layer == "GLASS":
                glass_area += a

    assert abs(walls_area - 92.0) < 0.05
    assert abs(glass_area - 8.0) < 0.05


def test_pinch_point_inset_touching_boundary_exact_area():
    """Diamond inset touching bottom edge at a single vertex must conserve area (1000 - 250 = 750 ft^2)."""
    m = RoomModel(units="ft")
    outer = [(0, 0, 0), (40, 0, 0), (40, 0, 25), (0, 0, 25)]
    # Diamond of diagonals 25 x 20 -> area = 250 ft^2, touching (20, 0, 0)
    diamond = [(20, 0, 0), (32.5, 0, 10), (20, 0, 20), (7.5, 0, 10)]
    m.face_with_insets(outer, "WALLS", [(diamond, "ACOUSTIC PANEL")], normal=(0, -1, 0))

    doc = m.to_dxf()
    walls_area = sum(
        _polyface_area_ft2(e)
        for e in doc.modelspace()
        if e.dxftype() == "POLYLINE" and e.dxf.layer == "WALLS"
    )
    assert abs(walls_area - 750.0) < 0.1


def test_concave_quad_triangulated_correctly():
    """Concave boomerang quad must not be fan-triangulated across exterior diagonal."""
    m = RoomModel(units="ft")
    # Boomerang: (0,0), (10,0), (3,3), (0,10) -> area = 0.5*(10*3 + 10*3) = 30 ft^2
    m.floor([(0, 0), (10, 0), (3, 3), (0, 10)], z=0.0, layer="FLOOR")
    doc = m.to_dxf()
    ent = list(doc.modelspace())[0]
    assert abs(_polyface_area_ft2(ent) - 30.0) < 0.05
