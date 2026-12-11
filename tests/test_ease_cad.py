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
    m.prism([(-20, 0), (20, 0), (20, 18), (-20, 18)], z_bottom=0.0, z_top=3.0, layer="STAGE")
    m.audience([(-22, -56), (22, -56), (22, -4), (-22, -4)], z=0.0, layer="AUDIENCE")

    dxf_path = tmp_path / "template.dxf"
    m.save_dxf(dxf_path)

    report = check_model(dxf_path)
    assert report.passed, f"Template failed: {report.errors}"
    assert report.open_edges == 0
    assert report.flipped_edges == 0
