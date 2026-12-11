"""Tests for check_model.py QA diagnostics and preview colour rules."""

from pathlib import Path
import sys

import ezdxf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from check_model import check_model, layer_color
from ease_cad import RoomModel


def test_exact_box_volume_and_pass(tmp_path: Path):
    m = RoomModel(units="ft")
    outline = [(-20, -40), (20, -40), (20, 10), (-20, 10)]  # 40 x 50 ft
    m.floor(outline, z=0.0)
    m.ceiling(outline, z=20.0)
    m.walls_around(outline, z_bottom=0.0, z_top=20.0)
    p = tmp_path / "box.dxf"
    m.save_dxf(p)

    rep = check_model(p)
    assert rep.passed
    assert rep.volume_ft3 is not None
    assert abs(rep.volume_ft3 - 40000.0) < 2.0
    assert "exact" in rep.volume_note


def test_open_roof_fails_indoor_passes_outdoor(tmp_path: Path):
    m = RoomModel(units="ft")
    outline = [(-20, -40), (20, -40), (20, 10), (-20, 10)]
    m.floor(outline, z=0.0)
    m.walls_around(outline, z_bottom=0.0, z_top=20.0)
    p = tmp_path / "open.dxf"
    m.save_dxf(p)

    indoor = check_model(p, outdoor=False)
    assert not indoor.passed
    assert indoor.open_edges > 0

    outdoor = check_model(p, outdoor=True)
    assert outdoor.passed


def test_flipped_wall_detected_and_volume_flagged_unreliable(tmp_path: Path):
    m = RoomModel(units="ft")
    outline = [(-10, -10), (10, -10), (10, 10), (-10, 10)]
    m.floor(outline, z=0.0)
    m.ceiling(outline, z=10.0)
    # 3 walls inward, 1 wall intentionally flipped outward
    m.wall((-10, -10), (10, -10), 0.0, 10.0, normal=(0, 1, 0))
    m.wall((10, -10), (10, 10), 0.0, 10.0, normal=(-1, 0, 0))
    m.wall((10, 10), (-10, 10), 0.0, 10.0, normal=(0, -1, 0))
    m.wall((-10, 10), (-10, -10), 0.0, 10.0, normal=(-1, 0, 0))  # FLIPPED!
    p = tmp_path / "flipped.dxf"
    m.save_dxf(p)

    rep = check_model(p)
    assert not rep.passed
    assert rep.flipped_edges == 4
    assert "UNRELIABLE" in rep.volume_note


def test_3dface_rejected(tmp_path: Path):
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 1
    doc.modelspace().add_3dface([(0, 0, 0), (120, 0, 0), (120, 120, 0), (0, 120, 0)], dxfattribs={"layer": "FLOOR"})
    p = tmp_path / "soup.dxf"
    doc.saveas(str(p))

    rep = check_model(p)
    assert not rep.passed
    assert rep.three_d_face_count == 1


def test_floor_and_glass_colors_are_distinct():
    assert layer_color("FLOOR") != layer_color("GLASS")


def test_seam_crack_of_012_in_is_rejected(tmp_path: Path):
    """A wall raised 0.01 ft (0.12 in) off the floor must fail QA as open edges."""
    m = RoomModel(units="ft")
    outline = [(-10, -10), (10, -10), (10, 10), (-10, 10)]
    m.floor(outline, z=0.0)
    m.ceiling(outline, z=10.0)
    m.walls_around(outline, z_bottom=0.01, z_top=10.0)  # 0.12 in gap at floor
    p = tmp_path / "crack.dxf"
    m.save_dxf(p)

    rep = check_model(p)
    assert not rep.passed
    assert rep.open_edges > 0


def test_coplanar_glass_over_solid_wall_is_rejected(tmp_path: Path):
    """Placing GLASS directly on top of a solid WALLS face must fail overlap detection."""
    m = RoomModel(units="ft")
    outline = [(-10, -10), (10, -10), (10, 10), (-10, 10)]
    m.floor(outline, z=0.0)
    m.ceiling(outline, z=10.0)
    m.walls_around(outline, z_bottom=0.0, z_top=10.0)
    # Duplicate coplanar glass overlapping right wall (x=10)
    m.face([(10, -5, 2), (10, 5, 2), (10, 5, 8), (10, -5, 8)], layer="GLASS", normal=(-1, 0, 0))
    p = tmp_path / "overlap.dxf"
    m.save_dxf(p)

    rep = check_model(p)
    assert not rep.passed
    assert rep.overlapping_faces >= 1


def test_non_manifold_three_face_edge_is_rejected(tmp_path: Path):
    """An edge shared by 3 faces must be flagged as non-manifold."""
    m = RoomModel(units="ft")
    outline = [(-10, -10), (10, -10), (10, 10), (-10, 10)]
    m.floor(outline, z=0.0)
    m.ceiling(outline, z=10.0)
    m.walls_around(outline, z_bottom=0.0, z_top=10.0)
    # Add an extra internal baffle sharing the exact top/bottom edges of x=10 wall
    m.wall((-10, -10), (10, -10), 0.0, 10.0, layer="WALLS", normal=(0, 1, 0))
    p = tmp_path / "nonmanifold.dxf"
    m.save_dxf(p)

    rep = check_model(p)
    assert not rep.passed
    assert rep.non_manifold_edges > 0
