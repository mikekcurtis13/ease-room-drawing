"""Tests for check_model.py QA diagnostics and preview colour rules."""

from pathlib import Path
import sys

import ezdxf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from check_model import check_model, diff_models, layer_color, main as check_model_main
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
    assert len(indoor.defects["open_edges"]) == indoor.open_edges

    outdoor = check_model(p, outdoor=True)
    assert outdoor.passed
    # Outdoor venues intentionally allow open edges -> suppress open-edge defect list
    assert outdoor.defects["open_edges"] == []
    assert outdoor.volume_status == "na"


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
    assert len(rep.defects["flipped_edges"]) == 4
    assert rep.volume_status == "unreliable"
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
    assert len(rep.defects["overlaps"]) == rep.overlapping_faces
    assert rep.volume_status == "unreliable"
    ov = rep.defects["overlaps"][0]
    assert abs(ov["area_ft2"] - 60.0) < 0.1
    # representative_point() must lie strictly inside the glass window on x = 10
    assert abs(ov["point_ft"][0] - 10.0) < 1e-4
    assert -5.0 <= ov["point_ft"][1] <= 5.0
    assert 2.0 <= ov["point_ft"][2] <= 8.0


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
    assert len(rep.defects["non_manifold_edges"]) == rep.non_manifold_edges
    assert all(d["face_count"] >= 3 for d in rep.defects["non_manifold_edges"])


def test_non_planar_reports_worst_vertex_and_consistent_face_index(tmp_path: Path):
    """Non-planar defect reports worst warped vertex and shares face_index space with audience faces."""
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 1
    msp = doc.modelspace()

    # Face #0: audience face first so structural index != extracted face index
    pf0 = msp.add_polyface(dxfattribs={"layer": "AUDIENCE"})
    pf0.append_face([(0, 0, 0), (120, 0, 0), (120, 120, 0), (0, 120, 0)])

    # Face #1: warped structural wall with corner (120, 0, 12) raised 12 in (1 ft) out of plane
    pf1 = msp.add_polyface(dxfattribs={"layer": "WALLS"})
    pf1.append_face([(0, 0, 0), (120, 0, 12), (120, 120, 0), (0, 120, 0)])

    p = tmp_path / "warped.dxf"
    doc.saveas(str(p))

    rep = check_model(p)
    assert not rep.passed
    assert rep.non_planar_faces == 1
    d = rep.defects["non_planar"][0]
    assert d["face_index"] == 1
    assert d["layer"] == "WALLS"
    assert d["max_err_in"] > 1.0
    # Worst vertex must be one of the 4 quad corners in feet
    corners_ft = {(0.0, 0.0, 0.0), (10.0, 0.0, 1.0), (10.0, 10.0, 0.0), (0.0, 10.0, 0.0)}
    wv = tuple(round(c, 4) for c in d["worst_vertex_ft"])
    assert wv in corners_ft


def test_overlapping_closed_shells_mark_volume_unreliable_and_suppress_diff(tmp_path: Path):
    """Two closed overlapping boxes must not report exact volume or produce a volume diff."""
    m1 = RoomModel(units="ft")
    o1 = [(0, 0), (10, 0), (10, 10), (0, 10)]
    m1.floor(o1, z=0.0)
    m1.ceiling(o1, z=10.0)
    m1.walls_around(o1, z_bottom=0.0, z_top=10.0)
    p_clean = tmp_path / "clean.dxf"
    m1.save_dxf(p_clean)

    # Second box overlaps first along x=[5,10] (coplanar floor/ceiling/side walls)
    o2 = [(5, 0), (15, 0), (15, 10), (5, 10)]
    m1.floor(o2, z=0.0)
    m1.ceiling(o2, z=10.0)
    m1.walls_around(o2, z_bottom=0.0, z_top=10.0)
    p_overlap = tmp_path / "overlap_boxes.dxf"
    m1.save_dxf(p_overlap)

    r_clean = check_model(p_clean)
    r_ov = check_model(p_overlap)
    assert r_ov.overlapping_faces >= 1
    assert r_ov.volume_status == "unreliable"
    assert "UNRELIABLE" in r_ov.volume_note
    d = diff_models(r_clean, r_ov)
    assert d["status_transition"] == "PASS -> FAIL"
    assert d["volume_delta_ft3"] is None
    assert "unreliable" in d["volume_diff_note"]


def test_concave_l_shaped_overlap_point_lies_inside_overlap(tmp_path: Path):
    """For a concave L-shaped overlap, representative_point must stay inside the L, not in its cutout."""
    from shapely.geometry import Point, Polygon

    m = RoomModel(units="ft")
    # Wall at x=0 spanning y=[0,10], z=[0,10]
    m.face([(0, 0, 0), (0, 10, 0), (0, 10, 10), (0, 0, 10)], layer="WALLS", normal=(1, 0, 0))
    # Concave L-shaped glass on x=0: cutout is y=[2,10], z=[2,10] so centroid (3.67, 3.67) is OUTSIDE the L
    l_pts = [(0, 0, 0), (0, 10, 0), (0, 10, 2), (0, 2, 2), (0, 2, 10), (0, 0, 10)]
    m.face(l_pts, layer="GLASS", normal=(1, 0, 0))
    p = tmp_path / "l_overlap.dxf"
    m.save_dxf(p)

    rep = check_model(p)
    assert rep.overlapping_faces == 1
    pt = rep.defects["overlaps"][0]["point_ft"]
    l_poly = Polygon([(0, 0), (10, 0), (10, 2), (2, 2), (2, 10), (0, 10)])
    assert abs(pt[0]) < 1e-4
    assert l_poly.contains(Point(pt[1], pt[2]))


def test_preview_renders_with_vertical_and_horizontal_defect_overlays(tmp_path: Path):
    """Preview PNG renders cleanly when open and flipped edges (including vertical edges) are present."""
    m = RoomModel(units="ft")
    outline = [(-10, -10), (10, -10), (10, 10), (-10, 10)]
    m.floor(outline, z=0.0)
    # Missing ceiling (horizontal open edges) + one flipped wall (vertical flipped edges)
    m.wall((-10, -10), (10, -10), 0.0, 10.0, normal=(0, 1, 0))
    m.wall((10, -10), (10, 10), 0.0, 10.0, normal=(-1, 0, 0))
    m.wall((10, 10), (-10, 10), 0.0, 10.0, normal=(0, -1, 0))
    m.wall((-10, 10), (-10, -10), 0.0, 10.0, normal=(-1, 0, 0))  # flipped
    p = tmp_path / "defective.dxf"
    preview = tmp_path / "defective_preview.png"
    m.save_dxf(p)

    rep = check_model(p, preview_path=preview)
    assert not rep.passed
    assert preview.is_file() and preview.stat().st_size > 1000


def test_diff_models_exact_layers_bbox_and_status(tmp_path: Path):
    """diff_models reports layer count deltas, bbox shifts, exact volume delta, and status transitions."""
    # R1: 40 x 50 x 20 box (40,000 ft^3)
    m1 = RoomModel(units="ft")
    o1 = [(-20, -40), (20, -40), (20, 10), (-20, 10)]
    m1.floor(o1, z=0.0)
    m1.ceiling(o1, z=20.0)
    m1.walls_around(o1, z_bottom=0.0, z_top=20.0)
    p1 = tmp_path / "r1.dxf"
    m1.save_dxf(p1)

    # R2: same layer counts for shell, raised ceiling +5 ft (50,000 ft^3), plus AUDIENCE face
    m2 = RoomModel(units="ft")
    o2 = [(-20, -40), (20, -40), (20, 10), (-20, 10)]
    m2.floor(o2, z=0.0)
    m2.ceiling(o2, z=25.0)
    m2.walls_around(o2, z_bottom=0.0, z_top=25.0)
    m2.audience([(-18, -38), (18, -38), (18, 0), (-18, 0)], z=0.0)
    p2 = tmp_path / "r2.dxf"
    m2.save_dxf(p2)

    d = diff_models(check_model(p1), check_model(p2))
    assert d["status_transition"] == "PASS -> PASS"
    assert d["added_layers"] == ["AUDIENCE"]
    assert d["removed_layers"] == []
    assert "WALLS" in d["unchanged_count_layers"]
    assert abs(d["bbox_deltas_ft"]["z_max"] - 5.0) < 1e-3
    assert abs(d["volume_delta_ft3"] - 10000.0) < 5.0
    assert abs(d["volume_delta_pct"] - 25.0) < 0.1


def test_diff_models_suppresses_approximate_and_invalid_units(tmp_path: Path):
    """Approximate (resting stage) and invalid-unit models suppress unreliable deltas."""
    # Exact box vs box with resting stage (approximate volume)
    m1 = RoomModel(units="ft")
    outline = [(-20, -40), (20, -40), (20, 10), (-20, 10)]
    m1.floor(outline, z=0.0)
    m1.ceiling(outline, z=20.0)
    m1.walls_around(outline, z_bottom=0.0, z_top=20.0)
    p1 = tmp_path / "exact.dxf"
    m1.save_dxf(p1)

    m2 = RoomModel(units="ft")
    m2.floor(outline, z=0.0)
    m2.ceiling(outline, z=20.0)
    m2.walls_around(outline, z_bottom=0.0, z_top=20.0)
    m2.prism([(-15, 0), (15, 0), (15, 10), (-15, 10)], z_bottom=0.0, z_top=3.0, layer="STAGE", skip_sides=[2])
    p2 = tmp_path / "with_stage.dxf"
    m2.save_dxf(p2)

    r1 = check_model(p1)
    r2 = check_model(p2)
    assert r2.volume_status == "approximate"
    d_approx = diff_models(r1, r2)
    assert d_approx["volume_delta_ft3"] is None
    assert "approximate" in d_approx["volume_diff_note"]

    # Bad units suppresses bbox & volume deltas
    doc = ezdxf.readfile(str(p1))
    doc.header["$INSUNITS"] = 6  # meters (invalid for EASE)
    p_bad = tmp_path / "bad_units.dxf"
    doc.saveas(str(p_bad))
    d_bad = diff_models(check_model(p_bad), r1)
    assert d_bad["status_transition"] == "FAIL -> PASS"
    assert d_bad["bbox_deltas_ft"] is None
    assert d_bad["volume_delta_ft3"] is None


def test_cli_json_with_diff_and_missing_baseline_exits_2(tmp_path: Path, capsys):
    import json
    import pytest

    m = RoomModel(units="ft")
    outline = [(-10, -10), (10, -10), (10, 10), (-10, 10)]
    m.floor(outline, z=0.0)
    m.ceiling(outline, z=12.0)
    m.walls_around(outline, z_bottom=0.0, z_top=12.0)
    p1 = tmp_path / "v1.dxf"
    p2 = tmp_path / "v2.dxf"
    m.save_dxf(p1)
    m.save_dxf(p2)

    rc = check_model_main([str(p2), "--diff", str(p1), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert "defects" in payload
    assert payload["diff"]["status_transition"] == "PASS -> PASS"
    assert payload["diff"]["volume_delta_ft3"] == 0.0

    # Missing baseline triggers parser.error -> SystemExit(2)
    with pytest.raises(SystemExit) as exc:
        check_model_main([str(p2), "--diff", str(tmp_path / "does_not_exist.dxf"), "--no-preview"])
    assert exc.value.code == 2

    # Failing current model returns exit code 1 and prints text-mode Defect locations + Revision Diff
    m_open = RoomModel(units="ft")
    m_open.floor(outline, z=0.0)
    m_open.walls_around(outline, z_bottom=0.0, z_top=12.0)
    p_open = tmp_path / "open.dxf"
    m_open.save_dxf(p_open)

    rc_fail = check_model_main([str(p_open), "--diff", str(p1), "--no-preview"])
    assert rc_fail == 1
    txt = capsys.readouterr().out
    assert "Defect locations (ft):" in txt
    assert "Open edges:" in txt
    assert "=== Revision Diff ===" in txt
    assert "PASS -> FAIL" in txt

    # Outdoor diff reports N/A (outdoor) volume note
    d_out = diff_models(check_model(p_open, outdoor=True), check_model(p_open, outdoor=True))
    assert d_out["volume_delta_ft3"] is None
    assert "outdoor" in d_out["volume_diff_note"]

    # Empty DXF suppresses bbox deltas
    empty_doc = ezdxf.new("R2018")
    empty_doc.header["$INSUNITS"] = 1
    p_empty = tmp_path / "empty.dxf"
    empty_doc.saveas(str(p_empty))
    d_empty = diff_models(check_model(p_empty), check_model(p1))
    assert d_empty["bbox_deltas_ft"] is None
    assert d_empty["volume_delta_ft3"] is None
