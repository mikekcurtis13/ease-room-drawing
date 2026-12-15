"""Tests for xld.py loudspeaker writer, reader, aiming math, validation, and room hit check."""

from pathlib import Path
import math
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "examples"))

from build_example_room import build_example
from xld import (
    Speaker,
    aim_point_to_angles,
    analyze_speakers,
    angles_to_direction,
    read_speakers_csv,
    read_xld,
    validate_speakers,
    write_calibration_xld,
    write_xld,
)


def test_angle_direction_roundtrip():
    test_cases = [
        (0.0, 0.0, (0.0, -1.0, 0.0)),      # House (-Y)
        (0.0, 90.0, (1.0, 0.0, 0.0)),      # House right (+X)
        (0.0, -90.0, (-1.0, 0.0, 0.0)),    # House left (-X)
        (-30.0, 0.0, (0.0, -math.cos(math.radians(30)), -0.5)),
        (20.0, 45.0, None),
        (-15.0, -135.0, None),
    ]
    for ver, hor, expected_dir in test_cases:
        d = angles_to_direction(ver, hor)
        if expected_dir is not None:
            for a, b in zip(d, expected_dir):
                assert abs(a - b) < 1e-6
        pos = (0.0, 0.0, 10.0)
        aim = (pos[0] + 10.0 * d[0], pos[1] + 10.0 * d[1], pos[2] + 10.0 * d[2])
        ver2, hor2 = aim_point_to_angles(pos, aim)
        assert abs(ver2 - ver) < 1e-2
        assert abs(hor2 - hor) < 1e-2


def test_xld_roundtrip(tmp_path: Path):
    speakers = [
        Speaker(
            label="MAIN_L",
            speaker="LineArray-10",
            x_m=-4.5,
            y_m=0.0,
            z_m=6.2,
            ver_deg=-12.5,
            hor_deg=5.0,
            rot_deg=0.0,
            delay_ms=1.25,
            alignment_ms=0.0,
            gains_db=[-1.5] * 21,
        ),
        Speaker(
            label="MAIN_R",
            speaker="LineArray-10",
            x_m=4.5,
            y_m=0.0,
            z_m=6.2,
            ver_deg=-12.5,
            hor_deg=-5.0,
            rot_deg=0.0,
            delay_ms=1.25,
            alignment_ms=0.0,
            gains_db=[0.0] * 21,
        ),
    ]
    xld_path = tmp_path / "test.xld"
    write_xld(speakers, xld_path)
    parsed = read_xld(xld_path)

    assert len(parsed) == 2
    for orig, got in zip(speakers, parsed):
        assert got.label == orig.label
        assert got.speaker == orig.speaker
        assert abs(got.x_m - orig.x_m) < 1e-4
        assert abs(got.y_m - orig.y_m) < 1e-4
        assert abs(got.z_m - orig.z_m) < 1e-4
        assert abs(got.ver_deg - orig.ver_deg) < 1e-3
        assert abs(got.hor_deg - orig.hor_deg) < 1e-3
        assert abs(got.delay_ms - orig.delay_ms) < 1e-3
        assert got.gains_db == orig.gains_db


def test_csv_aiming_and_model_hit_check(tmp_path: Path):
    room_dxf = build_example(tmp_path)
    csv_path = tmp_path / "speakers.csv"
    csv_path.write_text(
        "label,speaker,x,y,z,aim_x,aim_y,aim_z,gain\n"
        "MAIN_C,PointSource-12,0,0,16,0,-30,0,-2.0\n"
        "OUTSIDE_BOX,PointSource-12,0,0,40,0,-30,0,0\n",
        encoding="utf-8",
    )
    speakers = read_speakers_csv(csv_path)
    assert len(speakers) == 2
    rows = analyze_speakers(speakers, model_path=room_dxf)

    assert rows[0]["label"] == "MAIN_C"
    assert rows[0]["inside_room"] == "YES"
    assert rows[0]["audience_hit"] == "AUDIENCE"

    assert rows[1]["label"] == "OUTSIDE_BOX"
    assert rows[1]["inside_room"] == "NO"


def test_validation_rejects_bad_rows():
    # Duplicate label
    with pytest.raises(ValueError, match="Duplicate"):
        validate_speakers([
            Speaker("SPK1", "Box-8", 0, 0, 3),
            Speaker("SPK1", "Box-8", 1, 0, 3),
        ])
    # Quotes in GLL name
    with pytest.raises(ValueError, match="quotes"):
        validate_speakers([Speaker("SPK1", 'Box "8"', 0, 0, 3)])
    # Non-ASCII
    with pytest.raises(ValueError, match="non-ASCII"):
        validate_speakers([Speaker("SPK_é", "Box-8", 0, 0, 3)])
    # Positive relative gain
    with pytest.raises(ValueError, match="<= 0.0"):
        validate_speakers([Speaker("SPK1", "Box-8", 0, 0, 3, gains_db=[1.0] * 21)])


def test_calibrate_writes_six_boxes(tmp_path: Path):
    out = write_calibration_xld(tmp_path / "cal.xld", "TestBox-12")
    text = out.read_text(encoding="ascii")
    assert '"FileType","Loudspeakers"' in text
    assert '"Format",4.1' in text
    boxes = read_xld(out)
    assert len(boxes) == 6
    assert len({b.label for b in boxes}) == 6
    assert all(b.speaker == "TestBox-12" for b in boxes)
    rot_boxes = [b for b in boxes if abs(b.rot_deg) > 1e-6]
    assert len(rot_boxes) == 1
    assert rot_boxes[0].label == "CAL_R90_ROLL"
    assert abs(rot_boxes[0].rot_deg - 90.0) < 1e-3


def test_schedule_csv_roundtrip_and_cli(tmp_path: Path):
    """read --csv -> write -> read must round-trip positions, angles, delays, and per-band EQ."""
    import subprocess

    eq_gains = [-float(i % 5) for i in range(21)]
    orig = [
        Speaker(
            label="MAIN_L",
            speaker="LineArray-10",
            x_m=-4.5,
            y_m=-1.2,
            z_m=6.2,
            ver_deg=-12.5,
            hor_deg=5.25,
            rot_deg=0.0,
            delay_ms=1.25,
            gains_db=eq_gains,
        ),
        Speaker(
            label="FILL_R",
            speaker="PointSource-8",
            x_m=6.1,
            y_m=-8.0,
            z_m=3.5,
            ver_deg=-18.0,
            hor_deg=-22.5,
            rot_deg=90.0,
            delay_ms=14.75,
            gains_db=[-3.0] * 21,
        ),
    ]
    v1_xld = tmp_path / "venue_v1.xld"
    sched_csv = tmp_path / "schedule.csv"
    v2_xld = tmp_path / "venue_v2.xld"
    write_xld(orig, v1_xld)

    script = ROOT / "scripts" / "xld.py"
    r1 = subprocess.run(
        [sys.executable, str(script), "read", str(v1_xld), "--csv", str(sched_csv)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r1.returncode == 0, r1.stderr

    r2 = subprocess.run(
        [sys.executable, str(script), "write", str(sched_csv), str(v2_xld)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r2.returncode == 0, r2.stderr

    roundtripped = read_xld(v2_xld)
    assert len(roundtripped) == len(orig)
    for a, b in zip(orig, roundtripped):
        assert b.label == a.label
        assert b.speaker == a.speaker
        assert abs(b.x_ft - a.x_ft) <= 0.01
        assert abs(b.y_ft - a.y_ft) <= 0.01
        assert abs(b.z_ft - a.z_ft) <= 0.01
        assert abs(b.ver_deg - a.ver_deg) <= 0.05
        assert abs(b.hor_deg - a.hor_deg) <= 0.05
        assert abs(b.rot_deg - a.rot_deg) <= 0.05
        assert abs(b.delay_ms - a.delay_ms) <= 0.005
        assert b.gains_db == a.gains_db


def test_official_afmg_xld_v41_fixture_and_units(tmp_path: Path):
    """Parse an authentic AFMG XLD v4.1 file with feet units and ';' comments."""
    xld_file = tmp_path / "afmg_fixture.xld"
    gains = ",".join(["-6"] * 21)
    xld_file.write_text(
        '; Exported from AFMG EASE 5\n'
        '"FileType","Loudspeakers"\n'
        '"Format",4.1\n'
        '"LengthUnit","ft"\n\n'
        '"Label","Delay L"\n'
        '"Position",-10.0,-25.0,15.0\n'
        '"Ver/Hor/Rot",-12.5,5.0,0\n'
        '"Speaker","AL-4"\n'
        '"Delay/Align",12,500\n'
        f'"dB 1m",{gains}\n'
        '"Watts",0\n'
        '"Phase",0\n',
        encoding="utf-8",
    )
    boxes = read_xld(xld_file)
    assert len(boxes) == 1
    sp = boxes[0]
    assert sp.label == "Delay L"
    assert sp.speaker == "AL-4"
    assert abs(sp.x_ft - (-10.0)) < 1e-4
    assert abs(sp.y_ft - (-25.0)) < 1e-4
    assert abs(sp.z_ft - 15.0) < 1e-4
    assert abs(sp.delay_ms - 12.5) < 1e-4
    assert sp.gains_db == [-6.0] * 21


def test_write_xld_field_order_matches_ease(tmp_path: Path):
    """EASE 5 rejects a speaker whose fields are out of order (Watts must precede Phase)."""
    expected = [
        "Label", "Position", "Ver/Hor/Rot", "Speaker",
        "Delay/Align", "dB 1m", "Watts", "Phase",
    ]
    boxes = [
        Speaker("Main L", "TEST-1", -3.0, 0.6, 5.5, ver_deg=-12.0),
        Speaker("Main R", "TEST-1", 3.0, 0.6, 5.5, ver_deg=-12.0),
    ]
    out = write_xld(boxes, tmp_path / "order.xld")
    keys = [ln.split('"')[1] for ln in out.read_text(encoding="ascii").splitlines() if ln.startswith('"')]
    assert keys == ["FileType", "Format", "LengthUnit"] + expected * len(boxes)


def test_structural_occlusion_blocks_audience_hit(tmp_path: Path):
    """A speaker aiming through a solid wall at an audience area must report OCCLUDED."""
    from ease_cad import RoomModel

    m = RoomModel(units="ft")
    outline = [(-20, -40), (20, -40), (20, 10), (-20, 10)]
    m.floor(outline, z=0.0)
    m.ceiling(outline, z=20.0)
    m.walls_around(outline, z_bottom=0.0, z_top=20.0)
    # Partition wall at y = -15 blocking speaker at y = 0 from audience at y = -30
    m.wall((-20, -15), (20, -15), 0.0, 20.0, layer="SOFFIT", normal=(0, 1, 0))
    m.audience([(-15, -35), (15, -35), (15, -20), (-15, -20)], z=0.0, layer="AUDIENCE")
    room_dxf = tmp_path / "occluded.dxf"
    m.save_dxf(room_dxf)

    ver, hor = aim_point_to_angles((0.0, 0.0, 10.0), (0.0, -30.0, 0.0))
    sp = Speaker("BLOCKED_1", "Box-10", 0.0, 0.0, 10.0 * 0.3048, ver_deg=ver, hor_deg=hor)
    rows = analyze_speakers([sp], model_path=room_dxf)
    assert rows[0]["audience_hit"] == "OCCLUDED (SOFFIT)"
