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


def test_calibrate_writes_five_boxes(tmp_path: Path):
    out = write_calibration_xld(tmp_path / "cal.xld", "TestBox-12")
    boxes = read_xld(out)
    assert len(boxes) == 5
    assert all(b.speaker == "TestBox-12" for b in boxes)
