"""Read, write, validate, and calibrate AFMG EASE 5 loudspeaker (.xld) files.

Implements the official AFMG Loudspeaker Data Format XLD (v4.1) quoted-keyword
CSV specification used by AFMG EASE 5, EASE Focus 3, and d&b ArrayCalc.

Subcommands:
    write <speakers.csv> <out.xld>
        Create an .xld file from a CSV in feet. Required columns:
            label, speaker, x, y, z
        Plus aiming via EITHER:
            ver, hor, rot
        OR an aim point in feet:
            aim_x, aim_y, aim_z
        Optional columns: delay (ms), alignment (ms), gain (dB <= 0), or gains
        (21 semicolon-separated dB values), phase (0 or 180), watts.

    read <file.xld> [--model <room.dxf|dwg>] [--csv schedule.csv]
        Parse an AFMG .xld file and print a speaker schedule in feet: position,
        height, aiming, floor intersection. With --model, checks room containment
        (3-ray parity) and reports the first AUDIENCE face hit (accounting for
        structural occlusion).

    calibrate <out.xld> --speaker "<GLL display name>"
        Write 6 labelled test loudspeakers (Hor, Ver, and Rot) to verify the
        Ver/Hor/Rot = 0 aiming convention in EASE 5 (FILE > PROJECT > ADD).
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# Aiming convention constants (update after running `calibrate` once in EASE)
# ---------------------------------------------------------------------------
# Assumed convention:
#   Hor = 0   aims toward house (-Y, math azimuth -90 deg)
#   Hor = +90 aims toward house right (+X, math azimuth 0 deg)
#   Ver > 0   tilts upward (+Z)
HOR_ZERO_AZIMUTH_DEG: float = -90.0
HOR_SIGN: float = 1.0
VER_SIGN: float = 1.0
CONVENTION_CONFIRMED: bool = False

FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M

LENGTH_UNIT_TO_M = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "ft": FT_TO_M,
    "foot": FT_TO_M,
    "feet": FT_TO_M,
    "in": 0.0254,
    "inch": 0.0254,
    "inches": 0.0254,
    "cm": 0.01,
    "mm": 0.001,
}

# 21 standard 1/3-octave center frequencies (100 Hz to 10 kHz)
THIRD_OCTAVE_BANDS = [
    100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
    1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000,
]


@dataclass
class Speaker:
    label: str
    speaker: str              # Exact GLL display name
    x_m: float
    y_m: float
    z_m: float
    ver_deg: float = 0.0
    hor_deg: float = 0.0
    rot_deg: float = 0.0
    delay_ms: float = 0.0
    alignment_ms: float = 0.0
    gains_db: List[float] = field(default_factory=lambda: [0.0] * 21)
    phase: int = 0
    watts: float = 0.0

    @property
    def x_ft(self) -> float:
        return self.x_m * M_TO_FT

    @property
    def y_ft(self) -> float:
        return self.y_m * M_TO_FT

    @property
    def z_ft(self) -> float:
        return self.z_m * M_TO_FT


def _print_calibration_reminder() -> None:
    if not CONVENTION_CONFIRMED:
        print(
            "[xld] REMINDER: Ver/Hor/Rot=0 aiming convention has not yet been "
            "confirmed in EASE 5 (assuming Hor=0 -> -Y house, Hor=+90 -> +X, "
            "Ver>0 -> up). Run `xld.py calibrate` and import once in EASE to "
            "verify, then set CONVENTION_CONFIRMED = True in scripts/xld.py.",
            file=sys.stderr,
        )


def _wrap_angle_180(deg: float) -> float:
    val = (deg + 180.0) % 360.0 - 180.0
    return 180.0 if math.isclose(val, -180.0, abs_tol=1e-9) else val


def angles_to_direction(ver_deg: float, hor_deg: float) -> Tuple[float, float, float]:
    """Convert EASE (Ver, Hor) angles in degrees to a unit 3D aim vector (dx, dy, dz)."""
    az_rad = math.radians(HOR_ZERO_AZIMUTH_DEG + HOR_SIGN * hor_deg)
    el_rad = math.radians(VER_SIGN * ver_deg)
    cos_el = math.cos(el_rad)
    return (cos_el * math.cos(az_rad), cos_el * math.sin(az_rad), math.sin(el_rad))


def aim_point_to_angles(
    pos: Tuple[float, float, float],
    aim: Tuple[float, float, float],
) -> Tuple[float, float]:
    """Compute (ver_deg, hor_deg) aiming from `pos` toward `aim`."""
    dx = aim[0] - pos[0]
    dy = aim[1] - pos[1]
    dz = aim[2] - pos[2]
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist < 1e-9:
        raise ValueError("Aim point coincides with speaker position.")
    ux, uy, uz = dx / dist, dy / dist, dz / dist
    uz = max(-1.0, min(1.0, uz))
    ver_deg = math.degrees(math.asin(uz)) * VER_SIGN
    if math.hypot(ux, uy) < 1e-9:
        hor_deg = 0.0
    else:
        az_deg = math.degrees(math.atan2(uy, ux))
        hor_deg = _wrap_angle_180((az_deg - HOR_ZERO_AZIMUTH_DEG) * HOR_SIGN)
    return (round(ver_deg, 3), round(hor_deg, 3))


def validate_speakers(speakers: Sequence[Speaker]) -> None:
    """Validate speakers against AFMG .xld rules (ASCII, no quotes, gains <= 0, unique labels)."""
    seen_labels = set()
    for idx, sp in enumerate(speakers, start=1):
        if not sp.label or not sp.label.strip():
            raise ValueError(f"Speaker #{idx}: label cannot be empty.")
        if not sp.speaker or not sp.speaker.strip():
            raise ValueError(f"Speaker '{sp.label}': speaker (GLL model name) cannot be empty.")

        for field_name, val in (("label", sp.label), ("speaker", sp.speaker)):
            try:
                val.encode("ascii")
            except UnicodeEncodeError as exc:
                raise ValueError(
                    f"Speaker '{sp.label}': {field_name} contains non-ASCII characters ({val!r})."
                ) from exc
            if '"' in val or "'" in val:
                raise ValueError(
                    f"Speaker '{sp.label}': {field_name} must not contain quotes ({val!r})."
                )

        key = sp.label.strip()
        if key in seen_labels:
            raise ValueError(f"Duplicate speaker label '{key}'. Each box must have a unique label.")
        seen_labels.add(key)

        if len(sp.gains_db) != 21:
            raise ValueError(
                f"Speaker '{sp.label}': expected 21 third-octave gains, got {len(sp.gains_db)}."
            )
        for band_i, g in enumerate(sp.gains_db):
            if g > 1e-6:
                raise ValueError(
                    f"Speaker '{sp.label}': relative gain at {THIRD_OCTAVE_BANDS[band_i]} Hz "
                    f"is {g} dB (must be <= 0.0 dB)."
                )


def write_xld(speakers: Sequence[Speaker], out_path: Union[str, Path]) -> Path:
    """Validate and write Speakers to an official AFMG XLD v4.1 file (metres)."""
    validate_speakers(speakers)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = [
        '"FileType","Loudspeakers"',
        '"Format",4.1',
        '"LengthUnit","m"',
        "",
    ]

    for sp in speakers:
        total_us = int(round((sp.delay_ms + sp.alignment_ms) * 1000.0))
        d_ms = total_us // 1000 if total_us >= 0 else -((-total_us) // 1000)
        d_us = total_us - d_ms * 1000
        gains_csv = ",".join(f"{g:.2f}" for g in sp.gains_db)
        lines.extend(
            [
                f'"Label","{sp.label}"',
                f'"Position",{sp.x_m:.4f},{sp.y_m:.4f},{sp.z_m:.4f}',
                f'"Ver/Hor/Rot",{sp.ver_deg:.3f},{sp.hor_deg:.3f},{sp.rot_deg:.3f}',
                f'"Speaker","{sp.speaker}"',
                f'"Delay/Align",{d_ms},{d_us}',
                f'"dB 1m",{gains_csv}',
                # EASE 5 rejects the file unless Watts comes before Phase.
                f'"Watts",{sp.watts:.2f}',
                f'"Phase",{int(sp.phase)}',
                "",
            ]
        )

    out.write_text("\n".join(lines), encoding="ascii")
    return out


def read_xld(path: Union[str, Path]) -> List[Speaker]:
    """Parse an AFMG XLD (v4.0 / v4.1) loudspeaker file.

    Respects `"LengthUnit"` (m, ft, in, cm, mm) and converts coordinates to metres.
    """
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    unit_scale_m = 1.0
    speakers: List[Speaker] = []
    cur: Optional[Dict[str, List[str]]] = None

    def flush(block: Optional[Dict[str, List[str]]]) -> None:
        if not block:
            return
        label = (block.get("label") or [""])[0].strip()
        model = (block.get("speaker") or block.get("model") or [""])[0].strip()
        if not label and not model:
            return

        pos_vals = block.get("position", ["0", "0", "0"])
        x_m = float(pos_vals[0]) * unit_scale_m
        y_m = float(pos_vals[1]) * unit_scale_m
        z_m = float(pos_vals[2]) * unit_scale_m

        ang_vals = block.get("ver/hor/rot", ["0", "0", "0"])
        ver = float(ang_vals[0])
        hor = float(ang_vals[1])
        rot = float(ang_vals[2]) if len(ang_vals) > 2 else 0.0

        da_vals = block.get("delay/align", ["0", "0"])
        delay_ms = float(da_vals[0]) + (float(da_vals[1]) / 1000.0 if len(da_vals) > 1 else 0.0)

        db_vals = block.get("db 1m")
        if db_vals:
            gains = [float(v) for v in db_vals if v.strip() != ""]
            if len(gains) == 1:
                gains = gains * 21
            elif len(gains) != 21:
                raise ValueError(f"Speaker '{label}': expected 21 'dB 1m' values, got {len(gains)}.")
        else:
            gains = [0.0] * 21

        phase = int(float((block.get("phase") or ["0"])[0]))
        watts = float((block.get("watts") or ["0"])[0])

        speakers.append(
            Speaker(
                label=label or f"SPK_{len(speakers) + 1}",
                speaker=model or "UNKNOWN",
                x_m=x_m,
                y_m=y_m,
                z_m=z_m,
                ver_deg=ver,
                hor_deg=hor,
                rot_deg=rot,
                delay_ms=delay_ms,
                alignment_ms=0.0,
                gains_db=gains,
                phase=phase,
                watts=watts,
            )
        )

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith(";") or stripped.startswith("#"):
            continue
        row = next(csv.reader(io.StringIO(stripped)))
        if not row:
            continue
        key = row[0].strip().lower()
        vals = [c.strip() for c in row[1:]]

        if key == "lengthunit" and vals:
            u = vals[0].lower()
            if u not in LENGTH_UNIT_TO_M:
                raise ValueError(f"Unsupported XLD LengthUnit '{vals[0]}'.")
            unit_scale_m = LENGTH_UNIT_TO_M[u]
        elif key in ("filetype", "format"):
            continue
        elif key == "label":
            flush(cur)
            cur = {"label": vals}
        else:
            if cur is None:
                cur = {}
            cur[key] = vals

    flush(cur)
    return speakers


# Column aliases accepted from `xld.py read --csv` schedule exports
_CSV_COLUMN_ALIASES = {
    "x_ft": "x",
    "y_ft": "y",
    "z_ft": "z",
    "ver_deg": "ver",
    "hor_deg": "hor",
    "rot_deg": "rot",
    "delay_ms": "delay",
    "gain_1k_db": "gain",
}


def read_speakers_csv(csv_path: Union[str, Path]) -> List[Speaker]:
    """Read a speaker CSV in feet and convert to Speaker objects (metres).

    Accepts both the compact input columns (`x, y, z, ver, hor, rot, delay,
    alignment, gain, gains`) and the schedule CSV columns written by
    `xld.py read --csv` (`x_ft, y_ft, z_ft, ver_deg, hor_deg, rot_deg,
    delay_ms, gain_1k_db, gains`). Report-only columns (`floor_aim_xy_ft`,
    `inside_room`, `audience_hit`) are ignored.

    Gains handling: the schedule CSV includes a semicolon-separated 21-band
    `gains` column so per-band EQ in `dB 1m` round-trips losslessly. If
    `gains` is populated it takes precedence over `gain`/`gain_1k_db`; clear
    `gains` to apply a flat `gain` or `gain_1k_db` value across all 21 bands.
    """
    speakers: List[Speaker] = []
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError("CSV file has no header row.")
        normalized_headers = {
            _CSV_COLUMN_ALIASES.get(f.strip().lower(), f.strip().lower())
            for f in reader.fieldnames
            if f
        }
        required = ("label", "speaker", "x", "y", "z")
        missing = [r for r in required if r not in normalized_headers]
        if missing:
            raise ValueError(f"CSV missing required column(s): {', '.join(missing)}")

        for row_num, raw_row in enumerate(reader, start=2):
            row: Dict[str, str] = {}
            for k, v in raw_row.items():
                if not k:
                    continue
                key = k.strip().lower()
                val = v.strip() if v is not None else ""
                canonical = _CSV_COLUMN_ALIASES.get(key, key)
                # Prefer an explicit canonical column over an alias if both exist
                if canonical == key or canonical not in row or not row[canonical]:
                    row[canonical] = val
            if not any(row.values()):
                continue
            try:
                label = row["label"]
                model = row["speaker"]
                x_ft = float(row["x"])
                y_ft = float(row["y"])
                z_ft = float(row["z"])

                has_aim = all(row.get(c, "") != "" for c in ("aim_x", "aim_y", "aim_z"))
                has_ang = any(row.get(c, "") != "" for c in ("ver", "hor"))

                if has_aim:
                    aim = (float(row["aim_x"]), float(row["aim_y"]), float(row["aim_z"]))
                    ver, hor = aim_point_to_angles((x_ft, y_ft, z_ft), aim)
                    rot = float(row.get("rot") or 0.0)
                elif has_ang:
                    ver = float(row.get("ver") or 0.0)
                    hor = float(row.get("hor") or 0.0)
                    rot = float(row.get("rot") or 0.0)
                else:
                    ver, hor, rot = 0.0, 0.0, float(row.get("rot") or 0.0)

                delay = float(row.get("delay") or 0.0)
                alignment = float(row.get("alignment") or 0.0)

                if row.get("gains"):
                    gains = [float(v) for v in re.split(r"[;\s]+", row["gains"]) if v]
                elif row.get("gain"):
                    gains = [float(row["gain"])] * 21
                else:
                    gains = [0.0] * 21

                phase = int(float(row.get("phase") or 0))
                watts = float(row.get("watts") or 0.0)

                speakers.append(
                    Speaker(
                        label=label,
                        speaker=model,
                        x_m=x_ft * FT_TO_M,
                        y_m=y_ft * FT_TO_M,
                        z_m=z_ft * FT_TO_M,
                        ver_deg=ver,
                        hor_deg=hor,
                        rot_deg=rot,
                        delay_ms=delay,
                        alignment_ms=alignment,
                        gains_db=gains,
                        phase=phase,
                        watts=watts,
                    )
                )
            except Exception as exc:
                raise ValueError(f"CSV row {row_num} error: {exc}") from exc

    validate_speakers(speakers)
    return speakers


def _ray_triangle_intersect(
    orig: np.ndarray,
    direction: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
) -> Optional[float]:
    """Möller–Trumbore ray-triangle intersection. Returns t > 0 or None."""
    eps = 1e-8
    e1 = v1 - v0
    e2 = v2 - v0
    pvec = np.cross(direction, e2)
    det = float(np.dot(e1, pvec))
    if abs(det) < eps:
        return None
    inv_det = 1.0 / det
    tvec = orig - v0
    u = float(np.dot(tvec, pvec)) * inv_det
    if u < -eps or u > 1.0 + eps:
        return None
    qvec = np.cross(tvec, e1)
    v = float(np.dot(direction, qvec)) * inv_det
    if v < -eps or u + v > 1.0 + eps:
        return None
    t = float(np.dot(e2, qvec)) * inv_det
    return t if t > eps else None


def _point_inside_shell(pt_in: np.ndarray, structural_faces) -> bool:
    """Check if 3D point (inches) is inside a closed shell using 3-ray majority parity."""
    rays = [
        np.array([0.81923192, 0.43192837, 0.37718291], dtype=float),
        np.array([-0.31741291, 0.87123981, 0.37412911], dtype=float),
        np.array([0.27182818, -0.41421356, 0.86858896], dtype=float),
    ]
    inside_votes = 0
    for r in rays:
        ray_dir = r / np.linalg.norm(r)
        hits = 0
        for f in structural_faces:
            arr = np.asarray(f.vertices, dtype=float)
            for i0, i1, i2 in f.triangles:
                t = _ray_triangle_intersect(pt_in, ray_dir, arr[i0], arr[i1], arr[i2])
                if t is not None:
                    hits += 1
        if (hits % 2) == 1:
            inside_votes += 1
    return inside_votes >= 2


def _load_room_faces(model_path: Union[str, Path]):
    SCRIPT_DIR = Path(__file__).resolve().parent
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import ezdxf
    from check_model import _extract_polyface
    from ease_cad import convert_dwg_to_temp_dxf

    src = Path(model_path)
    tmp_ctx = None
    try:
        if src.suffix.lower() == ".dwg":
            dxf_path, tmp_ctx = convert_dwg_to_temp_dxf(src)
        else:
            dxf_path = src
        doc = ezdxf.readfile(str(dxf_path))
        ins = int(doc.header.get("$INSUNITS", 1))
        if ins != 1:
            print(
                f"[xld] WARNING: Room model $INSUNITS={ins} (expected 1 = inches).",
                file=sys.stderr,
            )
        faces = []
        for ent in doc.modelspace():
            if ent.dxftype() == "POLYLINE" and ent.is_poly_face_mesh:
                ef = _extract_polyface(ent)
                if ef is not None:
                    faces.append(ef)
        return faces
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def analyze_speakers(
    speakers: Sequence[Speaker],
    model_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, str]]:
    """Produce a schedule (in feet) with floor aim landing, containment, and occluded audience hit."""
    structural_faces = []
    audience_faces = []
    if model_path is not None:
        faces = _load_room_faces(model_path)
        structural_faces = [f for f in faces if not f.is_audience]
        audience_faces = [f for f in faces if f.is_audience]

    rows: List[Dict[str, str]] = []
    for sp in speakers:
        d = np.array(angles_to_direction(sp.ver_deg, sp.hor_deg), dtype=float)
        if d[2] < -1e-6:
            if sp.z_ft > 0:
                t_floor = -sp.z_ft / d[2]
                fx = sp.x_ft + t_floor * d[0]
                fy = sp.y_ft + t_floor * d[1]
                floor_hit = f"({fx:.1f}, {fy:.1f})"
            else:
                floor_hit = "below_floor"
        else:
            floor_hit = "above_horizon"

        inside_str = "N/A"
        aud_hit = "N/A"
        if model_path is not None:
            pos_in = np.array([sp.x_ft * 12.0, sp.y_ft * 12.0, sp.z_ft * 12.0], dtype=float)
            if structural_faces:
                inside = _point_inside_shell(pos_in, structural_faces)
                inside_str = "YES" if inside else "NO"

            # Find nearest audience hit AND nearest blocking structural hit
            best_aud_t = float("inf")
            best_aud_layer = "NONE"
            for f in audience_faces:
                arr = np.asarray(f.vertices, dtype=float)
                for i0, i1, i2 in f.triangles:
                    t = _ray_triangle_intersect(pos_in, d, arr[i0], arr[i1], arr[i2])
                    if t is not None and t < best_aud_t:
                        best_aud_t = t
                        best_aud_layer = f.layer

            best_struct_t = float("inf")
            best_struct_layer = ""
            for f in structural_faces:
                arr = np.asarray(f.vertices, dtype=float)
                for i0, i1, i2 in f.triangles:
                    t = _ray_triangle_intersect(pos_in, d, arr[i0], arr[i1], arr[i2])
                    if t is not None and t < best_struct_t:
                        best_struct_t = t
                        best_struct_layer = f.layer

            if best_aud_layer != "NONE" and best_struct_t < best_aud_t - 0.5:
                aud_hit = f"OCCLUDED ({best_struct_layer})"
            else:
                aud_hit = best_aud_layer

        rows.append(
            {
                "label": sp.label,
                "speaker": sp.speaker,
                "x_ft": f"{sp.x_ft:.3f}",
                "y_ft": f"{sp.y_ft:.3f}",
                "z_ft": f"{sp.z_ft:.3f}",
                "ver_deg": f"{sp.ver_deg:.2f}",
                "hor_deg": f"{sp.hor_deg:.2f}",
                "rot_deg": f"{sp.rot_deg:.2f}",
                "delay_ms": f"{sp.delay_ms:.3f}",
                "gain_1k_db": f"{sp.gains_db[10]:.2f}",
                "gains": ";".join(f"{g:.2f}" for g in sp.gains_db),
                "floor_aim_xy_ft": floor_hit,
                "inside_room": inside_str,
                "audience_hit": aud_hit,
            }
        )
    return rows


def write_calibration_xld(out_path: Union[str, Path], speaker_model: str) -> Path:
    """Write 6 labelled test speakers (Hor, Ver, Rot) to verify EASE 5 aiming conventions."""
    z_m = 10.0 * FT_TO_M
    boxes = [
        Speaker("CAL_H0_HOUSE_NEG_Y", speaker_model, 0.0, 0.0, z_m, ver_deg=0.0, hor_deg=0.0),
        Speaker("CAL_HP90_RIGHT_POS_X", speaker_model, 2.0, 0.0, z_m, ver_deg=0.0, hor_deg=90.0),
        Speaker("CAL_HM90_LEFT_NEG_X", speaker_model, -2.0, 0.0, z_m, ver_deg=0.0, hor_deg=-90.0),
        Speaker("CAL_VP30_TILT_UP", speaker_model, 0.0, 2.0, z_m, ver_deg=30.0, hor_deg=0.0),
        Speaker("CAL_VM30_TILT_DOWN", speaker_model, 0.0, -2.0, z_m, ver_deg=-30.0, hor_deg=0.0),
        Speaker("CAL_R90_ROLL", speaker_model, 0.0, 4.0, z_m, ver_deg=0.0, hor_deg=0.0, rot_deg=90.0),
    ]
    return write_xld(boxes, out_path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Write, read, and calibrate AFMG EASE 5 .xld loudspeaker files.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_write = sub.add_parser("write", help="Create an .xld file from a CSV in feet")
    p_write.add_argument("csv", help="Input CSV path (feet)")
    p_write.add_argument("output", help="Output .xld path")

    p_read = sub.add_parser("read", help="Read an .xld file and print a schedule in feet")
    p_read.add_argument("xld", help="Input .xld path")
    p_read.add_argument("--model", help="Optional room DXF/DWG to check containment & audience hit")
    p_read.add_argument("--csv", help="Optional output schedule CSV path")

    p_cal = sub.add_parser("calibrate", help="Write a 6-box aiming calibration .xld (Hor, Ver, Rot)")
    p_cal.add_argument("output", help="Output calibration .xld path")
    p_cal.add_argument("--speaker", required=True, help="Exact GLL display name installed in EASE 5")

    args = parser.parse_args(argv)
    _print_calibration_reminder()

    if args.cmd == "write":
        speakers = read_speakers_csv(args.csv)
        out = write_xld(speakers, args.output)
        print(f"Wrote {len(speakers)} loudspeaker(s) -> {out}")
        return 0

    if args.cmd == "read":
        speakers = read_xld(args.xld)
        rows = analyze_speakers(speakers, model_path=args.model)
        if not rows:
            print("No loudspeakers found in file.")
            return 0
        # Keep console table concise by omitting the 21-band `gains` column (still written to --csv)
        display_cols = [c for c in rows[0].keys() if c != "gains"]
        widths = {c: max(len(c), *(len(r[c]) for r in rows)) for c in display_cols}
        print(" | ".join(c.ljust(widths[c]) for c in display_cols))
        print("-+-".join("-" * widths[c] for c in display_cols))
        for r in rows:
            print(" | ".join(r[c].ljust(widths[c]) for c in display_cols))
        if args.csv:
            out_csv = Path(args.csv)
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            csv_cols = list(rows[0].keys())
            with out_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=csv_cols)
                w.writeheader()
                w.writerows(rows)
            print(f"\nSaved schedule CSV -> {out_csv}")
        return 0

    if args.cmd == "calibrate":
        out = write_calibration_xld(args.output, args.speaker)
        print(f"Wrote 6 calibration loudspeakers -> {out}")
        print("Import via EASE 5: FILE > PROJECT > ADD and confirm each box aims/rolls as labelled.")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
