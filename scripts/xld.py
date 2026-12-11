"""Read, write, validate, and calibrate AFMG EASE 5 loudspeaker (.xld) files.

Subcommands:
    write <speakers.csv> <out.xld>
        Create an .xld file from a CSV in feet. Required columns:
            label, speaker, x, y, z
        Plus aiming via EITHER:
            ver, hor, rot
        OR an aim point in feet:
            aim_x, aim_y, aim_z
        Optional columns: delay (ms), alignment (ms), gain (dB <= 0), or gains (21 semicolon-separated dB values).

    read <file.xld> [--model <room.dxf|dwg>] [--csv schedule.csv]
        Parse an .xld file (from EASE, EASE Focus, or ArrayCalc) and print a
        speaker schedule in feet: position, height, aiming, floor intersection.
        With --model, checks whether each box is inside the room and names the
        AUDIENCE face its acoustic axis hits.

    calibrate <out.xld> --speaker "<GLL display name>"
        Write 5 labelled test loudspeakers to verify the Ver/Hor/Rot = 0
        aiming convention in EASE 5 (FILE > PROJECT > ADD).
"""

from __future__ import annotations

import argparse
import csv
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
    dx = cos_el * math.cos(az_rad)
    dy = cos_el * math.sin(az_rad)
    dz = math.sin(el_rad)
    return (dx, dy, dz)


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
    """Validate and write a list of Speakers to an AFMG plain-text .xld file."""
    validate_speakers(speakers)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = [
        "[File]",
        "Format=EASE_XLD",
        "Version=1.0",
        "Units=m",
        f"Count={len(speakers)}",
        "",
    ]

    for idx, sp in enumerate(speakers, start=1):
        gains_str = " ".join(f"{g:.2f}" for g in sp.gains_db)
        lines.extend(
            [
                f"[Loudspeaker {idx}]",
                f"Label={sp.label}",
                f"Model={sp.speaker}",
                f"X={sp.x_m:.4f}",
                f"Y={sp.y_m:.4f}",
                f"Z={sp.z_m:.4f}",
                f"Ver={sp.ver_deg:.3f}",
                f"Hor={sp.hor_deg:.3f}",
                f"Rot={sp.rot_deg:.3f}",
                f"Delay={sp.delay_ms:.3f}",
                f"Alignment={sp.alignment_ms:.3f}",
                f"Gains={gains_str}",
                "",
            ]
        )

    out.write_text("\n".join(lines), encoding="ascii")
    return out


def read_xld(path: Union[str, Path]) -> List[Speaker]:
    """Parse an AFMG .xld file (supports standard EASE, Focus, and ArrayCalc variants)."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    speakers: List[Speaker] = []
    cur: Optional[Dict[str, str]] = None

    def flush(block: Optional[Dict[str, str]]) -> None:
        if not block:
            return
        label = block.get("label") or block.get("name") or block.get("id")
        model = block.get("model") or block.get("speaker") or block.get("gll") or block.get("type")
        if not label and not model:
            return

        if "position" in block:
            parts = re.split(r"[,\s;]+", block["position"].strip())
            x_m, y_m, z_m = float(parts[0]), float(parts[1]), float(parts[2])
        else:
            x_m = float(block.get("x", "0"))
            y_m = float(block.get("y", "0"))
            z_m = float(block.get("z", "0"))

        if "angles" in block:
            parts = re.split(r"[,\s;]+", block["angles"].strip())
            ver, hor, rot = float(parts[0]), float(parts[1]), float(parts[2])
        else:
            ver = float(block.get("ver", block.get("vertical", "0")))
            hor = float(block.get("hor", block.get("horizontal", "0")))
            rot = float(block.get("rot", block.get("rotation", "0")))

        delay = float(block.get("delay", "0"))
        alignment = float(block.get("alignment", "0"))

        gains_raw = block.get("gains") or block.get("gain") or block.get("level")
        if gains_raw:
            vals = [float(v) for v in re.split(r"[,\s;]+", gains_raw.strip()) if v]
            if len(vals) == 1:
                gains = [vals[0]] * 21
            elif len(vals) == 21:
                gains = vals
            else:
                raise ValueError(f"Speaker '{label}': expected 1 or 21 gain values, got {len(vals)}.")
        else:
            gains = [0.0] * 21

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
                delay_ms=delay,
                alignment_ms=alignment,
                gains_db=gains,
            )
        )

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";") or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            flush(cur)
            sec = line[1:-1].strip().lower()
            cur = {} if ("loudspeaker" in sec or "speaker" in sec or sec.startswith("ls")) else None
            continue
        if cur is not None and "=" in line:
            k, v = line.split("=", 1)
            cur[k.strip().lower()] = v.strip()

    flush(cur)
    return speakers


def read_speakers_csv(csv_path: Union[str, Path]) -> List[Speaker]:
    """Read a speaker CSV in feet and convert to Speaker objects (metres)."""
    speakers: List[Speaker] = []
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError("CSV file has no header row.")
        fields = {f.strip().lower(): f for f in reader.fieldnames}
        required = ("label", "speaker", "x", "y", "z")
        missing = [r for r in required if r not in fields]
        if missing:
            raise ValueError(f"CSV missing required column(s): {', '.join(missing)}")

        for row_num, raw_row in enumerate(reader, start=2):
            row = {k.strip().lower(): (v.strip() if v is not None else "") for k, v in raw_row.items() if k}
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
                    g_vals = [float(v) for v in re.split(r"[;\s]+", row["gains"]) if v]
                    gains = g_vals
                elif row.get("gain"):
                    gains = [float(row["gain"])] * 21
                else:
                    gains = [0.0] * 21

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
    """Check if 3D point (inches) is inside a closed shell using ray parity."""
    # Use a slightly skewed ray to avoid hitting edges/vertices
    ray_dir = np.array([0.81923192, 0.43192837, 0.37718291], dtype=float)
    ray_dir /= np.linalg.norm(ray_dir)
    hits = 0
    for f in structural_faces:
        arr = np.asarray(f.vertices, dtype=float)
        for i0, i1, i2 in f.triangles:
            t = _ray_triangle_intersect(pt_in, ray_dir, arr[i0], arr[i1], arr[i2])
            if t is not None:
                hits += 1
    return (hits % 2) == 1


def _load_room_faces(model_path: Union[str, Path]):
    SCRIPT_DIR = Path(__file__).resolve().parent
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import ezdxf
    from check_model import _convert_dwg_to_temp_dxf, _extract_polyface

    src = Path(model_path)
    tmp_ctx = None
    try:
        if src.suffix.lower() == ".dwg":
            dxf_path, tmp_ctx = _convert_dwg_to_temp_dxf(src)
        else:
            dxf_path = src
        doc = ezdxf.readfile(str(dxf_path))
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
    """Produce a schedule (in feet) with floor aim landing and optional room/audience hit check."""
    structural_faces = []
    audience_faces = []
    if model_path is not None:
        faces = _load_room_faces(model_path)
        structural_faces = [f for f in faces if not f.is_audience]
        audience_faces = [f for f in faces if f.is_audience]

    rows: List[Dict[str, str]] = []
    for sp in speakers:
        d = np.array(angles_to_direction(sp.ver_deg, sp.hor_deg), dtype=float)
        # Floor intersection at Z = 0
        if d[2] < -1e-6 and sp.z_ft > 0:
            t_floor = -sp.z_ft / d[2]
            fx = sp.x_ft + t_floor * d[0]
            fy = sp.y_ft + t_floor * d[1]
            floor_hit = f"({fx:.1f}, {fy:.1f})"
        else:
            floor_hit = "above_horizon"

        inside_str = "N/A"
        aud_hit = "N/A"
        if model_path is not None:
            pos_in = np.array([sp.x_ft * 12.0, sp.y_ft * 12.0, sp.z_ft * 12.0], dtype=float)
            inside = _point_inside_shell(pos_in, structural_faces) if structural_faces else False
            inside_str = "YES" if inside else "NO"

            best_t = float("inf")
            best_layer = "NONE"
            for f in audience_faces:
                arr = np.asarray(f.vertices, dtype=float)
                for i0, i1, i2 in f.triangles:
                    t = _ray_triangle_intersect(pos_in, d, arr[i0], arr[i1], arr[i2])
                    if t is not None and t < best_t:
                        best_t = t
                        best_layer = f.layer
            aud_hit = best_layer

        rows.append(
            {
                "label": sp.label,
                "speaker": sp.speaker,
                "x_ft": f"{sp.x_ft:.2f}",
                "y_ft": f"{sp.y_ft:.2f}",
                "z_ft": f"{sp.z_ft:.2f}",
                "ver_deg": f"{sp.ver_deg:.1f}",
                "hor_deg": f"{sp.hor_deg:.1f}",
                "rot_deg": f"{sp.rot_deg:.1f}",
                "delay_ms": f"{sp.delay_ms:.2f}",
                "gain_1k_db": f"{sp.gains_db[10]:.1f}",
                "floor_aim_xy_ft": floor_hit,
                "inside_room": inside_str,
                "audience_hit": aud_hit,
            }
        )
    return rows


def write_calibration_xld(out_path: Union[str, Path], speaker_model: str) -> Path:
    """Write 5 labelled test speakers to verify EASE 5 Ver/Hor/Rot = 0 conventions."""
    z_m = 10.0 * FT_TO_M
    boxes = [
        Speaker("CAL_H0_HOUSE_NEG_Y", speaker_model, 0.0, 0.0, z_m, ver_deg=0.0, hor_deg=0.0),
        Speaker("CAL_HP90_RIGHT_POS_X", speaker_model, 2.0, 0.0, z_m, ver_deg=0.0, hor_deg=90.0),
        Speaker("CAL_HM90_LEFT_NEG_X", speaker_model, -2.0, 0.0, z_m, ver_deg=0.0, hor_deg=-90.0),
        Speaker("CAL_VP30_TILT_UP", speaker_model, 0.0, 2.0, z_m, ver_deg=30.0, hor_deg=0.0),
        Speaker("CAL_VM30_TILT_DOWN", speaker_model, 0.0, -2.0, z_m, ver_deg=-30.0, hor_deg=0.0),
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

    p_cal = sub.add_parser("calibrate", help="Write a 5-box aiming calibration .xld")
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
        cols = list(rows[0].keys())
        widths = {c: max(len(c), *(len(r[c]) for r in rows)) for c in cols}
        print(" | ".join(c.ljust(widths[c]) for c in cols))
        print("-+-".join("-" * widths[c] for c in cols))
        for r in rows:
            print(" | ".join(r[c].ljust(widths[c]) for c in cols))
        if args.csv:
            out_csv = Path(args.csv)
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            with out_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
            print(f"\nSaved schedule CSV -> {out_csv}")
        return 0

    if args.cmd == "calibrate":
        out = write_calibration_xld(args.output, args.speaker)
        print(f"Wrote 5 calibration loudspeakers -> {out}")
        print("Import via EASE 5: FILE > PROJECT > ADD and confirm each box aims as labelled.")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
