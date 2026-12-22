---
name: ease-room-model
description: >
  Build clean 3D room models (.dwg / .dxf) for AFMG EASE 5 and read/write EASE
  loudspeaker files (.xld) from architectural DWGs, DXFs, PDF drawing sets,
  scans, site photos, SketchUp files, civil drawings, USGS lidar + aerial
  imagery, or EASE Focus (.fc3) projects. Use it whenever someone asks for a
  "DWG for EASE", an "EASE model", a "3D model to import into EASE", or "build
  a DWG from these drawings/PDFs/photos", or wants a venue (church, gym,
  auditorium, theater, arena, stadium) modelled for acoustic simulation, even
  if EASE isn't named. Also use it to clean up a model that is triangle soup,
  to merge faces, to re-origin a model or convert its units, to add audience
  planes, or to make, import, or check an .xld speaker file.
---

# EASE 5 Room Model & Loudspeaker Skill

Turn architectural drawings, PDFs, scans, SketchUp models, lidar/aerial data, or triangle-soup CAD exports into a **clean 3D room model (`.dwg` / `.dxf`)** ready for AFMG EASE 5, and exchange loudspeaker coordinates/aiming via **`.xld`**.

"Clean" means acoustically relevant geometry only, with **one `POLYLINE` polyface entity per flat surface** (a small church is ~20 faces; a large event center ~150–300 faces) — never `3DFACE` triangle soup.

---

## Requirements

- **Python 3.9+** with:
  - `ezdxf >= 1.3.0`
  - `shapely >= 2.0.0` (`>= 2.1` recommended on Python 3.10+)
  - `numpy >= 1.24.0`
  - `matplotlib >= 3.7.0`
- **Optional:**
  - `pymupdf` (`pip install pymupdf`) — required for `scripts/pdf_tools.py`
  - **ODA File Converter** — required to convert `.dxf ↔ .dwg` (free from Open Design Alliance). Auto-detected on Windows, macOS, and Linux, or override with the `ODA_FILE_CONVERTER` environment variable. Without ODA, scripts still write and validate `.dxf` R2018 cleanly.
- If the skill isn't in `~/.claude/skills`, set `EASE_SKILL_DIR` to its `scripts` folder.

---

## Target Model Specification

| Property | Standard |
|---|---|
| **Geometry** | One `POLYLINE` polyface per flat surface (any number of corners, including holes for flush insets). **Never `3DFACE` triangles.** |
| **Units** | **Inches** (`$INSUNITS = 1`), DWG/DXF **R2018** (`ACAD2018`). (`ease_cad.RoomModel` accepts feet by default and converts to inches on export.) |
| **Origin** | `X = 0` on room centerline (`+X` house right, `-X` house left). `Y = 0` at downstage edge (`+Y` stage/upstage, `-Y` house/audience). `Z = 0` at main audience floor (`+Z` up). Gyms and stadiums use center court or midfield. |
| **Normals** | Point **into the room** (inward). |
| **Closure** | Indoor rooms are **fully closed** (required by EASE for RT and room statistics). Outdoor venues are left open (validate with `--outdoor`). |
| **Layers** | Named by surface role (`FLOOR`, `WALLS`, `CEILING`, `STAGE`, `BALCONY`, `GLASS`, `ACOUSTIC PANEL`, `OPENING`, `FOH`, `SOFFIT`, `AUDIENCE …`) so EASE can assign acoustic materials per layer. |
| **Audience** | Separate faces on `AUDIENCE` (or `AUDIENCE BALCONY`, etc.) **at floor level** — EASE adds listener ear height automatically. |
| **Detail** | Include: room shell, stage, floor rake, balconies, soffits, large glass/window expanses, acoustic panel zones, FOH desk/booth. Omit: doors, small windows, columns, stairs, furniture, ceiling coffers, trim. |

---

## 8-Step Workflow

### 1. Check Existing Project & EASE Files
Look for any existing EASE model or CAD work in the project folder. If a designer has already edited a model, build on their file and **never overwrite it**.

### 2. Triage the Sources
Index PDF drawing sets, survey client DWGs, and identify the authoritative sheets: floor plan, reflected ceiling plan (RCP), building sections, interior elevations, and finish schedule. See [`references/sources.md`](references/sources.md) for source-specific workflows (DWG, vector PDF, scans, site photos, SketchUp, civil/stadium DWGs, USGS lidar + Esri aerial, and EASE Focus `.fc3`).

### 3. Confirm Scope
When a drawing set contains multiple rooms (sanctuary + fellowship hall + gym), confirm which room(s) the PA serves before modeling. Decide whether connected volumes (lobby, balcony, bar, cry room) are modeled or sealed off with an `OPENING` face.

### 4. Write the Numbers Down First
Before writing code, list every key coordinate and elevation in feet — room outline corners, stage depth/height, floor rake, ceiling/gable heights, balcony tiers, large glass/panel bounds — each tagged with its source sheet (or explicitly marked `[ASSUMED]`).

### 5. Build with `build_ease_model.py`
Write a short, reproducible `build_ease_model.py` script using `scripts/ease_cad.py` and save it alongside the output model so revisions after designer feedback are fast and repeatable.

> **Concave / L-shaped / notched rooms:** Always use `m.walls_around(outline, ...)` or pass an explicit `normal=` to `m.wall(...)`. Never rely on a single `inside_point` for concave perimeters — it will flip walls on notched corners.

#### Starter Template (`build_ease_model.py`)

```python
import importlib.util
import os
from pathlib import Path
import sys

if importlib.util.find_spec("ease_cad") is None:
    here = Path(__file__).resolve().parent
    candidates = []
    if os.environ.get("EASE_SKILL_DIR"):
        candidates.append(Path(os.environ["EASE_SKILL_DIR"]))
    for ancestor in [here, *here.parents]:
        candidates.append(ancestor / ".claude/skills/ease-room-model/scripts")
    candidates.extend([
        Path.home() / ".claude/skills/ease-room-model/scripts",
        here / "scripts",
    ])
    for path in candidates:
        if (path / "ease_cad.py").is_file():
            sys.path.insert(0, str(path))
            break
    else:
        tried = "\n  - ".join(str(p) for p in candidates)
        sys.exit(
            "Could not find ease_cad.py. Tried:\n"
            f"  - {tried}\n"
            "Install the package (`pip install -e .`) or set EASE_SKILL_DIR to the skill's scripts folder."
        )

from ease_cad import RoomModel

m = RoomModel(units="ft")

# Room outline extends upstage behind y = 0 so the stage sits INSIDE the room.
# House: y = -60 -> 0 ft | Stage bay: y = 0 -> +18 ft | Width: x = -25 -> +25 ft
outline = [
    (-25, -60),
    (25, -60),
    (25, 18),
    (-25, 18),
]

# Gable ceiling: 18 ft at side walls, 24 ft at X = 0 ridge
def roof_z(x, y):
    return 24.0 - (6.0 / 25.0) * abs(x)

m.floor(outline, z=0.0, layer="FLOOR")
m.walls_around(outline, z_bottom=0.0, z_top=roof_z, layer="WALLS", ridge_x=0.0)

# Two sloped ceiling planes meeting at X = 0 ridge
m.ceiling([(-25, -60), (0, -60), (0, 18), (-25, 18)], z=roof_z, layer="CEILING")
m.ceiling([(0, -60), (25, -60), (25, 18), (0, 18)], z=roof_z, layer="CEILING")

# Stage resting inside the upstage bay (skip_sides=[2] omits the back face flush with y=+18 wall)
stage_outline = [(-20, 0), (20, 0), (20, 18), (-20, 18)]
m.prism(stage_outline, z_bottom=0.0, z_top=3.0, layer="STAGE", skip_sides=[2])

# Audience area at floor level (EASE adds ear height)
m.audience([(-22, -56), (22, -56), (22, -4), (-22, -4)], z=0.0, layer="AUDIENCE")

m.save("EASE_Model/Venue_R1.dwg")
```

### 6. Check & Visually Inspect
Run `scripts/check_model.py` on the exported DXF/DWG:

```bash
python scripts/check_model.py "EASE_Model/Venue_R1.dxf" --preview "EASE_Model/Venue_R1_preview.png"

# On revisions (_R2, _R3, ...), diff against the previous revision to catch collateral changes
python scripts/check_model.py "EASE_Model/Venue_R2.dxf" --diff "EASE_Model/Venue_R1.dxf"
```

- Fix every `[ERROR]` (units, `3DFACE`s, non-planar faces, overlaps, open edges, flipped normals) until it exits `0`. Each failing check prints localized `(x, y, z)` coordinates in feet (full list with `--json`) and overlays open/flipped edges directly onto the preview PNG.
- Use `--outdoor` for open-air venues (stadiums, amphitheaters).
- Open and visually inspect the 4-view preview PNG (Plan, Front Elevation, Side Section, 3D Isometric) to verify proportions, stage placement, roof pitch, and audience coverage.

### 7. Deliver
Place deliverables in the project's EASE model folder:
- `<Project>_R1.dwg` and `<Project>_R1.dxf`
- `<Project>_R1_preview.png`
- `build_ease_model.py`
- `MODEL NOTES.txt` documenting: source files/sheets, coordinate origin, key dimensions & heights, suggested EASE acoustic materials per layer, explicit assumptions, and revision log.
- Save subsequent revisions as `_R2`, `_R3`, … alongside previous versions without overwriting.

### 8. Loudspeakers (`.xld`)
Create or inspect AFMG `.xld` loudspeaker files in the exact same room coordinate frame (load in EASE 5 via **FILE > PROJECT > ADD**):

```bash
# Create .xld from a CSV in feet (label, speaker, x, y, z + ver/hor/rot OR aim_x/aim_y/aim_z)
python scripts/xld.py write speakers.csv "EASE_Model/Venue_Speakers.xld"

# Read any .xld (EASE, Focus, ArrayCalc) and check containment + audience hit against the room model
python scripts/xld.py read "Venue_Speakers.xld" --model "EASE_Model/Venue_R1.dxf" --csv schedule.csv

# Generate a 6-box aiming calibration .xld (Hor, Ver, Rot) to verify Ver/Hor/Rot = 0 once in EASE 5
python scripts/xld.py calibrate cal.xld --speaker "<Exact GLL Display Name>"
```

---

## Toolkit Reference

| Script | Purpose |
|---|---|
| `scripts/ease_cad.py` | Room builder (`RoomModel`: `face`, `face_with_insets`, `wall`, `walls_around`, `floor`, `ceiling`, `prism`, `audience`), automatic T-junction welding, DXF R2018 + ODA DWG export. |
| `scripts/check_model.py` | QA checker with localized 3D defect coordinates, `--diff` revision comparison, and 4-view preview PNG with layer colours + defect overlays. Exits non-zero on errors. |
| `scripts/merge_coplanar.py` | Collapses triangle soup (`3DFACE`, `MESH`, SketchUp/Revit exports) into one polyface per flat surface with unit conversion, re-origin, Z-rotation, and layer mapping. |
| `scripts/inspect_cad.py` | Surveys client DWGs/DXFs, renders coordinate-grid plots, dumps wall line coordinates, extracts dimensions/levels, and explodes Revit view blocks. |
| `scripts/pdf_tools.py` | Indexes PDF drawing sets with thumbnails, renders full sheets or full-DPI `--crop` regions with calibrated feet rulers, extracts vector lines and coordinate-tagged `text` callouts in feet, and calibrates scale. |
| `scripts/skp_to_dxf.py` | Converts SketchUp `.skp` (via SketchUp C API) or exported `.obj` meshes into raw DXF ready for `merge_coplanar.py`. |
| `scripts/xld.py` | Writes, reads, validates, and calibrates AFMG `.xld` loudspeaker files and checks room containment + audience-face hits. |

---

## Gotchas & Known Limitations

- **`.eprj` files are encrypted.** You cannot parse an EASE 5 `.eprj` directly; ask the designer to export `.xld` (loudspeakers) and `.dxf`/`.dwg` (room geometry).
- **GLL model names must match exactly.** In `.xld` files, `HDL30-A` ≠ `HDL 30-A` — EASE will fail to assign the loudspeaker if spacing or punctuation differs.
- **`.xld` aiming convention calibration.** AFMG's `.xld` spec does not hard-define which direction `Ver/Hor/Rot = 0` points. `xld.py` assumes `Hor = 0` aims at the house (`-Y`), `+90` aims at `+X`, and positive `Ver` tilts up. Run `xld.py calibrate` once in EASE 5 to confirm all 6 test boxes — `CAL_R90_ROLL` (`Rot = 90`) should roll the box onto its side; if it rolls the opposite way from house-right-down, add a roll-sign constant alongside the Hor/Ver constants at the top of `scripts/xld.py`.
- **Volume check is approximate when interior prisms rest on surfaces.** A stage prism resting on a continuous floor reads slightly high (typically a few hundred ft³); `check_model.py` flags this honestly and marks volume unreliable whenever any face is flipped.
- **Final verification is always in EASE 5.** Automated checks catch geometry, normal, unit, and closure defects, but the acoustic designer's import into EASE 5 remains the final sign-off.
