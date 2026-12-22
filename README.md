# EASE 5 Room Model Skill

An open-source **Agent Skill** and Python toolkit for turning architectural drawings, PDFs, scans, site photos, SketchUp models, civil drawings, USGS lidar, or EASE Focus projects into clean 3D room models (`.dwg` / `.dxf`) for **AFMG EASE 5** — plus reading, writing, and validating **`.xld`** loudspeaker files in the same coordinate frame.

## Quick Install (Paste into Your AI Agent)

Copy and paste this into **Claude Code, Antigravity, Cursor, or Codex**:

> Install the EASE 5 room modeling skill from https://github.com/mikekcurtis13/ease-room-drawing and install its Python requirements.

Or install via the cross-agent CLI:

```bash
npx skills add mikekcurtis13/ease-room-drawing
```

> **Want `.dwg` files in addition to `.dxf`?** Download and install the free **[ODA File Converter](https://www.opendesign.com/guestfiles/oda_file_converter)** (Windows, macOS, Linux). Once installed, the toolkit auto-detects it and outputs R2018 `.dwg` automatically. Without ODA, everything still runs and exports clean R2018 `.dxf` files.

## Why?

Raw CAD and SketchUp exports import into EASE 5 as hundreds or thousands of `3DFACE` triangles with flipped normals, open edges, wrong units, and cluttered non-acoustic detail. This skill builds **clean, acoustically relevant room models**:

- **One `POLYLINE` polyface per flat surface** (20 faces for a small church, 150–300 for a large event center) — never `3DFACE` triangles.
- **Standard EASE coordinate frame:** `X = 0` centerline, `Y = 0` downstage edge (`+Y` stage, `-Y` house), `Z = 0` main audience floor, **inches**, **DWG/DXF R2018**.
- **Inward-pointing normals** and **automatic T-junction welding** (concave/L-shaped room safe via `walls_around()`).
- **Surface-role layers** (`FLOOR`, `WALLS`, `CEILING`, `STAGE`, `BALCONY`, `GLASS`, `ACOUSTIC PANEL`, `AUDIENCE …`) for one-click material assignment in EASE 5.
- **Built-in QA + 4-view preview PNG** (`check_model.py`) that catches flipped normals, open edges, non-planar faces, and unit errors before you ever open EASE.
- **Bidirectional `.xld` loudspeaker tooling** (`xld.py`) so speaker positions, aiming, and audience-hit checks stay synced with the room model.

---

## Install as an Agent Skill

This repository follows the open **Agent Skills** format (`SKILL.md` at the repo root) and works with Claude Code, Antigravity, Cursor, Codex, and other compatible agents.

```bash
# Clone into your agent's skills directory (example: Claude Code global skills)
git clone https://github.com/mikekcurtis13/ease-room-drawing.git ~/.claude/skills/ease-room-model

# Or install Python dependencies in a virtual environment
cd ease-room-drawing
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install pymupdf          # Optional: for scripts/pdf_tools.py
```

### Optional: ODA File Converter (for `.dwg` export/import)

`ezdxf` natively reads and writes DXF R2018. To automatically convert `.dxf ↔ .dwg`, install the free [ODA File Converter](https://www.opendesign.com/guestfiles/oda_file_converter). The toolkit auto-detects the newest installed version on Windows, macOS, and Linux, or you can set:

```bash
export ODA_FILE_CONVERTER="/path/to/ODAFileConverter"
```

---

## Quickstart

Run the included example (a gabled room with a stage, flush glass inset, and audience area):

```bash
python examples/build_example_room.py
python scripts/check_model.py examples/output/example_gabled_room.dxf
```

---

## Toolkit Overview

| Script | Purpose |
|---|---|
| [`scripts/ease_cad.py`](scripts/ease_cad.py) | Model builder (`RoomModel`: `face`, `face_with_insets`, `wall`, `walls_around`, `floor`, `ceiling`, `prism`, `audience`), T-junction welding, DXF + ODA DWG export. |
| [`scripts/check_model.py`](scripts/check_model.py) | QA validator (units, origin, face counts, `3DFACE`s, planarity, overlaps, open edges, flipped faces, enclosed volume) with localized 3D defect coordinates, `--diff` revision comparison, and 4-view preview PNG with defect overlays. Exits non-zero on errors. |
| [`scripts/merge_coplanar.py`](scripts/merge_coplanar.py) | Collapses triangle soup (`3DFACE`, `MESH`, SketchUp/Revit exports) into one polyface per flat surface with unit conversion, re-origin, Z-rotation, and layer mapping. |
| [`scripts/inspect_cad.py`](scripts/inspect_cad.py) | Surveys client DWGs/DXFs, plots 2D coordinate grids in feet, dumps wall coordinates, extracts dimensions/levels, and explodes Revit view blocks. |
| [`scripts/pdf_tools.py`](scripts/pdf_tools.py) | Indexes PDF sets with thumbnails, renders full sheets or high-DPI `--crop` windows (capped at 6000 px on the long edge) with calibrated feet rulers, extracts vector lines and coordinate-tagged `text` callouts in feet, and calibrates scale. |
| [`scripts/skp_to_dxf.py`](scripts/skp_to_dxf.py) | Converts SketchUp `.skp` (via SketchUp C API) or exported `.obj` meshes into raw DXF for `merge_coplanar.py`. |
| [`scripts/xld.py`](scripts/xld.py) | Writes `.xld` from CSV (feet), reads `.xld` into a speaker schedule with room containment & audience-hit checks, and writes a 6-box aiming calibration `.xld` (Hor, Ver, Rot). |

See [`SKILL.md`](SKILL.md) for the complete 8-step modeling workflow and [`references/sources.md`](references/sources.md) for source-specific ingestion guides (DWG, PDF, scans, photos, SketchUp, civil/stadiums, USGS lidar + Esri aerial, and EASE Focus `.fc3`).

---

## Running Tests

```bash
pytest -v
```

---

## License

MIT — see [`LICENSE`](LICENSE).
