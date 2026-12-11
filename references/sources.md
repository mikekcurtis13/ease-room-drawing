# Source Ingestion Reference for EASE 5 Room Models

Every project arrives with different source material. Use the matching workflow below to extract accurate coordinates and heights in feet before building your model in `ease_cad.py`.

---

## 1. Revit / AutoCAD DWG & DXF

1. Survey the file first (add `--explode-blocks` if the file is a Revit sheet export wrapped in `INSERT` view blocks):
   ```bash
   python scripts/inspect_cad.py survey "A101_FloorPlan.dwg" --explode-blocks
   ```
2. Check `$INSUNITS` — Revit exports are frequently in **inches** or **feet** (sometimes mm on international projects). Confirm against a known door (3 ft) or stair width (4–6 ft).
3. Plot the wall layers with a feet coordinate grid to pick out the room outline:
   ```bash
   python scripts/inspect_cad.py plot "A101_FloorPlan.dwg" plan_grid.png --layers A-WALL,A-GLAZ --explode-blocks
   ```
4. Dump exact wall segment endpoints and elevation/ceiling callouts:
   ```bash
   python scripts/inspect_cad.py walls "A101_FloorPlan.dwg" --layers A-WALL --explode-blocks
   python scripts/inspect_cad.py text "A201_Sections.dwg" --pattern "CLG|AFF|EL\\.|TOS|STAGE|BALC" --explode-blocks
   ```
5. Translate coordinates to the EASE origin (`X = 0` centerline, `Y = 0` downstage edge, `Z = 0` main floor).

---

## 2. Vector PDF Drawing Sets

1. Index all sheets and generate thumbnails to locate the floor plan, RCP, sections, elevations, and finish schedule:
   ```bash
   python scripts/pdf_tools.py index "Arch_Set.pdf" --thumbs thumbs/
   ```
2. Verify the sheet scale (`1/8" = 1'-0"` → `0.125`, `1/4" = 1'-0"` → `0.25`, `3/32" = 1'-0"` → `0.09375`). If a sheet was printed fit-to-page, calibrate against a known dimension string:
   ```bash
   python scripts/pdf_tools.py calibrate --pdf-pts 288.0 --known-ft 32.0
   ```
3. Render key sheets with a calibrated feet ruler overlay:
   ```bash
   python scripts/pdf_tools.py render "Arch_Set.pdf" 5 plan_ruler.png --scale-in-per-ft 0.125 --grid-ft 10
   ```
4. For crisp vector plans, extract exact line segments in feet:
   ```bash
   python scripts/pdf_tools.py vectors "Arch_Set.pdf" 5 --scale-in-per-ft 0.125 --min-len-ft 4.0 > wall_lines.csv
   ```

---

## 3. Scanned (Raster) PDF Drawings

- `vectors` will return 0 segments on a scanned PDF.
- Use `pdf_tools.py render` at `--dpi 250` and calibrate the scale against the **longest** clear dimension string on the sheet (never a short door width) to minimize measurement error.
- Always record the measured scale factor and any estimated dimensions as `[ASSUMED]` in `MODEL NOTES.txt`.

---

## 4. Site Photos & Laser-Measure Sketches

- Anchor the room dimensions using laser-disto measurements or known architectural references (standard door height = 6'-8" or 7'-0", CMU block = 8" × 16", acoustic ceiling tile grid = 2' × 2' or 2' × 4', standard chair row pitch ≈ 32"–36").
- Count ceiling grid tiles or structural bays along length and width to cross-check proportions.
- Model the clean macro shell only; mark every photo-derived height as `[ASSUMED]` in `MODEL NOTES.txt` so the designer knows which numbers to verify on site.

---

## 5. SketchUp (`.skp` / `.obj`) & Triangle-Soup 3D Exports

Client SketchUp or Revit 3D exports usually arrive as hundreds or thousands of `3DFACE` triangles with arbitrary origins and mixed units.

1. Convert `.skp` (via SketchUp C API) or exported `.obj` to raw DXF:
   ```bash
   python scripts/skp_to_dxf.py "Venue.skp" raw_mesh.dxf
   # or if exported as OBJ from SketchUp:
   python scripts/skp_to_dxf.py "Venue.obj" raw_mesh.dxf --obj-units in
   ```
2. Collapse coplanar triangles into **one `POLYLINE` polyface per flat surface**, re-origin, rotate to align stage toward `+Y`, and map layers to EASE roles:
   ```bash
   python scripts/merge_coplanar.py raw_mesh.dxf "EASE_Model/Venue_R1.dwg" \
     --in-units in --origin 120,450,0 --rotate-z 90 \
     --layer-map "Wall=WALLS,Window=GLASS,Roof=CEILING,Ground=FLOOR"
   ```
3. Run `scripts/check_model.py` to check for open edges, flipped normals, or leftover small detail surfaces.

---

## 6. Civil / Site DWGs (Stadiums, Amphitheaters, Outdoor Venues)

- Civil DWGs are typically in **US Survey Feet** or **Meters** at State Plane coordinates (millions of feet from `(0, 0)`). Always shift the origin to **midfield / center court / downstage center** (`X = 0, Y = 0, Z = 0` at field or stage datum) before modeling — EASE loses floating-point precision at State Plane coordinates.
- Extract bowl tier contours (front rail, back wall, aisle breaks) and canopy/press-box overhangs.
- Leave the sky/perimeter open and validate with:
  ```bash
  python scripts/check_model.py "EASE_Model/Stadium_R1.dxf" --outdoor
  ```

---

## 7. Venues With No Drawings (USGS Lidar + Esri Aerial)

When a client has no architectural drawings (common for outdoor amphitheaters, stadiums, ballparks, and older civic venues):

1. **Footprint from Esri World Imagery / aerials:**
   - Measure the building or stadium footprint, field centerline, seating bowl edges, and press-box/canopy overhangs in a GIS viewer (QGIS, Google Earth Pro, or Esri World Imagery tiles).
   - Establish a local tangent plane origin at midfield or downstage center and rotate the field/stage axis to `+Y`.
2. **Elevations from USGS 3DEP Lidar (`.laz` / `.las` / 1 m DEM):**
   - Download the covering tile from the [USGS National Map](https://apps.nationalmap.gov/downloader/) (1-meter DEM GeoTIFF for ground/bowl terrain, or LPC `.laz` point cloud for grandstand steps, roof eaves, canopy heights, and light towers).
   - Sample ground/field datum (`Z = 0`), bowl rake slope (rise per tier), canopy height, and surrounding wall/berm heights from the lidar returns.
3. **Model & document:**
   - Simplify the seating bowl into clean planar faceted tiers (`AUDIENCE` faces at tier elevation) and flat canopy/press-box planes.
   - Validate with `--outdoor` (or closed if modeling an indoor shell from lidar roof heights + known interior clearances) and record the lidar dataset date, datum, and vertical accuracy in `MODEL NOTES.txt`.

---

## 8. EASE Focus `.fc3` Projects

An EASE Focus 3 `.fc3` file is a ZIP archive containing XML project data (audience zones, venue cross-section/2D/3D geometry, and loudspeaker array positions/angles).

1. Inspect the `.fc3` archive (`unzip -l project.fc3` or Python `zipfile`) to read the XML definitions for:
   - Audience area polygons and elevations (convert metres → feet).
   - Array hang points (`X, Y, Z`), horizontal/vertical aiming, and box splay angles.
2. Note that EASE Focus models are typically simplified 2.5D listening planes without full walls/ceilings — combine the Focus audience geometry with architectural drawings (or aerial/lidar bounds) to build the complete closed 3D room in `ease_cad.py`.
3. Export loudspeakers from EASE Focus directly as `.xld` (or convert coordinates into a CSV and run `scripts/xld.py write`) so the speakers land in the exact same coordinate frame when loaded into EASE 5 via **FILE > PROJECT > ADD**.
