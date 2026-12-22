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
3. Render key sheets with a calibrated feet ruler overlay (bottom-left of displayed sheet = `(0, 0)` ft), then zoom into the target room or section with `--crop x0,y0,x1,y1` at full DPI so small dimension strings stay sharp:
   ```bash
   python scripts/pdf_tools.py render "Arch_Set.pdf" 5 plan_ruler.png --scale-in-per-ft 0.125 --grid-ft 10
   python scripts/pdf_tools.py render "Arch_Set.pdf" 5 room_crop.png --scale-in-per-ft 0.125 --crop 35,15,135,95 --dpi 250 --grid-ft 5
   ```
4. Extract elevation/ceiling text callouts and exact vector line segments in the same displayed-sheet feet frame (rotated sheets are handled automatically):
   ```bash
   python scripts/pdf_tools.py text "Arch_Set.pdf" 8 --scale-in-per-ft 0.125 --pattern "CLG|AFF|EL\\.|TOS|STAGE|BALC"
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

## 7. Venues With No Drawings (Google Maps / Earth + USGS Lidar + Esri Aerial)

When a client has no architectural drawings (common for outdoor amphitheaters, stadiums, ballparks, churches, and older civic venues):

1. **Footprint from Google Maps / Google Earth / Esri Aerials:**
   - Measure the building or stadium footprint, field centerline, seating bowl edges, and press-box/canopy overhangs in Google Maps (Measure Distance), Google Earth Pro (`.kml` / `.kmz` polygons), or Esri World Imagery tiles.
   - Establish a local tangent plane origin at midfield or downstage center and rotate the field/stage axis to `+Y`.
2. **Elevations from USGS 3DEP Lidar (`.laz` / `.las` / 1 m DEM):**
   - Download the covering tile from the [USGS National Map](https://apps.nationalmap.gov/downloader/) (1-meter DEM GeoTIFF for ground/bowl terrain, or LPC `.laz` point cloud for grandstand steps, roof eaves, canopy heights, and light towers).
   - Sample ground/field datum (`Z = 0`), bowl rake slope (rise per tier), canopy height, and surrounding wall/berm heights from the lidar returns.
3. **Model & document:**
   - Simplify the seating bowl into clean planar faceted tiers (`AUDIENCE` faces at tier elevation) and flat canopy/press-box planes.
   - Validate with `--outdoor` (or closed if modeling an indoor shell from lidar roof heights + known interior clearances) and record the lidar dataset date, datum, and vertical accuracy in `MODEL NOTES.txt`.

---

## 8. Other Architect, Electrician & Integrator Formats

- **BIM & 3D Exports (Revit `.rvt`, IFC `.ifc`, Navisworks `.nwd`/`.fbx`, Rhino `.3dm`, `.dae`/`.stl`/`.obj`):**
  - Ask the architect/GC for a **3D DXF/DWG** (surfaces/polyface meshes) or **OBJ** export filtered to walls, floors, ceilings, glazing, and balconies (hide furniture, MEP ducts, and structural steel).
  - Run `scripts/skp_to_dxf.py` on `.obj` exports and `scripts/merge_coplanar.py` on any triangle-soup DXF/DWG to collapse facets into one polyface per flat surface.
- **Electrical / MEP / Lighting / Rigging Drawings (`E-` / `M-` / `S-` sheets):**
  - Electrical Reflected Ceiling Plans (RCPs) and structural steel plans often carry the **exact ceiling cloud heights, soffit drops, truss/bar-joist trim heights, and catwalk elevations** missing from architectural floor plans. Cross-check `AFF` (Above Finished Floor) tags via `inspect_cad.py text` or `pdf_tools.py render`.
- **Integrator Acoustic Projects (EASE Focus `.fc3`, d&b ArrayCalc, L-Acoustics Soundvision):**
  - **EASE Focus `.fc3`** is a ZIP archive containing XML audience polygons and array coordinates/angles; export loudspeakers as `.xld` (or convert coordinates to CSV → `scripts/xld.py write`).
  - **ArrayCalc** exports AFMG `.xld` natively (readable directly by `scripts/xld.py read`).
  - **Soundvision** exports `.dxf` room geometry (run through `scripts/merge_coplanar.py`) and text/CSV speaker tables (convert to CSV → `scripts/xld.py write`).
  - **EASE 5 `.eprj`** files are encrypted — ask the integrator for `.dxf`/`.dwg` room export + `.xld` loudspeaker export.
