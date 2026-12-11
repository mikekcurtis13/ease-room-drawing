"""Inspect client architectural DWGs and DXFs for EASE room modeling.

Subcommands:
    survey <file.dxf|dwg> [--explode-blocks]
        Summarize units, extents, layers, entity types, and INSERT blocks.

    plot <file.dxf|dwg> <out.png> [--layers A,B] [--explode-blocks] [--units ft]
        Render a 2D plan plot with a coordinate grid in feet (explodes Revit
        view blocks when --explode-blocks is set).

    walls <file.dxf|dwg> [--layers A-WALL,WALLS] [--explode-blocks]
        Dump wall line/polyline/arc segment coordinates in feet (proper CSV).

    text <file.dxf|dwg> [--pattern "CLG|EL\\.|AFF|STAGE|TOS"] [--explode-blocks]
        Extract TEXT, MTEXT, and DIMENSION annotations (expanding "<>") with coordinates.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import ezdxf
import matplotlib

matplotlib.use("Agg")
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ease_cad import UNIT_TO_INCHES, convert_dwg_to_temp_dxf

INSUNITS_MAP = {
    1: ("in", 1.0 / 12.0),
    2: ("ft", 1.0),
    4: ("mm", 1.0 / 304.8),
    5: ("cm", 1.0 / 30.48),
    6: ("m", 1.0 / 0.3048),
    21: ("us_ft", 1.0),
}


def _open_cad(path: Path):
    if path.suffix.lower() != ".dwg":
        return ezdxf.readfile(str(path)), None
    dxf_out, tmp = convert_dwg_to_temp_dxf(path)
    try:
        return ezdxf.readfile(str(dxf_out)), tmp
    except Exception:
        tmp.cleanup()
        raise


def _iter_entities(msp, explode_blocks: bool = False, max_depth: int = 4):
    def _walk(entities, depth: int):
        for ent in entities:
            if explode_blocks and ent.dxftype() == "INSERT" and depth < max_depth:
                try:
                    yield from _walk(ent.virtual_entities(), depth + 1)
                except Exception:
                    yield ent
            else:
                yield ent

    yield from _walk(msp, 0)


def _scale_to_feet(doc: ezdxf.document.Drawing, override: Optional[str]) -> Tuple[str, float]:
    if override:
        key = override.lower()
        return key, UNIT_TO_INCHES[key] / 12.0
    ins = int(doc.header.get("$INSUNITS", 0))
    if ins in INSUNITS_MAP:
        return INSUNITS_MAP[ins]
    print(
        f"[inspect_cad] WARNING: $INSUNITS={ins} (unitless/unknown); assuming inches. "
        "Pass --units to override.",
        file=sys.stderr,
    )
    return ("in (assumed)", 1.0 / 12.0)


def _extract_2d_segments(
    entities,
    scale_ft: float,
    layer_filter: Optional[set] = None,
) -> List[Tuple[str, Tuple[float, float], Tuple[float, float]]]:
    """Extract 2D WCS line segments (including flattened arcs/circles/bulges) in feet."""
    segs: List[Tuple[str, Tuple[float, float], Tuple[float, float]]] = []
    # Chord sagitta tolerance ~0.1 ft in native units
    sagitta = 0.1 / max(scale_ft, 1e-6)

    for ent in entities:
        layer = ent.dxf.layer
        if layer_filter and layer.upper() not in layer_filter:
            continue
        t = ent.dxftype()
        if t == "LINE":
            s = ent.dxf.start
            e = ent.dxf.end
            segs.append((layer, (s.x * scale_ft, s.y * scale_ft), (e.x * scale_ft, e.y * scale_ft)))
        elif t == "LWPOLYLINE":
            # Use WCS vertices (handles mirrored OCS extrusion=(0,0,-1)) and flatten bulges
            has_bulge = any(abs(p[4]) > 1e-9 for p in ent.get_points("xyseb"))
            if has_bulge:
                ocs = ent.ocs()
                pts = [ocs.to_wcs(p) for p in ent.flattening(sagitta)]
                pts_ft = [(p.x * scale_ft, p.y * scale_ft) for p in pts]
            else:
                pts_ft = [(p.x * scale_ft, p.y * scale_ft) for p in ent.vertices_in_wcs()]
                if ent.closed and len(pts_ft) >= 3:
                    pts_ft.append(pts_ft[0])
            for i in range(len(pts_ft) - 1):
                segs.append((layer, pts_ft[i], pts_ft[i + 1]))
        elif t == "POLYLINE" and (ent.is_2d_polyline or ent.is_3d_polyline):
            pts_ft = [(p.x * scale_ft, p.y * scale_ft) for p in ent.points_in_wcs()]
            if ent.is_closed and len(pts_ft) >= 3:
                pts_ft.append(pts_ft[0])
            for i in range(len(pts_ft) - 1):
                segs.append((layer, pts_ft[i], pts_ft[i + 1]))
        elif t in ("ARC", "CIRCLE"):
            try:
                pts_ft = [(p.x * scale_ft, p.y * scale_ft) for p in ent.flattening(sagitta)]
                for i in range(len(pts_ft) - 1):
                    segs.append((layer, pts_ft[i], pts_ft[i + 1]))
            except Exception:
                continue
    return segs


def cmd_survey(path: Path, explode_blocks: bool) -> int:
    doc, tmp = _open_cad(path)
    try:
        unit_name, scale_ft = _scale_to_feet(doc, None)
        ents = list(_iter_entities(doc.modelspace(), explode_blocks=explode_blocks))
        type_counts = Counter(e.dxftype() for e in ents)
        layer_counts = Counter(e.dxf.layer for e in ents)

        print(f"=== CAD Survey: {path.name} ===")
        print(f"DXF version: {doc.dxfversion} | $INSUNITS={doc.header.get('$INSUNITS', 0)} ({unit_name})")
        print(f"Entities:    {len(ents)} (explode_blocks={explode_blocks})")
        print("Entity types:")
        for et, cnt in type_counts.most_common():
            print(f"  {et:16s} {cnt}")
        print(f"Top layers ({len(layer_counts)} total):")
        for lyr, cnt in layer_counts.most_common(30):
            print(f"  {lyr:32s} {cnt}")

        segs = _extract_2d_segments(ents, scale_ft)
        if segs:
            xs = [p[0] for _, a, b in segs for p in (a, b)]
            ys = [p[1] for _, a, b in segs for p in (a, b)]
            print(f"2D Extents (ft): X [{min(xs):.2f}, {max(xs):.2f}] | Y [{min(ys):.2f}, {max(ys):.2f}]")
        return 0
    finally:
        if tmp:
            tmp.cleanup()


def cmd_plot(
    path: Path,
    out_png: Path,
    layers: Optional[str],
    explode_blocks: bool,
    units: Optional[str],
) -> int:
    doc, tmp = _open_cad(path)
    try:
        _, scale_ft = _scale_to_feet(doc, units)
        lfilter = {s.strip().upper() for s in layers.split(",") if s.strip()} if layers else None
        ents = _iter_entities(doc.modelspace(), explode_blocks=explode_blocks)
        segs = _extract_2d_segments(ents, scale_ft, layer_filter=lfilter)
        if not segs:
            print("No 2D linework found matching filter.")
            return 1

        fig, ax = plt.subplots(figsize=(12, 10), dpi=150)
        lc = LineCollection([(a, b) for _, a, b in segs], colors="#1E293B", linewidths=0.5, alpha=0.85)
        ax.add_collection(lc)
        ax.autoscale()
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.set_xlabel("X (ft)")
        ax.set_ylabel("Y (ft)")
        ax.set_title(f"{path.name} ({len(segs)} segments)")
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(str(out_png))
        plt.close(fig)
        print(f"Saved coordinate-grid plot ({len(segs)} segments) -> {out_png}")
        return 0
    finally:
        if tmp:
            tmp.cleanup()


def cmd_walls(path: Path, layers: Optional[str], explode_blocks: bool, units: Optional[str]) -> int:
    doc, tmp = _open_cad(path)
    try:
        _, scale_ft = _scale_to_feet(doc, units)
        lfilter = {s.strip().upper() for s in layers.split(",") if s.strip()} if layers else None
        ents = _iter_entities(doc.modelspace(), explode_blocks=explode_blocks)
        segs = _extract_2d_segments(ents, scale_ft, layer_filter=lfilter)
        writer = csv.writer(sys.stdout)
        writer.writerow(["layer", "x0_ft", "y0_ft", "x1_ft", "y1_ft", "length_ft"])
        for lyr, a, b in segs:
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            if length < 0.1:
                continue
            writer.writerow([lyr, f"{a[0]:.3f}", f"{a[1]:.3f}", f"{b[0]:.3f}", f"{b[1]:.3f}", f"{length:.3f}"])
        return 0
    finally:
        if tmp:
            tmp.cleanup()


def _format_dimension_text(ent, scale_ft: float) -> str:
    raw = (ent.dxf.text or "").strip()
    try:
        meas_ft = ent.get_measurement() * scale_ft
        meas_str = f"{meas_ft:.2f} ft"
    except Exception:
        meas_str = ""
    if not raw or raw == "<>":
        return meas_str
    if "<>" in raw and meas_str:
        return raw.replace("<>", meas_str)
    return raw


def cmd_text(path: Path, pattern: Optional[str], explode_blocks: bool, units: Optional[str]) -> int:
    doc, tmp = _open_cad(path)
    try:
        _, scale_ft = _scale_to_feet(doc, units)
        rx = re.compile(pattern, re.IGNORECASE) if pattern else None
        ents = _iter_entities(doc.modelspace(), explode_blocks=explode_blocks)
        found = 0
        for ent in ents:
            t = ent.dxftype()
            text_val = ""
            pos = (0.0, 0.0)
            if t == "TEXT":
                text_val = ent.dxf.text
                ins = ent.dxf.insert
                pos = (ins.x * scale_ft, ins.y * scale_ft)
            elif t == "MTEXT":
                text_val = ent.plain_text()
                ins = ent.dxf.insert
                pos = (ins.x * scale_ft, ins.y * scale_ft)
            elif t == "DIMENSION":
                text_val = _format_dimension_text(ent, scale_ft)
                dp = ent.dxf.defpoint
                pos = (dp.x * scale_ft, dp.y * scale_ft)
            else:
                continue

            clean = " ".join(text_val.split())
            if not clean:
                continue
            if rx and not rx.search(clean):
                continue
            print(f"[{ent.dxf.layer}] ({pos[0]:.2f}, {pos[1]:.2f}) ft : {clean}")
            found += 1
        print(f"--- {found} matching text/dimension entities ---")
        return 0
    finally:
        if tmp:
            tmp.cleanup()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect client DWGs/DXFs for EASE room modeling.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_surv = sub.add_parser("survey", help="Summarize layers, units, entity types, and extents")
    p_surv.add_argument("file", help="Input DXF or DWG file")
    p_surv.add_argument("--explode-blocks", action="store_true", help="Explode INSERT blocks (e.g. Revit views)")

    p_plot = sub.add_parser("plot", help="Render 2D plan plot with coordinate grid in feet")
    p_plot.add_argument("file", help="Input DXF or DWG file")
    p_plot.add_argument("output", help="Output PNG path")
    p_plot.add_argument("--layers", help="Comma-separated layer names to include")
    p_plot.add_argument("--explode-blocks", action="store_true", help="Explode INSERT blocks")
    p_plot.add_argument("--units", choices=["in", "ft", "m", "cm", "mm"], help="Override file units")

    p_walls = sub.add_parser("walls", help="Print wall segment coordinates in feet")
    p_walls.add_argument("file", help="Input DXF or DWG file")
    p_walls.add_argument("--layers", help="Comma-separated wall layer names")
    p_walls.add_argument("--explode-blocks", action="store_true", help="Explode INSERT blocks")
    p_walls.add_argument("--units", choices=["in", "ft", "m", "cm", "mm"], help="Override file units")

    p_text = sub.add_parser("text", help="Extract dimensions, levels, and height callouts")
    p_text.add_argument("file", help="Input DXF or DWG file")
    p_text.add_argument("--pattern", help="Regex filter (e.g. 'CLG|AFF|EL\\.|STAGE')")
    p_text.add_argument("--explode-blocks", action="store_true", help="Explode INSERT blocks")
    p_text.add_argument("--units", choices=["in", "ft", "m", "cm", "mm"], help="Override file units")

    args = parser.parse_args(argv)
    path = Path(args.file)
    if args.cmd == "survey":
        return cmd_survey(path, args.explode_blocks)
    if args.cmd == "plot":
        return cmd_plot(path, Path(args.output), args.layers, args.explode_blocks, args.units)
    if args.cmd == "walls":
        return cmd_walls(path, args.layers, args.explode_blocks, args.units)
    if args.cmd == "text":
        return cmd_text(path, args.pattern, args.explode_blocks, args.units)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
