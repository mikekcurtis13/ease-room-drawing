"""Inspect client architectural DWGs and DXFs for EASE room modeling.

Subcommands:
    survey <file.dxf|dwg>
        Summarize units, extents, layers, entity types, and INSERT blocks.

    plot <file.dxf|dwg> <out.png> [--layers A,B] [--explode-blocks] [--units ft]
        Render a 2D plan plot with a coordinate grid in feet (explodes Revit
        view blocks automatically when --explode-blocks is set).

    walls <file.dxf|dwg> --layers A-WALL,WALLS [--explode-blocks]
        Dump wall line/polyline segment coordinates in feet.

    text <file.dxf|dwg> [--pattern "CLG|EL\\.|AFF|STAGE|TOS"] [--explode-blocks]
        Extract TEXT, MTEXT, and DIMENSION annotations with coordinates.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import ezdxf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ease_cad import UNIT_TO_INCHES, find_oda_converter

INSUNITS_MAP = {
    0: ("unitless", 1.0),
    1: ("in", 1.0 / 12.0),
    2: ("ft", 1.0),
    4: ("mm", 1.0 / 304.8),
    5: ("cm", 1.0 / 30.48),
    6: ("m", 1.0 / 0.3048),
}


def _open_cad(path: Path) -> Tuple[ezdxf.document.Drawing, Optional[tempfile.TemporaryDirectory]]:
    if path.suffix.lower() != ".dwg":
        return ezdxf.readfile(str(path)), None

    oda = find_oda_converter()
    if oda is None:
        raise FileNotFoundError(
            "ODA File Converter is required to read .dwg files. "
            "Install ODA File Converter or export the file as .dxf."
        )
    tmp = tempfile.TemporaryDirectory(prefix="ease_inspect_")
    in_dir = Path(tmp.name) / "in"
    out_dir = Path(tmp.name) / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    shutil.copy2(path, in_dir / path.name)
    cmd = [str(oda), str(in_dir), str(out_dir), "ACAD2018", "DXF", "0", "1", "*.dwg"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    dxf_out = out_dir / (path.stem + ".dxf")
    if res.returncode != 0 or not dxf_out.is_file():
        tmp.cleanup()
        raise RuntimeError(f"ODA conversion failed: {res.stderr or res.stdout}")
    return ezdxf.readfile(str(dxf_out)), tmp


def _iter_entities(msp, explode_blocks: bool = False, max_depth: int = 4):
    """Yield entities from modelspace, recursively exploding INSERT blocks (e.g. Revit views)."""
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
    return INSUNITS_MAP.get(ins, ("in (assumed)", 1.0 / 12.0))


def _extract_2d_segments(
    entities,
    scale_ft: float,
    layer_filter: Optional[set] = None,
) -> List[Tuple[str, Tuple[float, float], Tuple[float, float]]]:
    """Extract 2D line segments (layer, (x0, y0), (x1, y1)) in feet."""
    segs: List[Tuple[str, Tuple[float, float], Tuple[float, float]]] = []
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
            pts = [(p[0] * scale_ft, p[1] * scale_ft) for p in ent.get_points("xy")]
            for i in range(len(pts) - 1):
                segs.append((layer, pts[i], pts[i + 1]))
            if ent.closed and len(pts) >= 3:
                segs.append((layer, pts[-1], pts[0]))
        elif t == "POLYLINE" and not ent.is_poly_face_mesh:
            pts = [(v.dxf.location.x * scale_ft, v.dxf.location.y * scale_ft) for v in ent.vertices]
            for i in range(len(pts) - 1):
                segs.append((layer, pts[i], pts[i + 1]))
            if ent.is_closed and len(pts) >= 3:
                segs.append((layer, pts[-1], pts[0]))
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
        for _, a, b in segs:
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#1E293B", linewidth=0.5, alpha=0.85)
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
        print(f"layer,x0_ft,y0_ft,x1_ft,y1_ft,length_ft")
        for lyr, a, b in segs:
            length = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
            if length < 0.1:
                continue
            print(f"{lyr},{a[0]:.3f},{a[1]:.3f},{b[0]:.3f},{b[1]:.3f},{length:.3f}")
        return 0
    finally:
        if tmp:
            tmp.cleanup()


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
                text_val = ent.dxf.text or f"{ent.get_measurement() * scale_ft:.2f} ft"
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
