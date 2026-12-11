"""Read architectural PDF drawing sets for EASE 5 room modeling.

Requires PyMuPDF (`pip install pymupdf`).

Subcommands:
    index <set.pdf> [--thumbs out_dir]
        List every sheet with page number, dimensions, and title-block text,
        plus optional thumbnail PNGs for quick visual triage.

    render <set.pdf> <page> <out.png> [--scale-in-per-ft 0.125] [--dpi 200]
        Render a single sheet (1-based page number) with a feet ruler grid
        overlaid using the architectural scale (e.g. 1/8" = 1'-0" -> 0.125).

    vectors <set.pdf> <page> [--scale-in-per-ft 0.125] [--min-len-ft 2.0]
        Extract vector line segments from a vector PDF in feet.

    calibrate --pdf-pts <pts> --known-ft <ft>
        Compute the exact inches-per-foot scale and points-per-foot factor
        from a measured PDF distance and a known architectural dimension.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _require_fitz():
    try:
        import fitz  # type: ignore
        return fitz
    except ImportError as exc:
        raise SystemExit(
            "PyMuPDF is required for pdf_tools.py. Install it with:\n"
            "    pip install pymupdf"
        ) from exc


def cmd_index(pdf_path: Path, thumbs_dir: Optional[Path]) -> int:
    fitz = _require_fitz()
    doc = fitz.open(str(pdf_path))
    if thumbs_dir:
        thumbs_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== PDF Sheet Index: {pdf_path.name} ({len(doc)} pages) ===")
    for i, page in enumerate(doc, start=1):
        rect = page.rect
        w_in, h_in = rect.width / 72.0, rect.height / 72.0
        # Grab title-block / headline text snippets
        words = page.get_text("text").splitlines()
        summary = " | ".join(w.strip() for w in words if w.strip())[:140]
        print(f"Page {i:3d} ({w_in:4.1f}x{h_in:4.1f} in): {summary}")
        if thumbs_dir:
            pix = page.get_pixmap(dpi=60)
            pix.save(str(thumbs_dir / f"page_{i:03d}.png"))

    if thumbs_dir:
        print(f"Saved thumbnails -> {thumbs_dir}")
    return 0


def cmd_render(
    pdf_path: Path,
    page_num: int,
    out_png: Path,
    scale_in_per_ft: float,
    dpi: int,
    grid_step_ft: float,
) -> int:
    fitz = _require_fitz()
    doc = fitz.open(str(pdf_path))
    if page_num < 1 or page_num > len(doc):
        raise SystemExit(f"Page {page_num} out of range (1..{len(doc)}).")

    page = doc[page_num - 1]
    pix = page.get_pixmap(dpi=dpi)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = img[:, :, :3]

    # Convert pixel extents to architectural feet using scale_in_per_ft (e.g. 0.125 for 1/8" = 1'-0")
    w_in = page.rect.width / 72.0
    h_in = page.rect.height / 72.0
    w_ft = w_in / scale_in_per_ft
    h_ft = h_in / scale_in_per_ft

    fig, ax = plt.subplots(figsize=(14, 10), dpi=150)
    ax.imshow(img, extent=[0, w_ft, 0, h_ft], origin="upper")
    ax.set_xticks(np.arange(0, w_ft + grid_step_ft, grid_step_ft))
    ax.set_yticks(np.arange(0, h_ft + grid_step_ft, grid_step_ft))
    ax.grid(True, color="#0EA5E9", linestyle="--", linewidth=0.5, alpha=0.55)
    ax.set_xlabel("X (ft)")
    ax.set_ylabel("Y (ft)")
    ax.set_title(f"{pdf_path.name} — Page {page_num} (scale {scale_in_per_ft}\" = 1'-0\")")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(out_png))
    plt.close(fig)
    print(f"Rendered page {page_num} with {grid_step_ft} ft ruler grid -> {out_png}")
    return 0


def cmd_vectors(
    pdf_path: Path,
    page_num: int,
    scale_in_per_ft: float,
    min_len_ft: float,
) -> int:
    fitz = _require_fitz()
    doc = fitz.open(str(pdf_path))
    if page_num < 1 or page_num > len(doc):
        raise SystemExit(f"Page {page_num} out of range (1..{len(doc)}).")

    page = doc[page_num - 1]
    h_pts = page.rect.height
    pts_per_ft = 72.0 * scale_in_per_ft

    print("x0_ft,y0_ft,x1_ft,y1_ft,length_ft")
    count = 0
    for drawing in page.get_drawings():
        for item in drawing.get("items", []):
            if item[0] == "l":  # line segment (p1, p2)
                p1, p2 = item[1], item[2]
                x0 = p1.x / pts_per_ft
                y0 = (h_pts - p1.y) / pts_per_ft
                x1 = p2.x / pts_per_ft
                y1 = (h_pts - p2.y) / pts_per_ft
                length = math.hypot(x1 - x0, y1 - y0)
                if length >= min_len_ft:
                    print(f"{x0:.3f},{y0:.3f},{x1:.3f},{y1:.3f},{length:.3f}")
                    count += 1
    print(f"# Extracted {count} vector segments >= {min_len_ft} ft", file=sys.stderr)
    return 0


def cmd_calibrate(pdf_pts: float, known_ft: float) -> int:
    if known_ft <= 0 or pdf_pts <= 0:
        raise SystemExit("Both --pdf-pts and --known-ft must be positive.")
    pts_per_ft = pdf_pts / known_ft
    in_per_ft = pts_per_ft / 72.0
    print(f"Points per foot: {pts_per_ft:.4f} pt/ft")
    print(f"Inches per foot: {in_per_ft:.6f} in/ft  (1/{1.0 / in_per_ft:.2f}\" = 1'-0\")")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and measure architectural PDF drawing sets.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="List PDF sheets and optionally save thumbnails")
    p_idx.add_argument("pdf", help="Path to PDF drawing set")
    p_idx.add_argument("--thumbs", help="Directory to write thumbnail PNGs")

    p_ren = sub.add_parser("render", help="Render a PDF page with a calibrated feet ruler grid")
    p_ren.add_argument("pdf", help="Path to PDF drawing set")
    p_ren.add_argument("page", type=int, help="1-based page number")
    p_ren.add_argument("output", help="Output PNG path")
    p_ren.add_argument("--scale-in-per-ft", type=float, default=0.125, help='Scale in inches per foot (default 0.125 = 1/8"=1\')')
    p_ren.add_argument("--dpi", type=int, default=200, help="Render DPI (default 200)")
    p_ren.add_argument("--grid-ft", type=float, default=10.0, help="Ruler grid spacing in feet (default 10)")

    p_vec = sub.add_parser("vectors", help="Extract vector line segments in feet")
    p_vec.add_argument("pdf", help="Path to PDF drawing set")
    p_vec.add_argument("page", type=int, help="1-based page number")
    p_vec.add_argument("--scale-in-per-ft", type=float, default=0.125, help="Scale in inches per foot")
    p_vec.add_argument("--min-len-ft", type=float, default=2.0, help="Minimum segment length in feet")

    p_cal = sub.add_parser("calibrate", help="Compute scale from a measured PDF distance and known dimension")
    p_cal.add_argument("--pdf-pts", type=float, required=True, help="Measured distance in PDF points (1/72 in)")
    p_cal.add_argument("--known-ft", type=float, required=True, help="Known architectural dimension in feet")

    args = parser.parse_args(argv)
    if args.cmd == "index":
        return cmd_index(Path(args.pdf), Path(args.thumbs) if args.thumbs else None)
    if args.cmd == "render":
        return cmd_render(Path(args.pdf), args.page, Path(args.output), args.scale_in_per_ft, args.dpi, args.grid_ft)
    if args.cmd == "vectors":
        return cmd_vectors(Path(args.pdf), args.page, args.scale_in_per_ft, args.min_len_ft)
    if args.cmd == "calibrate":
        return cmd_calibrate(args.pdf_pts, args.known_ft)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
