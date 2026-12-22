"""Read architectural PDF drawing sets for EASE 5 room modeling.

Requires PyMuPDF (`pip install pymupdf`).

Subcommands:
    index <set.pdf> [--thumbs out_dir]
        List every sheet with page number, dimensions, and title-block text,
        plus optional thumbnail PNGs for quick visual triage.

    render <set.pdf> <page> <out.png> [--scale-in-per-ft 0.125] [--dpi 200]
           [--grid-ft 10] [--crop x0,y0,x1,y1]
        Render a single sheet (or a high-DPI cropped region in sheet feet) with
        a calibrated feet ruler grid aligned to the displayed sheet origin
        (bottom-left = (0, 0) ft).

    vectors <set.pdf> <page> [--scale-in-per-ft 0.125] [--min-len-ft 2.0]
        Extract vector line, rectangle, and quad edges from a vector PDF in
        displayed sheet feet (handles rotated pages).

    text <set.pdf> <page> [--scale-in-per-ft 0.125] [--pattern "CLG|AFF|EL\\.|TOS"]
        Extract text callouts with bottom-left (x, y) coordinates in displayed
        sheet feet, optionally filtered by a case-insensitive regex.

    calibrate --pdf-pts <pts> --known-ft <ft>
        Compute the exact inches-per-foot scale and points-per-foot factor
        from a measured PDF distance and a known architectural dimension.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _require_pymupdf():
    try:
        import pymupdf  # type: ignore

        return pymupdf
    except ImportError:
        try:
            import fitz  # type: ignore

            return fitz
        except ImportError as exc:
            raise SystemExit(
                "PyMuPDF is required for pdf_tools.py. Install it with:\n"
                "    pip install pymupdf"
            ) from exc


def _unrotated_pt_to_sheet_ft(page, pt, scale_in_per_ft: float) -> Tuple[float, float]:
    """Convert an unrotated PDF point (from get_drawings/get_text) to displayed sheet feet.

    Displayed sheet feet put (0, 0) at the bottom-left of the displayed page
    (`page.rect`), matching `render`'s ruler axes even on rotated pages.
    """
    pymupdf = _require_pymupdf()
    p = pymupdf.Point(pt) * page.rotation_matrix
    r = page.rect
    ppf = 72.0 * scale_in_per_ft
    return ((float(p.x) - float(r.x0)) / ppf, (float(r.y1) - float(p.y)) / ppf)


def _display_pt_to_sheet_ft(page_rect, x_pt: float, y_pt: float, scale_in_per_ft: float) -> Tuple[float, float]:
    """Convert displayed-page PDF points (`page.rect` frame) to bottom-left sheet feet."""
    ppf = 72.0 * scale_in_per_ft
    return ((float(x_pt) - float(page_rect.x0)) / ppf, (float(page_rect.y1) - float(y_pt)) / ppf)


def _parse_crop_ft(crop_str: str) -> Tuple[float, float, float, float]:
    """Parse 'x0,y0,x1,y1' in sheet feet, validating finiteness and non-zero span."""
    parts = [s.strip() for s in crop_str.split(",")]
    if len(parts) != 4:
        raise ValueError("--crop must have 4 comma-separated numbers: x0,y0,x1,y1 (in feet).")
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"Invalid --crop values '{crop_str}': expected numeric x0,y0,x1,y1.") from exc
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"--crop values must be finite: '{crop_str}'.")
    x0, y0, x1, y1 = vals
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"--crop requires x1 > x0 and y1 > y0 (got '{crop_str}').")
    return (x0, y0, x1, y1)


def _crop_ft_to_clip_rect(
    page_rect,
    crop_ft: Tuple[float, float, float, float],
    scale_in_per_ft: float,
):
    """Map a bottom-left sheet-feet crop (x0, y0, x1, y1) to a clamped PyMuPDF display clip Rect."""
    pymupdf = _require_pymupdf()
    x0_ft, y0_ft, x1_ft, y1_ft = crop_ft
    ppf = 72.0 * scale_in_per_ft
    req = pymupdf.Rect(
        float(page_rect.x0) + x0_ft * ppf,
        float(page_rect.y1) - y1_ft * ppf,
        float(page_rect.x0) + x1_ft * ppf,
        float(page_rect.y1) - y0_ft * ppf,
    )
    clamped = req & page_rect
    if clamped.is_empty or clamped.width <= 0 or clamped.height <= 0:
        w_ft = float(page_rect.width) / ppf
        h_ft = float(page_rect.height) / ppf
        raise ValueError(
            f"--crop {crop_ft} does not intersect the sheet (sheet bounds: X [0, {w_ft:.2f}] ft, Y [0, {h_ft:.2f}] ft)."
        )
    return clamped


def _pixmap_extent_ft(page_rect, pix, dpi: int, scale_in_per_ft: float) -> Tuple[float, float, float, float]:
    """Compute exact [x_min_ft, x_max_ft, y_min_ft, y_max_ft] covered by a rendered pixmap."""
    pts_per_px = 72.0 / float(dpi)
    x0_pt = float(pix.x) * pts_per_px
    y0_pt = float(pix.y) * pts_per_px
    x1_pt = float(pix.x + pix.width) * pts_per_px
    y1_pt = float(pix.y + pix.height) * pts_per_px
    x_min_ft, y_max_ft = _display_pt_to_sheet_ft(page_rect, x0_pt, y0_pt, scale_in_per_ft)
    x_max_ft, y_min_ft = _display_pt_to_sheet_ft(page_rect, x1_pt, y1_pt, scale_in_per_ft)
    return (x_min_ft, x_max_ft, y_min_ft, y_max_ft)


def _global_ticks(lo: float, hi: float, step: float) -> np.ndarray:
    """Return grid ticks aligned to global multiples of `step` inside [lo, hi]."""
    start = math.ceil((lo - 1e-9) / step) * step
    end = math.floor((hi + 1e-9) / step) * step
    if end < start:
        return np.array([], dtype=float)
    n = int(round((end - start) / step)) + 1
    return start + np.arange(n, dtype=float) * step


def cmd_index(pdf_path: Path, thumbs_dir: Optional[Path]) -> int:
    pymupdf = _require_pymupdf()
    with pymupdf.open(str(pdf_path)) as doc:
        if thumbs_dir:
            thumbs_dir.mkdir(parents=True, exist_ok=True)

        print(f"=== PDF Sheet Index: {pdf_path.name} ({len(doc)} pages) ===")
        for i, page in enumerate(doc, start=1):
            rect = page.rect
            w_in, h_in = rect.width / 72.0, rect.height / 72.0
            words = page.get_text("text").splitlines()
            summary = " | ".join(w.strip() for w in words if w.strip())[:140]
            print(f"Page {i:3d} ({w_in:4.1f}x{h_in:4.1f} in): {summary}")
            if thumbs_dir:
                pix = page.get_pixmap(dpi=60, colorspace=pymupdf.csRGB, alpha=False)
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
    crop_str: Optional[str] = None,
) -> int:
    if scale_in_per_ft <= 0 or grid_step_ft <= 0:
        raise SystemExit("--scale-in-per-ft and --grid-ft must be positive.")
    if dpi <= 0:
        raise SystemExit("--dpi must be positive.")

    crop_ft: Optional[Tuple[float, float, float, float]] = None
    if crop_str is not None:
        try:
            crop_ft = _parse_crop_ft(crop_str)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    pymupdf = _require_pymupdf()
    with pymupdf.open(str(pdf_path)) as doc:
        if page_num < 1 or page_num > len(doc):
            raise SystemExit(f"Page {page_num} out of range (1..{len(doc)}).")

        page = doc[page_num - 1]
        page_rect = page.rect
        clip = None
        if crop_ft is not None:
            try:
                clip = _crop_ft_to_clip_rect(page_rect, crop_ft, scale_in_per_ft)
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc

        pix = page.get_pixmap(dpi=dpi, clip=clip, colorspace=pymupdf.csRGB, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        x0_ft, x1_ft, y0_ft, y1_ft = _pixmap_extent_ft(page_rect, pix, dpi, scale_in_per_ft)

        # Size the figure from actual pixmap dimensions so cropped renders keep crisp detail
        # (capped at 6000 px on the long plot edge to stay memory-safe on huge Arch E sheets).
        out_dpi = 150
        max_plot_px = 6000
        scale_px = min(1.0, max_plot_px / max(pix.width, pix.height, 1))
        plot_w_in = max(pix.width * scale_px / out_dpi, 6.0)
        plot_h_in = max(pix.height * scale_px / out_dpi, 4.5)
        fig, ax = plt.subplots(figsize=(plot_w_in + 1.4, plot_h_in + 1.2), dpi=out_dpi)

        ax.imshow(img, extent=[x0_ft, x1_ft, y0_ft, y1_ft], origin="upper", interpolation="none")
        ax.set_xticks(_global_ticks(x0_ft, x1_ft, grid_step_ft))
        ax.set_yticks(_global_ticks(y0_ft, y1_ft, grid_step_ft))
        ax.set_xlim(x0_ft, x1_ft)
        ax.set_ylim(y0_ft, y1_ft)
        ax.grid(True, color="#0EA5E9", linestyle="--", linewidth=0.5, alpha=0.55)
        ax.set_xlabel("X (ft)")
        ax.set_ylabel("Y (ft)")
        crop_tag = f" | crop [{x0_ft:.1f}, {y0_ft:.1f}]–[{x1_ft:.1f}, {y1_ft:.1f}] ft" if crop_ft else ""
        ax.set_title(f"{pdf_path.name} — Page {page_num} (scale {scale_in_per_ft}\" = 1'-0\"{crop_tag})")

        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(str(out_png), dpi=out_dpi)
        plt.close(fig)
        print(f"Rendered page {page_num} ({pix.width}x{pix.height} px, {grid_step_ft} ft grid) -> {out_png}")
    return 0


def cmd_vectors(
    pdf_path: Path,
    page_num: int,
    scale_in_per_ft: float,
    min_len_ft: float,
) -> int:
    if scale_in_per_ft <= 0:
        raise SystemExit("--scale-in-per-ft must be positive.")

    pymupdf = _require_pymupdf()
    with pymupdf.open(str(pdf_path)) as doc:
        if page_num < 1 or page_num > len(doc):
            raise SystemExit(f"Page {page_num} out of range (1..{len(doc)}).")

        page = doc[page_num - 1]

        def emit_seg(p1, p2) -> Optional[Tuple[float, float, float, float, float]]:
            x0, y0 = _unrotated_pt_to_sheet_ft(page, p1, scale_in_per_ft)
            x1, y1 = _unrotated_pt_to_sheet_ft(page, p2, scale_in_per_ft)
            length = math.hypot(x1 - x0, y1 - y0)
            return (x0, y0, x1, y1, length) if length >= min_len_ft else None

        print("x0_ft,y0_ft,x1_ft,y1_ft,length_ft")
        count = 0
        for drawing in page.get_drawings():
            for item in drawing.get("items", []):
                kind = item[0]
                pairs: List[Tuple] = []
                if kind == "l":
                    pairs.append((item[1], item[2]))
                elif kind == "re":
                    r = item[1]
                    corners = [r.tl, r.tr, r.br, r.bl]
                    pairs.extend((corners[i], corners[(i + 1) % 4]) for i in range(4))
                elif kind == "qu":
                    q = item[1]
                    corners = [q.ul, q.ur, q.lr, q.ll]
                    pairs.extend((corners[i], corners[(i + 1) % 4]) for i in range(4))

                for p1, p2 in pairs:
                    seg = emit_seg(p1, p2)
                    if seg is not None:
                        print(f"{seg[0]:.3f},{seg[1]:.3f},{seg[2]:.3f},{seg[3]:.3f},{seg[4]:.3f}")
                        count += 1

        print(f"# Extracted {count} vector segments >= {min_len_ft} ft", file=sys.stderr)
    return 0


def extract_page_text(
    pdf_path: Path,
    page_num: int,
    scale_in_per_ft: float = 0.125,
    pattern: Optional[str] = None,
) -> List[Tuple[float, float, str]]:
    """Extract normalized text lines with displayed-sheet bottom-left (x_ft, y_ft)."""
    if scale_in_per_ft <= 0:
        raise ValueError("--scale-in-per-ft must be positive.")

    try:
        rx = re.compile(pattern, re.IGNORECASE) if pattern else None
    except re.error as exc:
        raise ValueError(f"Invalid --pattern regex '{pattern}': {exc}") from exc
    pymupdf = _require_pymupdf()
    rows: List[Tuple[float, float, str]] = []

    with pymupdf.open(str(pdf_path)) as doc:
        if page_num < 1 or page_num > len(doc):
            raise ValueError(f"Page {page_num} out of range (1..{len(doc)}).")

        page = doc[page_num - 1]
        data = page.get_text("dict")
        for block in data.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                clean = " ".join("".join(s.get("text", "") for s in spans).split())
                if not clean:
                    continue
                if rx and not rx.search(clean):
                    continue
                bbox = line.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                # Transform all 4 corners through rotation_matrix so bottom-left is
                # always true displayed bottom-left regardless of /Rotate.
                corners = [
                    _unrotated_pt_to_sheet_ft(page, (bbox[0], bbox[1]), scale_in_per_ft),
                    _unrotated_pt_to_sheet_ft(page, (bbox[2], bbox[1]), scale_in_per_ft),
                    _unrotated_pt_to_sheet_ft(page, (bbox[2], bbox[3]), scale_in_per_ft),
                    _unrotated_pt_to_sheet_ft(page, (bbox[0], bbox[3]), scale_in_per_ft),
                ]
                x_ft = min(c[0] for c in corners)
                y_ft = min(c[1] for c in corners)
                rows.append((x_ft, y_ft, clean))

    return rows


def cmd_text(
    pdf_path: Path,
    page_num: int,
    scale_in_per_ft: float,
    pattern: Optional[str],
) -> int:
    try:
        rows = extract_page_text(pdf_path, page_num, scale_in_per_ft=scale_in_per_ft, pattern=pattern)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    for x_ft, y_ft, clean in rows:
        print(f"({x_ft:.2f}, {y_ft:.2f}) ft : {clean}")
    print(f"--- {len(rows)} matching text lines ---")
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

    p_ren = sub.add_parser("render", help="Render a PDF page (or cropped region) with a calibrated feet ruler grid")
    p_ren.add_argument("pdf", help="Path to PDF drawing set")
    p_ren.add_argument("page", type=int, help="1-based page number")
    p_ren.add_argument("output", help="Output PNG path")
    p_ren.add_argument("--scale-in-per-ft", type=float, default=0.125, help='Scale in inches per foot (default 0.125 = 1/8"=1\')')
    p_ren.add_argument("--dpi", type=int, default=200, help="Render DPI (default 200)")
    p_ren.add_argument("--grid-ft", type=float, default=10.0, help="Ruler grid spacing in feet (default 10)")
    p_ren.add_argument("--crop", help="Optional crop window in sheet feet: x0,y0,x1,y1 (bottom-left origin)")

    p_vec = sub.add_parser("vectors", help="Extract vector line/rect/quad segments in feet")
    p_vec.add_argument("pdf", help="Path to PDF drawing set")
    p_vec.add_argument("page", type=int, help="1-based page number")
    p_vec.add_argument("--scale-in-per-ft", type=float, default=0.125, help="Scale in inches per foot")
    p_vec.add_argument("--min-len-ft", type=float, default=2.0, help="Minimum segment length in feet")

    p_txt = sub.add_parser("text", help="Extract text callouts with (x, y) sheet coordinates in feet")
    p_txt.add_argument("pdf", help="Path to PDF drawing set")
    p_txt.add_argument("page", type=int, help="1-based page number")
    p_txt.add_argument("--scale-in-per-ft", type=float, default=0.125, help="Scale in inches per foot")
    p_txt.add_argument("--pattern", help="Case-insensitive regex filter (e.g. 'CLG|AFF|EL\\.|TOS|STAGE')")

    p_cal = sub.add_parser("calibrate", help="Compute scale from a measured PDF distance and known dimension")
    p_cal.add_argument("--pdf-pts", type=float, required=True, help="Measured distance in PDF points (1/72 in)")
    p_cal.add_argument("--known-ft", type=float, required=True, help="Known architectural dimension in feet")

    args = parser.parse_args(argv)
    if args.cmd == "index":
        return cmd_index(Path(args.pdf), Path(args.thumbs) if args.thumbs else None)
    if args.cmd == "render":
        return cmd_render(
            Path(args.pdf),
            args.page,
            Path(args.output),
            args.scale_in_per_ft,
            args.dpi,
            args.grid_ft,
            crop_str=args.crop,
        )
    if args.cmd == "vectors":
        return cmd_vectors(Path(args.pdf), args.page, args.scale_in_per_ft, args.min_len_ft)
    if args.cmd == "text":
        return cmd_text(Path(args.pdf), args.page, args.scale_in_per_ft, args.pattern)
    if args.cmd == "calibrate":
        return cmd_calibrate(args.pdf_pts, args.known_ft)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
