"""Tests for pdf_tools.py (rotation/cropbox pixel agreement, crops, text, and CLI)."""

from pathlib import Path
import sys

import numpy as np
import pytest

pymupdf = pytest.importorskip("pymupdf")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from pdf_tools import (
    _crop_ft_to_clip_rect,
    _parse_crop_ft,
    _pixmap_extent_ft,
    cmd_calibrate,
    cmd_index,
    cmd_render,
    cmd_text,
    cmd_vectors,
    extract_page_text,
)


def _make_rotated_cropbox_pdf(path: Path, rotation: int) -> Path:
    """Create a synthetic architectural sheet with an offset CropBox and /Rotate."""
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=400)
    page.set_cropbox(pymupdf.Rect(50, 40, 450, 340))  # 400 x 300 pt visible area
    # Draw a bright red 100 pt line and bright blue ceiling callout in natural unrotated frame
    page.draw_line(pymupdf.Point(80, 60), pymupdf.Point(180, 60), color=(1, 0, 0), width=4)
    page.insert_text(pymupdf.Point(80, 120), "CLG 18'-0\" AFF", fontsize=14, color=(0, 0, 1))
    page.insert_text(pymupdf.Point(80, 200), "STORAGE CLOSET", fontsize=12, color=(0, 0, 0))
    page.set_rotation(rotation)
    doc.save(str(path))
    doc.close()
    return path


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_vectors_text_and_crop_match_rendered_pixels_under_rotation(tmp_path: Path, capsys, rotation: int):
    """vectors, text, and render --crop must match actual rendered pixels at all 4 rotations."""
    pdf_path = _make_rotated_cropbox_pdf(tmp_path / f"sheet_{rotation}.pdf", rotation)
    scale = 0.25  # 1/4" = 1'-0" -> 18 pt/ft
    ppf = 72.0 * scale

    # Extract vectors via CLI
    rc = cmd_vectors(pdf_path, page_num=1, scale_in_per_ft=scale, min_len_ft=1.0)
    assert rc == 0
    lines = [ln for ln in capsys.readouterr().out.strip().splitlines() if ln and not ln.startswith("x0_ft")]
    assert len(lines) == 1
    x0_ft, y0_ft, x1_ft, y1_ft, length_ft = [float(v) for v in lines[0].split(",")]
    assert abs(length_ft - (100.0 / ppf)) < 0.05

    # Ground truth: locate actual rendered RED (line) and BLUE (text) pixels at 72 dpi (1 px = 1 pt)
    with pymupdf.open(str(pdf_path)) as doc:
        page = doc[0]
        pix72 = page.get_pixmap(dpi=72, alpha=False)
        arr = np.frombuffer(pix72.samples, dtype=np.uint8).reshape(pix72.height, pix72.width, 3)

        red_ys, red_xs = np.where((arr[:, :, 0] > 200) & (arr[:, :, 1] < 50) & (arr[:, :, 2] < 50))
        assert len(red_xs) > 0
        px_x_min_ft = float(red_xs.min()) / ppf
        px_x_max_ft = float(red_xs.max()) / ppf
        px_y_min_ft = float(pix72.height - red_ys.max()) / ppf
        px_y_max_ft = float(pix72.height - red_ys.min()) / ppf

        # Vector endpoints must match rendered red pixels within ~0.25 ft (stroke width tolerance)
        assert abs(min(x0_ft, x1_ft) - px_x_min_ft) < 0.25
        assert abs(max(x0_ft, x1_ft) - px_x_max_ft) < 0.25
        assert abs(min(y0_ft, y1_ft) - px_y_min_ft) < 0.25
        assert abs(max(y0_ft, y1_ft) - px_y_max_ft) < 0.25

        # Rendered blue pixels for "CLG 18'-0\" AFF"
        blu_ys, blu_xs = np.where((arr[:, :, 2] > 200) & (arr[:, :, 0] < 50) & (arr[:, :, 1] < 50))
        assert len(blu_xs) > 0
        blu_x_min_ft = float(blu_xs.min()) / ppf
        blu_y_min_ft = float(pix72.height - blu_ys.max()) / ppf

        # Crop around the vector midpoint and verify the returned clip & extent contain it
        mx, my = 0.5 * (x0_ft + x1_ft), 0.5 * (y0_ft + y1_ft)
        crop = (max(0.0, mx - 2.0), max(0.0, my - 2.0), mx + 2.0, my + 2.0)
        clip = _crop_ft_to_clip_rect(page.rect, crop, scale)
        pix_crop = page.get_pixmap(dpi=144, clip=clip, alpha=False)
        ex0, ex1, ey0, ey1 = _pixmap_extent_ft(page.rect, pix_crop, 144, scale)
        assert ex0 <= mx <= ex1
        assert ey0 <= my <= ey1

    # Text extraction matches rendered blue pixels (within font descent/ascent padding ~0.5 ft)
    rows = extract_page_text(pdf_path, page_num=1, scale_in_per_ft=scale, pattern=r"clg|aff")
    assert len(rows) == 1
    tx, ty, txt = rows[0]
    assert "CLG 18'-0\" AFF" in txt
    assert abs(tx - blu_x_min_ft) < 0.5
    assert abs(ty - blu_y_min_ft) < 0.5

    # No-match filter returns empty cleanly
    assert extract_page_text(pdf_path, page_num=1, scale_in_per_ft=scale, pattern="NONEXISTENT_TAG") == []


def test_render_crop_preserves_high_dpi_above_floor(tmp_path: Path):
    """High-DPI crop exceeding the 6-inch figure floor must not be downsampled to 14x10@150."""
    from PIL import Image

    pdf_path = _make_rotated_cropbox_pdf(tmp_path / "plan.pdf", rotation=0)
    out_png = tmp_path / "crop_hi.png"
    # Crop 16 x 12 ft at 1/4"=1' and 600 DPI -> 4 x 3 in -> 2400 x 1800 px pixmap (well above 900 px floor)
    rc = cmd_render(
        pdf_path,
        page_num=1,
        out_png=out_png,
        scale_in_per_ft=0.25,
        dpi=600,
        grid_step_ft=10.0,
        crop_str="2,2,18,14",
    )
    assert rc == 0
    assert out_png.is_file()
    with Image.open(out_png) as im:
        assert im.width >= 2400
        assert im.height >= 1800


def test_text_invalid_regex_exits_cleanly(tmp_path: Path):
    pdf_path = _make_rotated_cropbox_pdf(tmp_path / "plan.pdf", rotation=0)
    with pytest.raises(SystemExit) as exc:
        cmd_text(pdf_path, page_num=1, scale_in_per_ft=0.25, pattern="[unclosed")
    assert "Invalid --pattern regex" in str(exc.value)


def test_parse_crop_and_bounds_validation():
    assert _parse_crop_ft("10, 20, 50, 80") == (10.0, 20.0, 50.0, 80.0)
    for bad in ("10,20,30", "a,b,c,d", "nan,0,10,10", "10,0,10,10", "20,0,10,10", "0,20,10,10"):
        with pytest.raises(ValueError):
            _parse_crop_ft(bad)

    rect = pymupdf.Rect(0, 0, 144, 144)  # 16 x 16 ft at 1/8"=1' (9 pt/ft)
    with pytest.raises(ValueError):
        _crop_ft_to_clip_rect(rect, (50.0, 50.0, 60.0, 60.0), scale_in_per_ft=0.125)


def test_index_and_calibrate(tmp_path: Path, capsys):
    pdf_path = _make_rotated_cropbox_pdf(tmp_path / "set.pdf", rotation=0)
    thumbs = tmp_path / "thumbs"
    assert cmd_index(pdf_path, thumbs) == 0
    assert (thumbs / "page_001.png").is_file()
    out = capsys.readouterr().out
    assert "CLG" in out

    assert cmd_calibrate(288.0, 32.0) == 0
    cal_out = capsys.readouterr().out
    assert "0.125000 in/ft" in cal_out
