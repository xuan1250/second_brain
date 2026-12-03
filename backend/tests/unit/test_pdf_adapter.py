"""Unit tests for the pypdfium2 visual PDF adapter and synthetic PDF test builder."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pypdfium2 as pdfium
import pytest

TESTS_DIR = Path(__file__).resolve().parents[1]
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from pdf_test_utils import PdfTestBuilder, load_pdf_adapter, slice_pdf_pages  # noqa: E402

_pdf_adapter = load_pdf_adapter()
PdfPageView = _pdf_adapter.PdfPageView
VisualPoint = _pdf_adapter.VisualPoint
VisualRect = _pdf_adapter.VisualRect
ensure_page_view = _pdf_adapter.ensure_page_view
iter_page_views = _pdf_adapter.iter_page_views
open_pdf = _pdf_adapter.open_pdf


def _assemble_pdf(objs: list[bytes], root_obj: int = 1) -> bytes:
    """Assemble a minimal valid PDF 1.4 byte buffer with an exact xref table."""
    chunks: list[bytes] = [b"%PDF-1.4\n"]
    offsets: list[int] = [0]
    for idx, body in enumerate(objs, start=1):
        offsets.append(sum(len(c) for c in chunks))
        chunks.append(f"{idx} 0 obj\n".encode("ascii"))
        chunks.append(body)
        chunks.append(b"\nendobj\n")
    xref_pos = sum(len(c) for c in chunks)
    chunks.append(f"xref\n0 {len(objs) + 1}\n".encode("ascii"))
    chunks.append(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        chunks.append(f"{off:010d} 00000 n \n".encode("ascii"))
    chunks.append(
        f"trailer << /Size {len(objs) + 1} /Root {root_obj} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return b"".join(chunks)


def test_visual_point_and_rect_interface() -> None:
    pt = VisualPoint(12.5, 34.25)
    assert pt.x == 12.5 and pt.y == 34.25
    assert list(pt) == [12.5, 34.25]
    assert pt[0] == 12.5 and pt[1] == 34.25
    assert len(pt) == 2

    rect = VisualRect(10.123, 20.456, 50.789, 80.321)
    assert rect.width == pytest.approx(40.666)
    assert rect.height == pytest.approx(59.865)
    assert len(rect) == 4
    assert tuple(rect) == (10.123, 20.456, 50.789, 80.321)
    assert rect[0] == 10.123 and rect[3] == 80.321
    assert rect.round(2) == VisualRect(10.12, 20.46, 50.79, 80.32)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_rotation_visual_coordinates_match_rendered_pixels(rotation: int) -> None:
    builder = PdfTestBuilder()
    page = builder.new_page(500.0, 300.0, rotation=rotation)
    page.draw_rect((80.0, 50.0, 140.0, 90.0), color=(0, 0, 0), width=1.0, fill=(0, 0, 0))
    page.insert_text((220.0, 180.0), "TAG-01", fontsize=14.0, fontname="helv")
    pdf_bytes = builder.to_bytes()

    with open_pdf(pdf_bytes) as doc:
        pv = doc[0]
        assert pv.rotation == rotation
        assert pv.rect == VisualRect(0.0, 0.0, 500.0, 300.0)
        assert pv.rect.width == pytest.approx(500.0)
        assert pv.rect.height == pytest.approx(300.0)

        drawings = pv.get_visual_drawings()
        assert len(drawings) == 1
        re_items = [item for item in drawings[0]["items"] if item[0] == "re"]
        assert len(re_items) == 1
        vr = re_items[0][1]
        assert vr.x0 == pytest.approx(80.0, abs=1.0)
        assert vr.y0 == pytest.approx(50.0, abs=1.0)
        assert vr.x1 == pytest.approx(140.0, abs=1.0)
        assert vr.y1 == pytest.approx(90.0, abs=1.0)

        words = pv.get_visual_words()
        assert len(words) == 1
        wx0, wy0, wx1, wy1, wtext, *_ = words[0]
        assert wtext == "TAG-01"
        assert 215.0 <= wx0 <= 230.0
        assert 160.0 <= wy0 <= 185.0
        assert wx1 > wx0 and wy1 > wy0

        rgb = pv.render_rgb(dpi=72)
        assert rgb.shape == (300, 500, 3)
        assert rgb.dtype == np.uint8
        # Check dark pixel centroid inside expected rectangle quadrant (left half, top half)
        sub = rgb[40:100, 70:150]
        ys, xs = np.where(sub.min(axis=2) < 128)
        assert len(xs) > 100
        cx = float(xs.mean()) + 70.0
        cy = float(ys.mean()) + 40.0
        assert cx == pytest.approx(110.0, abs=2.0)
        assert cy == pytest.approx(70.0, abs=2.0)


@pytest.mark.parametrize("rotation", [0, 90])
def test_cropbox_offset_normalization_and_rendered_alignment(rotation: int) -> None:
    # MediaBox [0 0 600 800], CropBox [100 150 500 650] -> unrotated 400 x 500
    # Draw filled rect in PDF space at [160, 250, 220, 310] (60x60)
    stream = b"0 0 0 rg 160 250 60 60 re f\n"
    pdf_bytes = _assemble_pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] "
                f"/CropBox [100 150 500 650] /Rotate {rotation} /Contents 4 0 R >>"
            ).encode("ascii"),
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream",
        ]
    )

    with open_pdf(pdf_bytes) as doc:
        pv = doc[0]
        if rotation == 0:
            assert pv.rect == VisualRect(0.0, 0.0, 400.0, 500.0)
            exp_x0, exp_y0, exp_x1, exp_y1 = 60.0, 340.0, 120.0, 400.0
        else:
            assert pv.rect == VisualRect(0.0, 0.0, 500.0, 400.0)
            exp_x0, exp_y0, exp_x1, exp_y1 = 100.0, 60.0, 160.0, 120.0

        drawings = pv.get_visual_drawings()
        assert len(drawings) == 1
        r = drawings[0]["rect"]
        assert r.x0 == pytest.approx(exp_x0, abs=1.0)
        assert r.y0 == pytest.approx(exp_y0, abs=1.0)
        assert r.x1 == pytest.approx(exp_x1, abs=1.0)
        assert r.y1 == pytest.approx(exp_y1, abs=1.0)

        rgb = pv.render_rgb(dpi=72)
        ys, xs = np.where(rgb.min(axis=2) < 128)
        assert len(xs) > 100
        assert float(xs.min()) == pytest.approx(exp_x0, abs=2.0)
        assert float(ys.min()) == pytest.approx(exp_y0, abs=2.0)
        assert float(xs.max()) == pytest.approx(exp_x1 - 1.0, abs=2.0)
        assert float(ys.max()) == pytest.approx(exp_y1 - 1.0, abs=2.0)


def test_visual_words_column_split_hyphen_preservation_and_tm_downscale() -> None:
    builder = PdfTestBuilder()
    page = builder.new_page(612.0, 792.0)
    page.insert_text((40.0, 80.0), "TT-10205A", fontsize=9.0, fontname="helv")
    page.insert_text((180.0, 80.0), "LAHH-80101A/B/C", fontsize=9.0, fontname="helv")
    page.insert_text((40.0, 120.0), "2 out of 3", fontsize=9.0, fontname="helv")
    page.insert_text((40.0, 160.0), "SCALED", fontsize=20.0, fontname="helv", scale_matrix=0.5)
    pdf_bytes = builder.to_bytes()

    with open_pdf(pdf_bytes) as doc:
        pv = doc[0]
        words = pv.get_visual_words()
        texts = [w[4] for w in words]
        assert "TT-10205A" in texts
        assert "LAHH-80101A/B/C" in texts
        assert ["2", "out", "of", "3"] == [t for t in texts if t in {"2", "out", "of", "3"}]

        # Check column separation > 10pt keeps TT-10205A and LAHH-80101A/B/C split
        tt = next(w for w in words if w[4] == "TT-10205A")
        lahh = next(w for w in words if w[4] == "LAHH-80101A/B/C")
        assert lahh[0] - tt[2] > 10.0

        # Verify Tf=20 * Tm(0.5) = 10.0pt (never clamped to >= 1.0)
        tdict = pv.get_visual_text_dict()
        scaled_spans = [
            s
            for blk in tdict["blocks"]
            for ln in blk["lines"]
            for s in ln["spans"]
            if "SCALED" in s["text"]
        ]
        assert len(scaled_spans) == 1
        assert scaled_spans[0]["size"] == pytest.approx(10.0, abs=0.15)


def test_empty_page_fast_exit() -> None:
    builder = PdfTestBuilder()
    builder.new_page(400.0, 300.0)
    pdf_bytes = builder.to_bytes()

    with open_pdf(pdf_bytes) as doc:
        pv = doc[0]
        assert pv.get_visual_words() == []
        assert pv.get_plain_text() == ""
        td = pv.get_visual_text_dict()
        assert td["width"] == pytest.approx(400.0)
        assert td["height"] == pytest.approx(300.0)
        assert td["blocks"] == []
        assert pv.get_visual_drawings() == []
        assert pv.count_images() == 0


def test_visual_text_dict_directions_discrete_spans_and_bold_flags() -> None:
    builder = PdfTestBuilder()
    page = builder.new_page(600.0, 400.0)
    page.insert_text((40.0, 60.0), "VOTING", fontsize=11.0, bold=True, fontname="helv")
    page.insert_text((130.0, 60.0), "NOTE 1", fontsize=11.0, bold=False, fontname="helv")
    page.insert_text((320.0, 260.0), "PID-0105", fontsize=9.0, rotate=90, fontname="helv")
    pdf_bytes = builder.to_bytes()

    with open_pdf(pdf_bytes) as doc:
        pv = doc[0]
        td = pv.get_visual_text_dict()
        all_lines = [ln for blk in td["blocks"] for ln in blk["lines"]]
        all_spans = [sp for ln in all_lines for sp in ln["spans"]]

        voting = next(sp for sp in all_spans if sp["text"] == "VOTING")
        note1 = next(sp for sp in all_spans if sp["text"] == "NOTE 1")
        pid = next(sp for sp in all_spans if sp["text"] == "PID-0105")

        assert voting["flags"] & 16  # bold bit
        assert "Bold" in voting["font"]
        assert (note1["flags"] & 16) == 0
        assert note1["bbox"][0] - voting["bbox"][2] > 15.0
        assert pid["size"] == pytest.approx(9.0, abs=0.2)

        horiz_line = next(ln for ln in all_lines if any(s["text"] == "VOTING" for s in ln["spans"]))
        vert_line = next(ln for ln in all_lines if any(s["text"] == "PID-0105" for s in ln["spans"]))
        assert horiz_line["dir"][0] == pytest.approx(1.0, abs=0.05)
        assert abs(horiz_line["dir"][1]) < 0.05
        assert abs(vert_line["dir"][0]) < 0.05
        assert vert_line["dir"][1] == pytest.approx(-1.0, abs=0.05)


def test_visual_text_dict_splits_large_tj_gap_within_same_text_object() -> None:
    # Single text object with TJ kerning gap (-2000 thousandths of em = 20pt at 10pt font)
    stream = b"BT /F1 10 Tf 40 340 Td [(2oo3) -2000 (NOTE)] TJ ET\n"
    pdf_bytes = _assemble_pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            (
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] "
                b"/Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> "
                b"/Contents 4 0 R >>"
            ),
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream",
        ]
    )
    with open_pdf(pdf_bytes) as doc:
        td = doc[0].get_visual_text_dict()
        spans = [sp["text"] for blk in td["blocks"] for ln in blk["lines"] for sp in ln["spans"]]
        assert "2oo3" in spans
        assert "NOTE" in spans


def test_nested_form_xobject_transforms_and_line_vs_rect_classification() -> None:
    # Page CTM (50, 60) -> Form1 (/Matrix [1 0 0 1 10 20], CTM (1, 2))
    # -> Form2 (/Matrix [2 0 0 2 5 7], CTM (10, 20)) -> Path rect (0, 0, 20, 15) + diagonal line
    # Total linear map: scale 2x, translate (50 + 10 + 1)*1? Check:
    # M_F1 = (1,0,0,1, 50, 60)
    # M_F2 = (1,0,0,1, 11, 22)
    # M_Path = (2,0,0,2, 2*10+5, 2*20+7) = (2,0,0,2, 25, 47)
    # M_eff = M_F1 * M_F2 * M_Path = (2,0,0,2, 50+11+25, 60+22+47) = (2,0,0,2, 86, 129)
    # Rect (0, 0, 20, 15) -> PDF (86, 129) to (126, 159) -> Visual (H=400): x=[86, 126], y=[241, 271]
    f2_stream = b"q 1 0 0 1 10 20 cm 0 0 20 15 re f Q\n"
    f1_stream = b"q 1 0 0 1 1 2 cm /F2 Do Q\n"
    page_stream = b"q 1 0 0 1 50 60 cm /F1 Do Q\n10 10 m 50 50 l S\n0 0 10 10 re n\n"

    pdf_bytes = _assemble_pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            (
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] "
                b"/Resources << /XObject << /F1 4 0 R >> >> /Contents 6 0 R >>"
            ),
            (
                f"<< /Type /XObject /Subtype /Form /BBox [-1000 -1000 1000 1000] "
                f"/Matrix [1 0 0 1 10 20] /Resources << /XObject << /F2 5 0 R >> >> "
                f"/Length {len(f1_stream)} >>\nstream\n".encode("ascii")
                + f1_stream
                + b"endstream"
            ),
            (
                f"<< /Type /XObject /Subtype /Form /BBox [-1000 -1000 1000 1000] "
                f"/Matrix [2 0 0 2 5 7] /Length {len(f2_stream)} >>\nstream\n".encode("ascii")
                + f2_stream
                + b"endstream"
            ),
            f"<< /Length {len(page_stream)} >>\nstream\n".encode("ascii") + page_stream + b"endstream",
        ]
    )

    with open_pdf(pdf_bytes) as doc:
        pv = doc[0]
        drawings = pv.get_visual_drawings()
        # Invisible '0 0 10 10 re n' must be skipped; only Form2 rect and page line remain
        assert len(drawings) == 2

        re_drw = next(d for d in drawings if d["items"][0][0] == "re")
        vr = re_drw["items"][0][1]
        assert vr.x0 == pytest.approx(86.0, abs=0.5)
        assert vr.y0 == pytest.approx(241.0, abs=0.5)
        assert vr.x1 == pytest.approx(126.0, abs=0.5)
        assert vr.y1 == pytest.approx(271.0, abs=0.5)

        line_drw = next(d for d in drawings if d["items"][0][0] == "l")
        _, p1, p2 = line_drw["items"][0]
        assert p1 == VisualPoint(10.0, 390.0)
        assert p2 == VisualPoint(50.0, 350.0)

        # Verify against rasterized pixels
        rgb = pv.render_rgb(dpi=72)
        sub = rgb[235:278, 80:132]
        ys, xs = np.where(sub.min(axis=2) < 128)
        assert len(xs) > 100
        assert float(xs.min()) + 80.0 == pytest.approx(86.0, abs=2.0)
        assert float(ys.min()) + 235.0 == pytest.approx(241.0, abs=2.0)


def test_form_xobject_dag_budget_and_depth_guard() -> None:
    # Build a 6-level binary Form XObject DAG (2^6 = 64 leaf paths) and verify budget caps cleanly
    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << /XObject << /F0 4 0 R >> >> /Contents 11 0 R >>",
    ]
    # Objects 4..9: F0..F5, each referencing next level twice
    for lvl in range(6):
        next_obj = 4 + lvl + 1
        if lvl < 5:
            s = f"/N{lvl} Do /N{lvl} Do\n".encode("ascii")
            body = (
                f"<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] "
                f"/Resources << /XObject << /N{lvl} {next_obj} 0 R >> >> /Length {len(s)} >>\nstream\n".encode("ascii")
                + s
                + b"endstream"
            )
        else:
            s = b"0 0 10 10 re f\n"
            body = (
                f"<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Length {len(s)} >>\nstream\n".encode("ascii")
                + s
                + b"endstream"
            )
        objs.append(body)
    # Object 10 placeholder (unused) to keep obj 11 page contents simple
    objs.append(b"<< >>")
    page_s = b"/F0 Do\n"
    objs.append(f"<< /Length {len(page_s)} >>\nstream\n".encode("ascii") + page_s + b"endstream")

    pdf_bytes = _assemble_pdf(objs)
    with open_pdf(pdf_bytes) as doc:
        pv = doc[0]
        full = pv.get_visual_drawings(max_depth=12, max_objects=50_000)
        assert len(full) == 32  # 2^5 leaf invocations

        capped_objs = pv.get_visual_drawings(max_depth=12, max_objects=15)
        assert len(capped_objs) < 32

        capped_depth = pv.get_visual_drawings(max_depth=3, max_objects=50_000)
        assert capped_depth == []


def test_count_images_render_clamping_and_unicode_rotated_roundtrip(tmp_path: Path) -> None:
    # 1. Image counting + Unicode + /Rotate 90 round-trip
    pdf_path = tmp_path / "unicode_rot90.pdf"
    builder = PdfTestBuilder()
    p1 = builder.new_page(800.0, 500.0, rotation=90)
    p1.insert_text((60.0, 90.0), "≥ 2 ▪ ◦ •", fontsize=12.0, fontname="helv")
    p1.insert_text((260.0, 220.0), "VERTICAL", fontsize=10.0, rotate=90, fontname="helv")
    p1.insert_solid_image((400.0, 100.0, 480.0, 160.0), width_px=16, height_px=16)
    p1.draw_circle((120.0, 240.0), 18.0, width=1.2)
    p2 = builder.new_page(400.0, 300.0)
    p2.insert_text((40.0, 50.0), "Page Two", fontsize=12.0, fontname="helv")
    builder.save(pdf_path)

    with open_pdf(pdf_path) as doc:
        assert len(doc) == 2
        pv = doc[0]
        assert pv.rect == VisualRect(0.0, 0.0, 800.0, 500.0)
        assert pv.count_images() == 1

        plain = pv.get_plain_text()
        assert "≥" in plain
        assert "2" in plain
        assert "VERTICAL" not in plain  # vertical span filtered on rotated horizontal reconstruction

        words = [w[4] for w in pv.get_visual_words()]
        assert "≥" in words and "2" in words

        drawings = pv.get_visual_drawings()
        assert any(any(item[0] == "c" for item in d["items"]) for d in drawings)

        rgb = pv.render_rgb(dpi=72)
        assert rgb.shape == (500, 800, 3)
        assert rgb.dtype == np.uint8
        assert tuple(rgb[0, 0]) == (255, 255, 255)

    # Windows file-handle unlink check: must delete cleanly with zero PermissionError
    sliced_path = slice_pdf_pages(pdf_path, tmp_path / "sliced_p2.pdf", [1])
    with open_pdf(sliced_path) as sdoc:
        assert len(sdoc) == 1
        assert "Page Two" in sdoc[0].get_plain_text()
    pdf_path.unlink()
    sliced_path.unlink()
    assert not pdf_path.exists()
    assert not sliced_path.exists()

    # 2. Oversized MediaBox OOM clamp
    huge_builder = PdfTestBuilder()
    huge_builder.new_page(20000.0, 15000.0)
    huge_bytes = huge_builder.to_bytes()
    with open_pdf(huge_bytes) as hdoc:
        clamped = hdoc[0].render_rgb(dpi=300, max_edge_px=512)
        assert max(clamped.shape[0], clamped.shape[1]) <= 512
        assert clamped.shape[2] == 3
        assert clamped.dtype == np.uint8


def test_corrupted_empty_and_helper_wrappers() -> None:
    with pytest.raises(ValueError):
        open_pdf(b"")
    with pytest.raises(ValueError):
        open_pdf(b"%PDF-1.4\ncorrupted-garbage-bytes")

    builder = PdfTestBuilder()
    builder.new_page(300.0, 200.0)
    pdf_bytes = builder.to_bytes()

    with open_pdf(pdf_bytes) as doc:
        pv = doc[0]
        assert ensure_page_view(pv) is pv
        views = list(iter_page_views(doc))
        assert views == [pv]
        views_from_seq = list(iter_page_views([pv]))
        assert views_from_seq == [pv]

    raw_doc = pdfium.PdfDocument(pdf_bytes)
    try:
        wrapped = ensure_page_view(raw_doc[0])
        assert isinstance(wrapped, PdfPageView)
        wrapped.close()
    finally:
        raw_doc.close()
