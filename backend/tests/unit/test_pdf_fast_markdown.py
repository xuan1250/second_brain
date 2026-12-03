"""Unit tests for pure-CPU PDF-to-Markdown conversion, engine constants, and preflight routing."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.pdf_test_utils import PdfTestBuilder
from src.ingestion.constants import (
    FAST_CPU_ENGINE,
    FAST_CPU_ENGINES,
    is_cache_engine_mismatch,
    resolve_prefer_fast_path,
    resolve_prefer_pymupdf4llm,
)
from src.ingestion.pdf_fast_markdown import convert_pdf_to_markdown


def _draw_table(
    page: object,
    x0: float,
    y0: float,
    col_widths: list[float],
    row_height: float,
    rows: list[list[str]],
) -> None:
    for r_idx, row in enumerate(rows):
        ry0 = y0 + r_idx * row_height
        ry1 = ry0 + row_height
        cx = x0
        for c_idx, cell in enumerate(row):
            w = col_widths[c_idx]
            page.draw_rect((cx, ry0, cx + w, ry1), color=(0, 0, 0), width=0.8)  # type: ignore[attr-defined]
            page.insert_text((cx + 6, ry0 + 16), cell, fontsize=10.0)  # type: ignore[attr-defined]
            cx += w


def test_convert_pdf_to_markdown_headings_lists_and_page_markers(tmp_path: Path) -> None:
    pdf_path = tmp_path / "structured.pdf"
    with PdfTestBuilder() as builder:
        p1 = builder.new_page(width=612, height=792)
        p1.insert_text((54, 70), "Annual Engineering Report", fontsize=17.0, bold=True)
        p1.insert_text((54, 102), "Executive Summary", fontsize=13.5, bold=True)
        p1.insert_text((54, 128), "Key Metrics", fontsize=11.8, bold=True)
        p1.insert_text(
            (54, 152),
            "This opening sentence wraps cleanly across",
            fontsize=10.0,
        )
        p1.insert_text(
            (54, 164),
            "two consecutive lines in the same para-",
            fontsize=10.0,
        )
        p1.insert_text(
            (54, 176),
            "graph without breaking words.",
            fontsize=10.0,
        )
        p1.insert_text((64, 210), "• First bullet item", fontsize=10.0)
        p1.insert_text((64, 226), "▪ Second bullet item", fontsize=10.0)
        p1.insert_text((64, 242), "1. Numbered step one", fontsize=10.0)

        p2 = builder.new_page(width=612, height=792)
        p2.insert_text((54, 70), "# Literal Markdown Heading", fontsize=10.0)
        p2.insert_text((54, 96), "Body detail on second page continues here.", fontsize=10.0)
        p2.insert_text((54, 130), "| Col A | Col B |", fontsize=9.5)
        p2.insert_text((54, 142), "| --- | --- |", fontsize=9.5)
        p2.insert_text((54, 154), "| Val 1 | Val 2 |", fontsize=9.5)
        builder.save(pdf_path)

    md_text, total_pages, pages_meta = convert_pdf_to_markdown(pdf_path)

    assert total_pages == 2
    assert len(pages_meta) == 2
    assert pages_meta[0]["page_number"] == 1
    assert pages_meta[1]["page_number"] == 2

    assert "<!-- page: 1 -->" in md_text
    assert "<!-- page: 2 -->" in md_text
    assert "# Annual Engineering Report" in md_text
    assert "## Executive Summary" in md_text
    assert "### Key Metrics" in md_text
    assert "This opening sentence wraps cleanly across two consecutive lines in the same paragraph without breaking words." in md_text
    assert "- First bullet item" in md_text
    assert "- Second bullet item" in md_text
    assert "1. Numbered step one" in md_text

    assert "# Literal Markdown Heading" in md_text
    assert "# # Literal Markdown Heading" not in md_text
    assert "| Col A | Col B |\n| --- | --- |\n| Val 1 | Val 2 |" in md_text


def test_convert_pdf_to_markdown_stacked_tables_preserve_intervening_prose(tmp_path: Path) -> None:
    pdf_path = tmp_path / "stacked_tables.pdf"
    with PdfTestBuilder() as builder:
        p1 = builder.new_page(width=612, height=792)
        p1.insert_text((54, 65), "Introduction before first table.", fontsize=10.5)

        _draw_table(
            p1,
            x0=54,
            y0=90,
            col_widths=[160, 120],
            row_height=24,
            rows=[
                ["Metric", "Q1"],
                ["Revenue", "$10M"],
                ["Margin", "22%"],
            ],
        )

        # Prose paragraph placed between two stacked tables (gap > 45pt from both)
        p1.insert_text(
            (54, 240),
            "Important narrative paragraph between table one and table two.",
            fontsize=10.5,
        )

        _draw_table(
            p1,
            x0=54,
            y0=300,
            col_widths=[140, 110, 110],
            row_height=24,
            rows=[
                ["Region", "Headcount", "Growth"],
                ["APAC", "45", "+12%"],
                ["EMEA", "38", "+9%"],
            ],
        )

        p1.insert_text((54, 410), "Closing remarks after second table.", fontsize=10.5)
        builder.save(pdf_path)

    md_text, total_pages, _ = convert_pdf_to_markdown(pdf_path)
    assert total_pages == 1

    assert "| Metric | Q1 |\n| --- | --- |\n| Revenue | $10M |\n| Margin | 22% |" in md_text
    assert "| Region | Headcount | Growth |\n| --- | --- | --- |\n| APAC | 45 | +12% |\n| EMEA | 38 | +9% |" in md_text
    assert "Important narrative paragraph between table one and table two." in md_text

    # No duplicate flat cell text leaked outside the pipe tables
    assert "Revenue $10M" not in md_text
    assert "APAC 45 +12%" not in md_text

    # Ordering check: Intro -> Table 1 -> Intervening prose -> Table 2 -> Closing
    idx_intro = md_text.index("Introduction before first table.")
    idx_t1 = md_text.index("| Metric | Q1 |")
    idx_mid = md_text.index("Important narrative paragraph between table one and table two.")
    idx_t2 = md_text.index("| Region | Headcount | Growth |")
    idx_end = md_text.index("Closing remarks after second table.")
    assert idx_intro < idx_t1 < idx_mid < idx_t2 < idx_end


def test_convert_pdf_to_markdown_strips_running_header_footer(tmp_path: Path) -> None:
    pdf_path = tmp_path / "running_hf.pdf"
    with PdfTestBuilder() as builder:
        for page_no in range(1, 5):
            page = builder.new_page(width=612, height=792)
            page.insert_text((54, 24), "ACME CONFIDENTIAL HEADER", fontsize=8.5)
            page.insert_text((54, 120), f"Unique body content on page {page_no}.", fontsize=10.5)
            page.insert_text((54, 770), f"Page {page_no} of 4", fontsize=8.5)
        builder.save(pdf_path)

    md_text, total_pages, _ = convert_pdf_to_markdown(pdf_path)
    assert total_pages == 4
    assert "ACME CONFIDENTIAL HEADER" not in md_text
    assert "Page 1 of 4" not in md_text
    assert "Page 4 of 4" not in md_text
    for page_no in range(1, 5):
        assert f"Unique body content on page {page_no}." in md_text


def test_resolve_prefer_fast_path_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PREFER_FAST_PDF", raising=False)
    monkeypatch.delenv("PREFER_PYMUPDF4LLM", raising=False)
    assert resolve_prefer_fast_path() is None
    assert resolve_prefer_pymupdf4llm() is None

    monkeypatch.setenv("PREFER_PYMUPDF4LLM", "true")
    assert resolve_prefer_fast_path() is True

    monkeypatch.setenv("PREFER_FAST_PDF", "false")
    assert resolve_prefer_fast_path() is False
    assert resolve_prefer_pymupdf4llm() is False

    # Explicit argument wins over both env vars
    assert resolve_prefer_fast_path(True) is True
    assert resolve_prefer_fast_path(False) is False


def test_is_cache_engine_mismatch_compatibility() -> None:
    assert FAST_CPU_ENGINE == "pdfium_fast"
    assert FAST_CPU_ENGINES == frozenset({"pdfium_fast", "pymupdf4llm"})

    # Fast mode accepts both new pdfium_fast and legacy pymupdf4llm checkpoints
    assert is_cache_engine_mismatch("pdfium_fast", True) is False
    assert is_cache_engine_mismatch("pymupdf4llm", True) is False
    assert is_cache_engine_mismatch("docling", True) is True
    assert is_cache_engine_mismatch(None, True) is True

    # GPU mode accepts high-fidelity engines and mismatches both fast-CPU engines
    assert is_cache_engine_mismatch("docling", False) is False
    assert is_cache_engine_mismatch("engineering_cad", False) is False
    assert is_cache_engine_mismatch("pdfium_fast", False) is True
    assert is_cache_engine_mismatch("pymupdf4llm", False) is True

    # Auto mode never flags a cached engine mismatch
    assert is_cache_engine_mismatch("pdfium_fast", None) is False
    assert is_cache_engine_mismatch("pymupdf4llm", None) is False
    assert is_cache_engine_mismatch("docling", None) is False


def test_inspect_pdf_fast_path_digital_vs_image_and_cad(tmp_path: Path) -> None:
    from src.ingestion.parser import inspect_pdf_fast_path

    digital_pdf = tmp_path / "digital.pdf"
    with PdfTestBuilder() as builder:
        p = builder.new_page(width=612, height=792)
        p.insert_textbox(
            (54, 60, 540, 600),
            "This is a clean digital PDF document containing substantial prose content "
            "with detailed engineering explanations and clear typography across multiple sentences. "
            "It has zero embedded raster scans and no dense CAD vector drawings.",
            fontsize=11.0,
        )
        builder.save(digital_pdf)

    is_fast, reason = inspect_pdf_fast_path(digital_pdf)
    assert is_fast is True, f"Expected fast path for digital PDF, got: {reason}"
    assert "digital_text" in reason

    image_heavy_pdf = tmp_path / "scanned.pdf"
    with PdfTestBuilder() as builder:
        p = builder.new_page(width=612, height=792)
        p.insert_solid_image((50, 50, 550, 700))
        builder.save(image_heavy_pdf)

    is_fast_img, reason_img = inspect_pdf_fast_path(image_heavy_pdf)
    assert is_fast_img is False
    assert "scanned_or_heavy_layout" in reason_img
