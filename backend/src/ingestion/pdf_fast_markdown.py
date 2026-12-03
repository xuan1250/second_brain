"""Pure-CPU PDF-to-Markdown converter backed by pypdfium2 and PdfPageView."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Sequence

from src.ingestion.constants import format_markdown_table
from src.ingestion.pdf_adapter import PdfPageView, _cluster_1d_indices, open_pdf

_BOLD_FLAG = 1 << 4
_LITERAL_HEADING_RE = re.compile(r"^#{1,6}\s+")
_LITERAL_PIPE_ROW_RE = re.compile(r"^\|.*\|$")
_BULLET_GLYPH_RE = re.compile(r"^[•▪◦●○■□]\s*(.+)$")
_DASH_BULLET_RE = re.compile(r"^[–—\-*+]\s+(.+)$")
_NUMBERED_LIST_RE = re.compile(r"^\d+[.)]\s+")
_DIGITS_RE = re.compile(r"\d+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def _normalize_running_line(text: str) -> str:
    """Normalize digits and whitespace so running headers/footers match across pages."""
    return _MULTI_SPACE_RE.sub(" ", _DIGITS_RE.sub("#", text.strip())).strip()


def _assemble_line_from_spans(line: dict[str, Any]) -> tuple[str, float, bool]:
    """Reconstruct ordered text, dominant font size, and bold flag from a text_dict line."""
    raw_spans = [
        sp for sp in line.get("spans", ()) if (sp.get("text") or "").strip()
    ]
    if not raw_spans:
        return "", 0.0, False

    raw_spans.sort(key=lambda sp: float(sp["bbox"][0]))

    parts: list[str] = []
    prev_x1: float | None = None
    prev_size = 10.5
    size_weights: dict[float, int] = {}
    total_chars = 0
    bold_chars = 0

    for sp in raw_spans:
        raw_txt = str(sp.get("text") or "")
        txt = raw_txt.strip()
        if not txt:
            continue

        x0 = float(sp["bbox"][0])
        x1 = float(sp["bbox"][2])
        sz = float(sp.get("size") or 0.0)
        flags = int(sp.get("flags") or 0)

        if parts and prev_x1 is not None:
            gap = x0 - prev_x1
            min_sz = min(prev_size, sz) if sz > 0 else prev_size
            if parts[-1].endswith(" ") or raw_txt.startswith(" "):
                parts.append(raw_txt.lstrip() if parts[-1].endswith(" ") else raw_txt)
            elif gap > max(1.0, min_sz * 0.15):
                parts.append(" " + txt)
            else:
                parts.append(txt)
        else:
            parts.append(txt)

        prev_x1 = x1
        if sz > 0:
            prev_size = sz
            rounded_sz = round(sz, 2)
            size_weights[rounded_sz] = size_weights.get(rounded_sz, 0) + len(txt)

        char_len = len(txt)
        total_chars += char_len
        if flags & _BOLD_FLAG:
            bold_chars += char_len

    assembled = _MULTI_SPACE_RE.sub(" ", "".join(parts)).strip()
    if not assembled:
        return "", 0.0, False

    dominant_size = (
        max(size_weights.items(), key=lambda item: (item[1], item[0]))[0]
        if size_weights
        else 10.5
    )
    is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.7
    return assembled, dominant_size, is_bold


def _detect_corpus_body_size(
    sample_dicts: Sequence[dict[str, Any]],
) -> float:
    """Compute length-weighted median font size across horizontal spans."""
    samples: list[tuple[float, int]] = []
    for td in sample_dicts:
        for block in td.get("blocks", ()):
            for line in block.get("lines", ()):
                direction = line.get("dir", (1.0, 0.0))
                if abs(float(direction[0])) < 0.85:
                    continue
                for span in line.get("spans", ()):
                    txt = (span.get("text") or "").strip()
                    sz = float(span.get("size") or 0.0)
                    if len(txt) >= 3 and sz > 0.0:
                        samples.append((round(sz, 2), len(txt)))

    if not samples:
        return 10.5

    samples.sort(key=lambda item: item[0])
    half_weight = sum(w for _, w in samples) / 2.0
    cumulative = 0.0
    for sz, weight in samples:
        cumulative += weight
        if cumulative >= half_weight:
            return sz
    return samples[-1][0]


def _collect_running_headers_footers(
    page_dicts: Sequence[tuple[dict[str, Any], float]],
    total_pages: int,
) -> set[str]:
    """Identify normalized top/bottom band lines repeating across >=60% of pages (min 3)."""
    if total_pages < 4:
        return set()

    band_counts: dict[str, int] = {}
    for td, page_h in page_dicts:
        if page_h <= 0.0:
            continue
        top_cutoff = page_h * 0.06
        bottom_cutoff = page_h * 0.94
        page_seen: set[str] = set()
        for block in td.get("blocks", ()):
            for line in block.get("lines", ()):
                bbox = line.get("bbox")
                if not bbox:
                    continue
                y0 = float(bbox[1])
                if y0 < top_cutoff or y0 > bottom_cutoff:
                    line_txt, _, _ = _assemble_line_from_spans(line)
                    if not line_txt:
                        continue
                    norm = _normalize_running_line(line_txt)
                    if norm:
                        page_seen.add(norm)
        for norm in page_seen:
            band_counts[norm] = band_counts.get(norm, 0) + 1

    min_pages = max(3, math.ceil(total_pages * 0.6))
    return {norm for norm, count in band_counts.items() if count >= min_pages}


def _extract_grid_primitives(
    drawings: Sequence[dict[str, Any]],
    page_w: float,
    page_h: float,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[float, float, float]],
    list[tuple[float, float]],
]:
    """Extract vertical segments, horizontal segments, and vertical row-bands from drawings."""
    v_segs: list[tuple[float, float, float]] = []
    h_segs: list[tuple[float, float, float]] = []
    row_bands: list[tuple[float, float]] = []

    def _add_rect(r: Any) -> None:
        rx0, ry0, rx1, ry1 = float(r[0]), float(r[1]), float(r[2]), float(r[3])
        x0, x1 = min(rx0, rx1), max(rx0, rx1)
        y0, y1 = min(ry0, ry1), max(ry0, ry1)
        rw, rh = x1 - x0, y1 - y0
        if page_w > 0 and page_h > 0 and rw > page_w * 0.92 and rh > page_h * 0.85:
            return
        if rw <= 2.5 and rh >= 12.0:
            v_segs.append(((x0 + x1) * 0.5, y0, y1))
        elif rh <= 2.5 and rw >= 40.0:
            ym = (y0 + y1) * 0.5
            h_segs.append((ym, x0, x1))
            row_bands.append((y0, y1))
        elif rw >= 12.0 and rh >= 8.0:
            v_segs.append((x0, y0, y1))
            v_segs.append((x1, y0, y1))
            h_segs.append((y0, x0, x1))
            h_segs.append((y1, x0, x1))
            if rh <= 120.0:
                row_bands.append((y0, y1))

    for drw in drawings:
        items = drw.get("items") or ()
        if not items and drw.get("rect") is not None:
            _add_rect(drw["rect"])
            continue
        for item in items:
            if not item:
                continue
            op = item[0]
            if op == "re" and len(item) >= 2:
                _add_rect(item[1])
            elif op == "l" and len(item) >= 3:
                p1, p2 = item[1], item[2]
                x1, y1 = float(p1[0]), float(p1[1])
                x2, y2 = float(p2[0]), float(p2[1])
                if abs(x1 - x2) <= 2.0 and abs(y1 - y2) >= 12.0:
                    v_segs.append(((x1 + x2) * 0.5, min(y1, y2), max(y1, y2)))
                elif abs(y1 - y2) <= 2.0 and abs(x1 - x2) >= 40.0:
                    ym = (y1 + y2) * 0.5
                    h_segs.append((ym, min(x1, x2), max(x1, x2)))
                    row_bands.append((ym, ym))

    return v_segs, h_segs, row_bands


def _cluster_table_intervals(
    row_bands: Sequence[tuple[float, float]],
    *,
    max_gap: float = 45.0,
) -> list[tuple[float, float]]:
    """Cluster grid row-bands vertically into independent contiguous intervals."""
    if not row_bands:
        return []
    ordered = sorted(row_bands, key=lambda b: (b[0], b[1]))
    intervals: list[tuple[float, float]] = [ordered[0]]
    for y0, y1 in ordered[1:]:
        cur_y0, cur_y1 = intervals[-1]
        if y0 <= cur_y1 + max_gap:
            intervals[-1] = (cur_y0, max(cur_y1, y1))
        else:
            intervals.append((y0, y1))
    return intervals


def _assign_col_index(wx: float, t_vx: Sequence[float]) -> int:
    """Map a horizontal midpoint to a table column index in ``0 .. len(t_vx) - 2``."""
    num_cols = len(t_vx) - 1
    for c in range(num_cols):
        if t_vx[c] <= wx <= t_vx[c + 1]:
            return c
    if wx < t_vx[0]:
        return 0
    if wx > t_vx[-1]:
        return num_cols - 1
    best_c = 0
    best_dist = float("inf")
    for c in range(num_cols):
        mid = (t_vx[c] + t_vx[c + 1]) * 0.5
        dist = abs(wx - mid)
        if dist < best_dist:
            best_dist = dist
            best_c = c
    return best_c


def _reconstruct_table_blocks(
    drawings: Sequence[dict[str, Any]],
    words: Sequence[tuple[float, float, float, float, str, int, int, int]],
    page_w: float,
    page_h: float,
    body_size: float,
) -> list[tuple[float, float, list[float], str]]:
    """Detect independent vector-grid table intervals and convert each to Markdown."""
    if not drawings or not words:
        return []

    v_segs, h_segs, row_bands = _extract_grid_primitives(drawings, page_w, page_h)
    if not row_bands or len(v_segs) < 3:
        return []

    raw_intervals = _cluster_table_intervals(row_bands, max_gap=45.0)
    tables: list[tuple[float, float, list[float], str]] = []

    for t_y0, t_y1 in raw_intervals:
        if (t_y1 - t_y0) < 12.0:
            continue

        interval_vx = [
            vx
            for vx, vy0, vy1 in v_segs
            if vy1 >= t_y0 - 2.0
            and vy0 <= t_y1 + 2.0
            and (min(vy1, t_y1 + 2.0) - max(vy0, t_y0 - 2.0)) >= 8.0
        ]
        if len(interval_vx) < 3:
            continue

        vx_clusters = _cluster_1d_indices(interval_vx, tol=3.5)
        t_vx = sorted(
            sum(interval_vx[i] for i in grp) / len(grp) for grp in vx_clusters
        )
        if len(t_vx) < 3:
            continue

        x_min, x_max = t_vx[0], t_vx[-1]
        interval_hy = [
            hy
            for hy, hx0, hx1 in h_segs
            if (t_y0 - 2.0) <= hy <= (t_y1 + 2.0)
            and (min(hx1, x_max + 4.0) - max(hx0, x_min - 4.0)) >= 12.0
        ]
        hy_clusters = _cluster_1d_indices(interval_hy, tol=3.5) if interval_hy else []
        rep_hy = sorted(
            sum(interval_hy[i] for i in grp) / len(grp) for grp in hy_clusters
        )

        table_words = [
            w
            for w in words
            if (t_y0 - 2.0) <= ((w[1] + w[3]) * 0.5) <= (t_y1 + 2.0)
            and (x_min - 4.0) <= ((w[0] + w[2]) * 0.5) <= (x_max + 4.0)
        ]
        if not table_words:
            continue

        num_cols = len(t_vx) - 1
        cell_buckets: list[list[list[tuple[float, float, str]]]] = []

        if len(rep_hy) >= 3:
            row_edges = [
                (rep_hy[r], rep_hy[r + 1])
                for r in range(len(rep_hy) - 1)
                if (rep_hy[r + 1] - rep_hy[r]) >= 4.0
            ]
            if len(row_edges) < 2:
                continue
            cell_buckets = [[[] for _ in range(num_cols)] for _ in row_edges]
            for w in table_words:
                wx = (w[0] + w[2]) * 0.5
                wy = (w[1] + w[3]) * 0.5
                row_idx: int | None = None
                for r, (ry0, ry1) in enumerate(row_edges):
                    if ry0 <= wy <= ry1:
                        row_idx = r
                        break
                if row_idx is None:
                    row_idx = min(
                        range(len(row_edges)),
                        key=lambda r: abs(wy - (row_edges[r][0] + row_edges[r][1]) * 0.5),
                    )
                col_idx = _assign_col_index(wx, t_vx)
                cell_buckets[row_idx][col_idx].append((w[0], w[1], w[4]))
        else:
            wy_vals = [(w[1] + w[3]) * 0.5 for w in table_words]
            y_clusters = _cluster_1d_indices(wy_vals, tol=max(3.0, body_size * 0.45))
            if len(y_clusters) < 2:
                continue
            y_clusters.sort(
                key=lambda grp: sum(wy_vals[i] for i in grp) / len(grp)
            )
            cell_buckets = [[[] for _ in range(num_cols)] for _ in y_clusters]
            for row_idx, grp in enumerate(y_clusters):
                for idx in grp:
                    w = table_words[idx]
                    wx = (w[0] + w[2]) * 0.5
                    col_idx = _assign_col_index(wx, t_vx)
                    cell_buckets[row_idx][col_idx].append((w[0], w[1], w[4]))

        rows_text: list[list[str]] = []
        for row_cells in cell_buckets:
            rendered_row: list[str] = []
            for cell_words in row_cells:
                cell_words.sort(key=lambda item: (round(item[1] / 2.0), item[0]))
                rendered_row.append(" ".join(item[2] for item in cell_words).strip())
            if any(rendered_row):
                rows_text.append(rendered_row)

        if len(rows_text) < 2:
            continue

        table_md = format_markdown_table(rows_text[0], rows_text[1:], escape_pipes=True)
        tables.append((t_y0, t_y1, t_vx, table_md))

    return tables


def _classify_prose_line(
    raw_text: str,
    font_size: float,
    is_bold: bool,
    body_size: float,
) -> tuple[str, str]:
    """Classify a single line into heading, literal_heading, pipe_table, list_item, or prose."""
    if _LITERAL_HEADING_RE.match(raw_text):
        return "literal_heading", raw_text
    if _LITERAL_PIPE_ROW_RE.match(raw_text):
        return "pipe_table", raw_text

    bullet_match = _BULLET_GLYPH_RE.match(raw_text)
    if bullet_match:
        return "list_item", f"- {bullet_match.group(1).strip()}"

    dash_match = _DASH_BULLET_RE.match(raw_text)
    if dash_match:
        return "list_item", f"- {dash_match.group(1).strip()}"

    if _NUMBERED_LIST_RE.match(raw_text):
        return "list_item", raw_text

    word_count = len(raw_text.split())
    if font_size >= body_size * 1.42 and word_count <= 18:
        return "heading", f"# {raw_text}"
    if font_size >= body_size * 1.20 and word_count <= 18:
        return "heading", f"## {raw_text}"
    if is_bold and font_size >= body_size * 1.08 and word_count <= 14:
        return "heading", f"### {raw_text}"

    return "prose", raw_text


def _join_prose_line(current_text: str, next_text: str) -> str:
    """Join a soft-wrapped prose continuation line, unwrapping end-of-line hyphenation."""
    if (
        len(current_text) >= 2
        and current_text.endswith("-")
        and current_text[-2].isalnum()
        and next_text
        and next_text[0].isalnum()
    ):
        return f"{current_text[:-1]}{next_text}"
    return f"{current_text} {next_text}"


def _page_to_markdown(
    page_view: PdfPageView,
    body_size: float,
    suppressed_band_lines: set[str],
    *,
    text_dict: dict[str, Any] | None = None,
    max_objects_per_page: int = 50_000,
) -> str:
    """Convert a single PdfPageView into clean Markdown with tables, headings, and lists."""
    page_w = float(page_view.rect.width)
    page_h = float(page_view.rect.height)
    td = text_dict if text_dict is not None else page_view.get_visual_text_dict()
    words = page_view.get_visual_words()
    drawings = page_view.get_visual_drawings(max_objects=max_objects_per_page)

    tables = _reconstruct_table_blocks(drawings, words, page_w, page_h, body_size)

    raw_lines: list[dict[str, Any]] = []
    horiz_lines: list[dict[str, Any]] = []
    for block in td.get("blocks", ()):
        for line in block.get("lines", ()):
            bbox = line.get("bbox")
            if not bbox:
                continue
            text, font_size, is_bold = _assemble_line_from_spans(line)
            if not text:
                continue
            direction = line.get("dir", (1.0, 0.0))
            entry = {
                "bbox": bbox,
                "dir": direction,
                "text": text,
                "font_size": font_size if font_size > 0 else body_size,
                "is_bold": is_bold,
            }
            raw_lines.append(entry)
            if abs(float(direction[0])) >= 0.85:
                horiz_lines.append(entry)

    active_lines = horiz_lines if horiz_lines else raw_lines
    top_cutoff = page_h * 0.06
    bottom_cutoff = page_h * 0.94

    flow_items: list[dict[str, Any]] = []
    for t_y0, t_y1, _, table_md in tables:
        flow_items.append(
            {
                "kind": "table",
                "x0": 0.0,
                "y0": t_y0,
                "y1": t_y1,
                "font_size": body_size,
                "text": table_md,
            }
        )

    for ln in active_lines:
        x0, y0, _, y1 = (
            float(ln["bbox"][0]),
            float(ln["bbox"][1]),
            float(ln["bbox"][2]),
            float(ln["bbox"][3]),
        )
        mid_y = (y0 + y1) * 0.5
        if any((t_y0 - 2.0) <= mid_y <= (t_y1 + 2.0) for t_y0, t_y1, _, _ in tables):
            continue

        if suppressed_band_lines and (y0 < top_cutoff or y0 > bottom_cutoff):
            if _normalize_running_line(ln["text"]) in suppressed_band_lines:
                continue

        kind, formatted_text = _classify_prose_line(
            ln["text"],
            ln["font_size"],
            ln["is_bold"],
            body_size,
        )
        flow_items.append(
            {
                "kind": kind,
                "x0": x0,
                "y0": y0,
                "y1": y1,
                "font_size": ln["font_size"],
                "text": formatted_text,
            }
        )

    if not flow_items:
        return ""

    flow_items.sort(key=lambda item: (round(item["y0"] / 2.0), item["x0"]))

    blocks_out: list[str] = []
    cur_kind: str | None = None
    cur_text: str = ""
    cur_start_x0: float = 0.0
    cur_prev_y0: float = 0.0
    cur_font_size: float = body_size

    def _flush_block() -> None:
        nonlocal cur_kind, cur_text
        if cur_text:
            blocks_out.append(cur_text)
        cur_kind = None
        cur_text = ""

    for item in flow_items:
        kind = item["kind"]
        text = item["text"]
        x0 = float(item["x0"])
        y0 = float(item["y0"])
        font_size = float(item["font_size"])

        if kind in ("table", "heading", "literal_heading"):
            _flush_block()
            blocks_out.append(text)
            continue

        if kind == "pipe_table":
            if cur_kind == "pipe_table" and (y0 - cur_prev_y0) <= max(24.0, cur_font_size * 2.5):
                cur_text = f"{cur_text}\n{text}"
                cur_prev_y0 = y0
            else:
                _flush_block()
                cur_kind = "pipe_table"
                cur_text = text
                cur_start_x0 = x0
                cur_prev_y0 = y0
                cur_font_size = font_size
            continue

        if kind == "list_item":
            if cur_kind == "list_item":
                cur_text = f"{cur_text}\n{text}"
                cur_prev_y0 = y0
                cur_font_size = font_size
            else:
                _flush_block()
                cur_kind = "list_item"
                cur_text = text
                cur_start_x0 = x0
                cur_prev_y0 = y0
                cur_font_size = font_size
            continue

        # Prose line
        if (
            cur_kind == "prose"
            and abs(x0 - cur_start_x0) <= 14.0
            and -2.0 <= (y0 - cur_prev_y0) <= (1.65 * cur_font_size)
        ):
            cur_text = _join_prose_line(cur_text, text)
            cur_prev_y0 = y0
        else:
            _flush_block()
            cur_kind = "prose"
            cur_text = text
            cur_start_x0 = x0
            cur_prev_y0 = y0
            cur_font_size = font_size

    _flush_block()
    return "\n\n".join(blocks_out).strip()


def convert_pdf_to_markdown(
    file_path: Path | str,
    *,
    max_objects_per_page: int = 50_000,
) -> tuple[str, int, list[dict[str, Any]]]:
    """Convert a digital PDF into page-anchored Markdown using pypdfium2."""
    with open_pdf(file_path) as doc:
        total_pages = len(doc)
        if total_pages == 0:
            return "", 0, []

        sample_count = min(20, total_pages)
        scan_limit = total_pages if total_pages >= 4 else sample_count

        cached_dicts: list[tuple[dict[str, Any], float]] = []
        for idx in range(scan_limit):
            pv = doc[idx]
            td = pv.get_visual_text_dict()
            cached_dicts.append((td, float(pv.rect.height)))

        body_size = _detect_corpus_body_size(
            [td for td, _ in cached_dicts[:sample_count]]
        )
        suppressed_band_lines = _collect_running_headers_footers(
            cached_dicts, total_pages
        )

        md_parts: list[str] = []
        pages_meta: list[dict[str, Any]] = []
        for idx in range(total_pages):
            page_no = idx + 1
            pv = doc[idx]
            td = cached_dicts[idx][0] if idx < len(cached_dicts) else None
            page_md = _page_to_markdown(
                pv,
                body_size,
                suppressed_band_lines,
                text_dict=td,
                max_objects_per_page=max_objects_per_page,
            ).strip()
            if page_md:
                md_parts.append(f"<!-- page: {page_no} -->\n{page_md}")
                pages_meta.append({"page_number": page_no, "text": page_md})

        return "\n\n".join(md_parts), total_pages, pages_meta
