"""Visual top-left PDF adapter backed by pypdfium2 and PDFium raw C bindings."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as raw

_BOLD_FONT_TOKENS = ("bold", "black", "heavy", "demibold", "semibold", "extrabold")
_ITALIC_FONT_TOKENS = ("italic", "oblique", "slant")
_PDF_FLAG_SERIF = 1 << 1
_PDF_FLAG_ITALIC = 1 << 6
_PDF_FLAG_FORCE_BOLD = 1 << 18
_PYMUPDF_FLAG_ITALIC = 1 << 1
_PYMUPDF_FLAG_SERIF = 1 << 2
_PYMUPDF_FLAG_MONO = 1 << 3
_PYMUPDF_FLAG_BOLD = 1 << 4
_PDF_FLAG_FIXED_PITCH = 1 << 0


@dataclass(frozen=True, slots=True)
class VisualPoint:
    """2D point in visual top-left PDF page coordinates (points)."""

    x: float
    y: float

    def __iter__(self) -> Iterator[float]:
        yield self.x
        yield self.y

    def __getitem__(self, idx: int | slice) -> Any:
        return (self.x, self.y)[idx]

    def __len__(self) -> int:
        return 2


@dataclass(frozen=True, slots=True)
class VisualRect:
    """Axis-aligned rectangle in visual top-left PDF page coordinates (points)."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, float(self.x1) - float(self.x0))

    @property
    def height(self) -> float:
        return max(0.0, float(self.y1) - float(self.y0))

    def round(self, ndigits: int = 2) -> VisualRect:
        """Return a copy rounded to ``ndigits`` decimal places."""
        return VisualRect(
            round(float(self.x0), ndigits),
            round(float(self.y0), ndigits),
            round(float(self.x1), ndigits),
            round(float(self.y1), ndigits),
        )

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (float(self.x0), float(self.y0), float(self.x1), float(self.y1))

    def __iter__(self) -> Iterator[float]:
        yield self.x0
        yield self.y0
        yield self.x1
        yield self.y1

    def __getitem__(self, idx: int | slice) -> Any:
        return (self.x0, self.y0, self.x1, self.y1)[idx]

    def __len__(self) -> int:
        return 4


@dataclass(frozen=True, slots=True)
class _CharInfo:
    ch: str
    bbox: tuple[float, float, float, float]
    direction: tuple[float, float]
    size: float
    font: str
    flags: int
    text_obj_ptr: int | None
    is_generated: bool


def _normalize_rotation(rot: Any) -> int:
    deg = int(rot) % 360
    if deg in (0, 90, 180, 270):
        return deg
    return (round(deg / 90.0) * 90) % 360


def _read_page_box(page: pdfium.PdfPage) -> tuple[float, float, float, float]:
    """Read CropBox with fallback to MediaBox when invalid or degenerate."""
    for getter in (page.get_cropbox, page.get_mediabox):
        try:
            box = getter()
        except Exception:
            continue
        if box is not None and len(box) == 4:
            bx0, by0, bx1, by1 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            if (bx1 - bx0) > 0.0 and (by1 - by0) > 0.0:
                return (bx0, by0, bx1, by1)
    return (0.0, 0.0, 612.0, 792.0)


def _pdf_point_to_visual(
    x: float,
    y: float,
    bx0: float,
    by0: float,
    u_w: float,
    u_h: float,
    rot: int,
) -> tuple[float, float]:
    """Transform an unrotated PDF user-space point into visual top-left coordinates."""
    ux = float(x) - bx0
    uy = float(y) - by0
    if rot == 0:
        return (ux, u_h - uy)
    if rot == 90:
        return (uy, ux)
    if rot == 180:
        return (u_w - ux, uy)
    return (u_h - uy, u_w - ux)


def _pdf_dir_to_visual(dx: float, dy: float, rot: int) -> tuple[float, float]:
    """Transform a PDF baseline vector into a unit visual direction vector."""
    norm = math.hypot(dx, dy)
    if norm <= 1e-6:
        ux, uy = 1.0, 0.0
    else:
        ux, uy = dx / norm, dy / norm
    if rot == 0:
        vx, vy = ux, -uy
    elif rot == 90:
        vx, vy = uy, ux
    elif rot == 180:
        vx, vy = -ux, uy
    else:
        vx, vy = -uy, -ux
    vnorm = math.hypot(vx, vy)
    if vnorm <= 1e-6:
        return (1.0, 0.0)
    return (vx / vnorm, vy / vnorm)


def _pdf_rect_to_visual(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    bx0: float,
    by0: float,
    u_w: float,
    u_h: float,
    rot: int,
) -> tuple[float, float, float, float]:
    """Transform all 4 PDF rectangle corners into an enclosing visual bbox."""
    c0 = _pdf_point_to_visual(x0, y0, bx0, by0, u_w, u_h, rot)
    c1 = _pdf_point_to_visual(x1, y1, bx0, by0, u_w, u_h, rot)
    c2 = _pdf_point_to_visual(x0, y1, bx0, by0, u_w, u_h, rot)
    c3 = _pdf_point_to_visual(x1, y0, bx0, by0, u_w, u_h, rot)
    xs = (c0[0], c1[0], c2[0], c3[0])
    ys = (c0[1], c1[1], c2[1], c3[1])
    return (min(xs), min(ys), max(xs), max(ys))


def _mul_matrix(
    m1: tuple[float, float, float, float, float, float],
    m2: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    """Multiply two PDF 2D affine matrices ``(a, b, c, d, e, f)`` for column vectors."""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _apply_matrix(
    mat: tuple[float, float, float, float, float, float],
    x: float,
    y: float,
) -> tuple[float, float]:
    a, b, c, d, e, f = mat
    return (a * x + c * y + e, b * x + d * y + f)


def _read_obj_matrix(obj: Any) -> tuple[float, float, float, float, float, float]:
    fm = raw.FS_MATRIX()
    if raw.FPDFPageObj_GetMatrix(obj, ctypes.byref(fm)):
        return (float(fm.a), float(fm.b), float(fm.c), float(fm.d), float(fm.e), float(fm.f))
    return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _normalize_font_flags(font_name: str, raw_flags: int) -> int:
    lower = font_name.lower()
    is_bold = bool(raw_flags & _PDF_FLAG_FORCE_BOLD) or any(tok in lower for tok in _BOLD_FONT_TOKENS)
    is_italic = bool(raw_flags & _PDF_FLAG_ITALIC) or any(tok in lower for tok in _ITALIC_FONT_TOKENS)
    is_serif = bool(raw_flags & _PDF_FLAG_SERIF)
    is_mono = bool(raw_flags & _PDF_FLAG_FIXED_PITCH) or "courier" in lower or "mono" in lower
    return (
        (_PYMUPDF_FLAG_ITALIC if is_italic else 0)
        | (_PYMUPDF_FLAG_SERIF if is_serif else 0)
        | (_PYMUPDF_FLAG_MONO if is_mono else 0)
        | (_PYMUPDF_FLAG_BOLD if is_bold else 0)
    )


def _bbox_union_tuples(bboxes: Sequence[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    return (
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    )


def _proj_span(
    bbox: tuple[float, float, float, float],
    direction: tuple[float, float],
) -> tuple[float, float, float]:
    """Return ``(start_along_d, end_along_d, center_perp)`` for a visual bbox."""
    dx, dy = direction
    cx = (bbox[0] + bbox[2]) * 0.5
    cy = (bbox[1] + bbox[3]) * 0.5
    hx = (bbox[2] - bbox[0]) * 0.5
    hy = (bbox[3] - bbox[1]) * 0.5
    center_d = cx * dx + cy * dy
    half_d = abs(dx) * hx + abs(dy) * hy
    center_n = cx * (-dy) + cy * dx
    return (center_d - half_d, center_d + half_d, center_n)


def _cluster_1d_indices(values: Sequence[float], tol: float) -> list[list[int]]:
    if not values:
        return []
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    clusters: list[list[int]] = [[indexed[0][0]]]
    anchor = indexed[0][1]
    for idx, val in indexed[1:]:
        if abs(val - anchor) <= tol:
            clusters[-1].append(idx)
            anchor = sum(values[i] for i in clusters[-1]) / len(clusters[-1])
        else:
            clusters.append([idx])
            anchor = val
    return clusters


def _is_axis_aligned_rect(corners: Sequence[tuple[float, float]]) -> tuple[float, float, float, float] | None:
    """Return ``(x0, y0, x1, y1)`` if 4 corners form an axis-aligned rectangle."""
    if len(corners) != 4:
        return None
    tol = 1e-2
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if (max_x - min_x) <= 1e-3 or (max_y - min_y) <= 1e-3:
        return None
    for i in range(4):
        p0 = corners[i]
        p1 = corners[(i + 1) % 4]
        dx = abs(p1[0] - p0[0])
        dy = abs(p1[1] - p0[1])
        if not ((dx <= tol and dy > 1e-3) or (dy <= tol and dx > 1e-3)):
            return None
        if i > 0:
            prev0 = corners[i - 1]
            prev_dx = abs(p0[0] - prev0[0])
            prev_dy = abs(p0[1] - prev0[1])
            # Adjacent edges must be orthogonal
            if (dx <= tol and prev_dx <= tol) or (dy <= tol and prev_dy <= tol):
                return None
    return (min_x, min_y, max_x, max_y)


class PdfPageView:
    """Visual top-left coordinate wrapper around a ``pypdfium2.PdfPage``."""

    def __init__(self, page: pdfium.PdfPage) -> None:
        self._page: pdfium.PdfPage | None = page
        self._textpage: pdfium.PdfTextPage | None = None
        self._chars_cache: list[_CharInfo] | None = None

        bx0, by0, bx1, by1 = _read_page_box(page)
        self._bx0 = bx0
        self._by0 = by0
        self._u_w = bx1 - bx0
        self._u_h = by1 - by0
        self._rot = _normalize_rotation(page.get_rotation())
        if self._rot in (0, 180):
            self._v_w = self._u_w
            self._v_h = self._u_h
        else:
            self._v_w = self._u_h
            self._v_h = self._u_w

    @property
    def rect(self) -> VisualRect:
        """Visual page bounding rectangle starting at ``(0, 0)``."""
        return VisualRect(0.0, 0.0, float(self._v_w), float(self._v_h))

    @property
    def rotation(self) -> int:
        """Normalized page rotation in degrees (``0``, ``90``, ``180``, or ``270``)."""
        return self._rot

    @property
    def raw_page(self) -> pdfium.PdfPage:
        if self._page is None:
            raise ValueError("PdfPageView has been closed")
        return self._page

    def _get_textpage(self) -> pdfium.PdfTextPage:
        if self._page is None:
            raise ValueError("PdfPageView has been closed")
        if self._textpage is None:
            self._textpage = self._page.get_textpage()
        return self._textpage

    def _to_visual_point(self, x: float, y: float) -> tuple[float, float]:
        return _pdf_point_to_visual(x, y, self._bx0, self._by0, self._u_w, self._u_h, self._rot)

    def _to_visual_rect(self, x0: float, y0: float, x1: float, y1: float) -> tuple[float, float, float, float]:
        return _pdf_rect_to_visual(x0, y0, x1, y1, self._bx0, self._by0, self._u_w, self._u_h, self._rot)

    def _extract_chars(self) -> list[_CharInfo]:
        if self._chars_cache is not None:
            return self._chars_cache

        tp = self._get_textpage()
        n_chars = int(tp.count_chars())
        if n_chars <= 0:
            self._chars_cache = []
            return self._chars_cache

        tp_raw = tp.raw
        fs_rect = raw.FS_RECTF()
        mat = raw.FS_MATRIX()
        c_left = ctypes.c_double()
        c_right = ctypes.c_double()
        c_bottom = ctypes.c_double()
        c_top = ctypes.c_double()
        flags_c = ctypes.c_long()
        font_buf_len = 256
        font_buf = ctypes.create_string_buffer(font_buf_len)
        font_cache: dict[int, tuple[str, int]] = {}

        chars: list[_CharInfo] = []
        for i in range(n_chars):
            codepoint = int(raw.FPDFText_GetUnicode(tp_raw, i))
            if codepoint == 0x0000:
                continue
            ch = "-" if codepoint == 0x0002 else chr(codepoint)

            has_box = bool(raw.FPDFText_GetLooseCharBox(tp_raw, i, ctypes.byref(fs_rect)))
            x0, y0, x1, y1 = (
                float(fs_rect.left),
                float(fs_rect.bottom),
                float(fs_rect.right),
                float(fs_rect.top),
            )
            if (not has_box) or abs(x1 - x0) <= 1e-6 or abs(y1 - y0) <= 1e-6:
                if raw.FPDFText_GetCharBox(
                    tp_raw,
                    i,
                    ctypes.byref(c_left),
                    ctypes.byref(c_right),
                    ctypes.byref(c_bottom),
                    ctypes.byref(c_top),
                ):
                    cx0, cx1, cy0, cy1 = (
                        float(c_left.value),
                        float(c_right.value),
                        float(c_bottom.value),
                        float(c_top.value),
                    )
                    if abs(cx1 - cx0) > 1e-6 or abs(cy1 - cy0) > 1e-6:
                        x0, y0, x1, y1 = cx0, cy0, cx1, cy1

            v_bbox = self._to_visual_rect(x0, y0, x1, y1)

            has_mat = bool(raw.FPDFText_GetMatrix(tp_raw, i, ctypes.byref(mat)))
            fs_raw = float(raw.FPDFText_GetFontSize(tp_raw, i))
            if has_mat:
                scale = max(math.hypot(float(mat.a), float(mat.b)), math.hypot(float(mat.c), float(mat.d)))
                eff_size = fs_raw * scale if scale > 1e-6 else fs_raw
                v_dir = _pdf_dir_to_visual(float(mat.a), float(mat.b), self._rot)
            else:
                eff_size = fs_raw
                v_dir = _pdf_dir_to_visual(1.0, 0.0, self._rot)

            if eff_size <= 1e-6:
                eff_size = max(v_bbox[2] - v_bbox[0], v_bbox[3] - v_bbox[1], 1.0)

            text_obj = raw.FPDFText_GetTextObject(tp_raw, i)
            text_obj_ptr = ctypes.cast(text_obj, ctypes.c_void_p).value if text_obj else None
            is_generated = raw.FPDFText_IsGenerated(tp_raw, i) == 1

            if text_obj_ptr is not None and text_obj_ptr in font_cache:
                font_name, norm_flags = font_cache[text_obj_ptr]
            else:
                flags_c.value = 0
                written = int(raw.FPDFText_GetFontInfo(tp_raw, i, font_buf, font_buf_len, ctypes.byref(flags_c)))
                if written > 0:
                    raw_bytes = font_buf.raw[: min(written, font_buf_len)].split(b"\x00", 1)[0]
                    font_name = raw_bytes.decode("utf-8", errors="replace")
                else:
                    font_name = ""
                norm_flags = _normalize_font_flags(font_name, int(flags_c.value))
                if text_obj_ptr is not None:
                    font_cache[text_obj_ptr] = (font_name, norm_flags)

            chars.append(
                _CharInfo(
                    ch=ch,
                    bbox=v_bbox,
                    direction=v_dir,
                    size=eff_size,
                    font=font_name,
                    flags=norm_flags,
                    text_obj_ptr=text_obj_ptr,
                    is_generated=is_generated,
                )
            )

        self._chars_cache = chars
        return self._chars_cache

    def get_visual_words(self) -> list[tuple[float, float, float, float, str, int, int, int]]:
        """Extract words in visual top-left space as 8-tuples ``(x0, y0, x1, y1, text, block, line, word)``."""
        chars = self._extract_chars()
        if not chars:
            return []

        words: list[tuple[float, float, float, float, str, int, int, int]] = []
        buf: list[_CharInfo] = []
        block_no = 0
        line_no = 0
        word_no = 0
        prev_end_d = 0.0
        prev_perp = 0.0
        prev_dir = (1.0, 0.0)
        saw_newline = False

        def _flush(new_line: bool) -> None:
            nonlocal block_no, line_no, word_no, saw_newline
            if buf:
                wb = _bbox_union_tuples([c.bbox for c in buf])
                text = "".join(c.ch for c in buf)
                words.append((wb[0], wb[1], wb[2], wb[3], text, block_no, line_no, word_no))
                buf.clear()
                if new_line:
                    line_no += 1
                    word_no = 0
                else:
                    word_no += 1
                saw_newline = False
            elif new_line and saw_newline:
                block_no += 1
                line_no = 0
                word_no = 0
                saw_newline = False

        for c in chars:
            if c.ch in ("\r", "\n"):
                _flush(new_line=True)
                if c.ch == "\n":
                    saw_newline = True
                continue
            if c.ch.isspace() or c.ch == "\u00a0":
                _flush(new_line=False)
                continue

            start_d, end_d, perp = _proj_span(c.bbox, c.direction)
            if buf:
                prev = buf[-1]
                dot = prev_dir[0] * c.direction[0] + prev_dir[1] * c.direction[1]
                ref_size = max(prev.size, c.size)
                perp_shift = abs(perp - prev_perp)
                fwd_gap = start_d - prev_end_d

                dir_changed = dot < 0.85
                line_shifted = perp_shift > max(2.5, ref_size * 0.45)
                jumped_back = fwd_gap < -max(3.0, ref_size * 0.8)
                gap_split = fwd_gap > max(2.2, ref_size * 0.28)

                if dir_changed or line_shifted or jumped_back:
                    _flush(new_line=True)
                elif gap_split:
                    _flush(new_line=False)

            buf.append(c)
            prev_dir = c.direction
            prev_end_d = end_d
            prev_perp = perp

        _flush(new_line=False)
        return words

    def get_visual_text_dict(self) -> dict[str, Any]:
        """Extract nested block/line/span text dictionary in visual top-left coordinates."""
        chars = self._extract_chars()
        if not chars:
            return {"width": float(self._v_w), "height": float(self._v_h), "blocks": []}

        spans: list[dict[str, Any]] = []
        span_dirs: list[tuple[float, float]] = []
        buf: list[_CharInfo] = []
        prev_end_d = 0.0
        prev_perp = 0.0

        def _flush_span() -> None:
            if not buf:
                return
            sb = _bbox_union_tuples([c.bbox for c in buf])
            first = buf[0]
            spans.append(
                {
                    "text": "".join(c.ch for c in buf),
                    "bbox": sb,
                    "size": float(first.size),
                    "font": first.font,
                    "flags": int(first.flags),
                }
            )
            span_dirs.append(first.direction)
            buf.clear()

        for c in chars:
            if c.ch in ("\r", "\n"):
                _flush_span()
                continue
            if c.text_obj_ptr is None and (c.ch.isspace() or c.ch == "\u00a0"):
                _flush_span()
                continue

            start_d, end_d, perp = _proj_span(c.bbox, c.direction)
            if buf:
                prev = buf[-1]
                dot = prev.direction[0] * c.direction[0] + prev.direction[1] * c.direction[1]
                ref_size = max(prev.size, c.size)
                perp_shift = abs(perp - prev_perp)
                fwd_gap = start_d - prev_end_d

                same_style = (
                    prev.text_obj_ptr == c.text_obj_ptr
                    and prev.font == c.font
                    and round(prev.size, 2) == round(c.size, 2)
                    and prev.flags == c.flags
                )
                if (
                    not same_style
                    or dot < 0.90
                    or perp_shift > max(3.0, ref_size * 0.5)
                    or fwd_gap > max(2.0, ref_size * 0.75)
                    or fwd_gap < -max(3.0, ref_size * 0.8)
                ):
                    _flush_span()

            if not buf and c.is_generated and (c.ch.isspace() or c.ch == "\u00a0"):
                continue

            buf.append(c)
            prev_end_d = end_d
            prev_perp = perp

        _flush_span()
        if not spans:
            return {"width": float(self._v_w), "height": float(self._v_h), "blocks": []}

        lines: list[dict[str, Any]] = []
        cur_spans: list[dict[str, Any]] = [spans[0]]
        line_dir = span_dirs[0]
        line_size = spans[0]["size"]
        _, _, line_perp = _proj_span(spans[0]["bbox"], line_dir)

        def _flush_line() -> None:
            lb = _bbox_union_tuples([s["bbox"] for s in cur_spans])
            lines.append({"bbox": lb, "dir": line_dir, "spans": list(cur_spans)})

        for sp, sdir in zip(spans[1:], span_dirs[1:]):
            dot = line_dir[0] * sdir[0] + line_dir[1] * sdir[1]
            _, _, sp_perp = _proj_span(sp["bbox"], line_dir)
            ref_size = max(line_size, sp["size"])
            if dot >= 0.90 and abs(sp_perp - line_perp) <= max(3.0, ref_size * 0.5):
                cur_spans.append(sp)
                line_size = ref_size
            else:
                _flush_line()
                cur_spans = [sp]
                line_dir = sdir
                line_size = sp["size"]
                _, _, line_perp = _proj_span(sp["bbox"], line_dir)

        _flush_line()

        block_bbox = _bbox_union_tuples([ln["bbox"] for ln in lines])
        return {
            "width": float(self._v_w),
            "height": float(self._v_h),
            "blocks": [{"type": 0, "bbox": block_bbox, "lines": lines}],
        }

    def get_plain_text(self) -> str:
        """Return plain text in reading order, compensating for page rotation when rotated."""
        tp = self._get_textpage()
        if int(tp.count_chars()) <= 0:
            return ""
        raw_text = (tp.get_text_range() or "").replace("\r\n", "\n")
        if self._rot == 0:
            return raw_text

        text_dict = self.get_visual_text_dict()
        horiz_spans: list[dict[str, Any]] = []
        for block in text_dict.get("blocks", ()):
            for line in block.get("lines", ()):
                direction = line.get("dir", (1.0, 0.0))
                if abs(float(direction[1])) > 0.8 and abs(float(direction[0])) < 0.2:
                    continue
                for span in line.get("spans", ()):
                    txt = (span.get("text") or "").strip()
                    if txt:
                        horiz_spans.append({"text": txt, "bbox": span["bbox"]})

        if not horiz_spans:
            return raw_text

        y_mids = [(s["bbox"][1] + s["bbox"][3]) * 0.5 for s in horiz_spans]
        rows = sorted(
            _cluster_1d_indices(y_mids, tol=3.0),
            key=lambda grp: sum(y_mids[i] for i in grp) / len(grp),
        )
        out_lines: list[str] = []
        for grp in rows:
            row_spans = sorted((horiz_spans[i] for i in grp), key=lambda s: float(s["bbox"][0]))
            out_lines.append(" ".join(s["text"] for s in row_spans).strip())
        return "\n".join(ln for ln in out_lines if ln)

    def _extract_path_drawing(
        self,
        obj: Any,
        eff_mat: tuple[float, float, float, float, float, float],
    ) -> dict[str, Any] | None:
        n_segs = int(raw.FPDFPath_CountSegments(obj))
        if n_segs <= 0:
            return None

        items: list[Any] = []
        all_pts: list[tuple[float, float]] = []
        seg_x = ctypes.c_float()
        seg_y = ctypes.c_float()

        subpath_start: tuple[float, float] | None = None
        subpath_cur: tuple[float, float] | None = None
        subpath_line_edges: list[tuple[tuple[float, float], tuple[float, float]]] = []
        subpath_has_curve = False
        subpath_closed = False

        def _flush_subpath() -> None:
            nonlocal subpath_start, subpath_cur, subpath_has_curve, subpath_closed
            if subpath_start is None:
                return
            if subpath_closed and subpath_cur is not None:
                if math.hypot(subpath_cur[0] - subpath_start[0], subpath_cur[1] - subpath_start[1]) > 0.1:
                    subpath_line_edges.append((subpath_cur, subpath_start))

            if (not subpath_has_curve) and subpath_closed and subpath_line_edges:
                corners = [edge[0] for edge in subpath_line_edges]
                rect_tuple = _is_axis_aligned_rect(corners)
                if rect_tuple is not None:
                    items.append(("re", VisualRect(*rect_tuple)))
                    subpath_line_edges.clear()
                    subpath_start = None
                    subpath_cur = None
                    subpath_has_curve = False
                    subpath_closed = False
                    return

            for a, b in subpath_line_edges:
                items.append(("l", VisualPoint(*a), VisualPoint(*b)))
            subpath_line_edges.clear()
            subpath_start = None
            subpath_cur = None
            subpath_has_curve = False
            subpath_closed = False

        idx = 0
        while idx < n_segs:
            seg = raw.FPDFPath_GetPathSegment(obj, idx)
            if not seg or not raw.FPDFPathSegment_GetPoint(seg, ctypes.byref(seg_x), ctypes.byref(seg_y)):
                idx += 1
                continue
            px, py = _apply_matrix(eff_mat, float(seg_x.value), float(seg_y.value))
            vpt = self._to_visual_point(px, py)
            seg_type = int(raw.FPDFPathSegment_GetType(seg))
            is_close = bool(raw.FPDFPathSegment_GetClose(seg))

            if seg_type == raw.FPDF_SEGMENT_MOVETO:
                _flush_subpath()
                subpath_start = vpt
                subpath_cur = vpt
                all_pts.append(vpt)
                subpath_closed = is_close
                idx += 1
            elif seg_type == raw.FPDF_SEGMENT_LINETO:
                if subpath_start is None:
                    subpath_start = vpt
                    subpath_cur = vpt
                else:
                    subpath_line_edges.append((subpath_cur, vpt))
                    subpath_cur = vpt
                all_pts.append(vpt)
                if is_close:
                    subpath_closed = True
                    _flush_subpath()
                idx += 1
            elif seg_type == raw.FPDF_SEGMENT_BEZIERTO:
                subpath_has_curve = True
                if subpath_cur is None:
                    subpath_start = vpt
                    subpath_cur = vpt
                if idx + 2 < n_segs:
                    seg1 = raw.FPDFPath_GetPathSegment(obj, idx + 1)
                    seg2 = raw.FPDFPath_GetPathSegment(obj, idx + 2)
                    t1 = int(raw.FPDFPathSegment_GetType(seg1)) if seg1 else -1
                    t2 = int(raw.FPDFPathSegment_GetType(seg2)) if seg2 else -1
                    if t1 == raw.FPDF_SEGMENT_BEZIERTO and t2 == raw.FPDF_SEGMENT_BEZIERTO:
                        c1_x, c1_y = ctypes.c_float(), ctypes.c_float()
                        c2_x, c2_y = ctypes.c_float(), ctypes.c_float()
                        raw.FPDFPathSegment_GetPoint(seg1, ctypes.byref(c1_x), ctypes.byref(c1_y))
                        raw.FPDFPathSegment_GetPoint(seg2, ctypes.byref(c2_x), ctypes.byref(c2_y))
                        v1 = self._to_visual_point(*_apply_matrix(eff_mat, float(c1_x.value), float(c1_y.value)))
                        v2 = self._to_visual_point(*_apply_matrix(eff_mat, float(c2_x.value), float(c2_y.value)))
                        items.append(
                            (
                                "c",
                                VisualPoint(*subpath_cur),
                                VisualPoint(*vpt),
                                VisualPoint(*v1),
                                VisualPoint(*v2),
                            )
                        )
                        all_pts.extend((vpt, v1, v2))
                        subpath_cur = v2
                        end_close = bool(raw.FPDFPathSegment_GetClose(seg2))
                        if end_close:
                            subpath_closed = True
                            _flush_subpath()
                        idx += 3
                        continue
                all_pts.append(vpt)
                subpath_cur = vpt
                if is_close:
                    subpath_closed = True
                    _flush_subpath()
                idx += 1
            else:
                idx += 1

        _flush_subpath()
        if not items or not all_pts:
            return None

        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        return {
            "rect": VisualRect(min(xs), min(ys), max(xs), max(ys)),
            "items": items,
        }

    def get_visual_drawings(
        self,
        *,
        max_depth: int = 12,
        max_objects: int = 50_000,
    ) -> list[dict[str, Any]]:
        """Extract visible vector paths and rectangles in visual top-left coordinates."""
        if self._page is None:
            raise ValueError("PdfPageView has been closed")

        drawings: list[dict[str, Any]] = []
        visited = [0]
        fillmode = ctypes.c_long()
        stroke = ctypes.c_long()
        identity = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

        def _walk(
            container: Any,
            count_fn: Any,
            get_fn: Any,
            parent_mat: tuple[float, float, float, float, float, float],
            depth: int,
        ) -> None:
            if depth > max_depth or visited[0] >= max_objects:
                return
            n_objs = int(count_fn(container))
            for i in range(n_objs):
                if visited[0] >= max_objects:
                    return
                visited[0] += 1
                obj = get_fn(container, i)
                if not obj:
                    continue
                obj_type = int(raw.FPDFPageObj_GetType(obj))
                if obj_type == raw.FPDF_PAGEOBJ_FORM:
                    child_mat = _mul_matrix(parent_mat, _read_obj_matrix(obj))
                    _walk(
                        obj,
                        raw.FPDFFormObj_CountObjects,
                        raw.FPDFFormObj_GetObject,
                        child_mat,
                        depth + 1,
                    )
                elif obj_type == raw.FPDF_PAGEOBJ_PATH:
                    fillmode.value = 0
                    stroke.value = 0
                    raw.FPDFPath_GetDrawMode(obj, ctypes.byref(fillmode), ctypes.byref(stroke))
                    if fillmode.value == 0 and stroke.value == 0:
                        continue
                    eff_mat = _mul_matrix(parent_mat, _read_obj_matrix(obj))
                    drw = self._extract_path_drawing(obj, eff_mat)
                    if drw is not None:
                        drawings.append(drw)

        _walk(
            self._page.raw,
            raw.FPDFPage_CountObjects,
            raw.FPDFPage_GetObject,
            identity,
            0,
        )
        return drawings

    def count_images(self, *, max_depth: int = 8, max_objects: int = 50_000) -> int:
        """Count embedded bitmap image objects across page and nested Form XObjects."""
        if self._page is None:
            raise ValueError("PdfPageView has been closed")

        count = 0
        visited = [0]

        def _walk(container: Any, count_fn: Any, get_fn: Any, depth: int) -> None:
            nonlocal count
            if depth > max_depth or visited[0] >= max_objects:
                return
            n_objs = int(count_fn(container))
            for i in range(n_objs):
                if visited[0] >= max_objects:
                    return
                visited[0] += 1
                obj = get_fn(container, i)
                if not obj:
                    continue
                obj_type = int(raw.FPDFPageObj_GetType(obj))
                if obj_type == raw.FPDF_PAGEOBJ_IMAGE:
                    count += 1
                elif obj_type == raw.FPDF_PAGEOBJ_FORM:
                    _walk(
                        obj,
                        raw.FPDFFormObj_CountObjects,
                        raw.FPDFFormObj_GetObject,
                        depth + 1,
                    )

        _walk(self._page.raw, raw.FPDFPage_CountObjects, raw.FPDFPage_GetObject, 0)
        return count

    def render_rgb(self, dpi: int, *, max_edge_px: int = 6000) -> np.ndarray:
        """Render the page onto an opaque white RGB ``uint8`` array, clamping oversized edges."""
        if self._page is None:
            raise ValueError("PdfPageView has been closed")

        max_dim = max(float(self._v_w), float(self._v_h), 1.0)
        effective_dpi = min(float(dpi), (float(max_edge_px) * 72.0) / max_dim)
        scale = max(effective_dpi / 72.0, 1e-4)

        bitmap = self._page.render(
            scale=scale,
            rev_byteorder=True,
            fill_color=(255, 255, 255, 255),
        )
        try:
            arr = bitmap.to_numpy()
            if arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[:, :, :3]
            return np.array(arr, dtype=np.uint8, copy=True, order="C")
        finally:
            bitmap.close()

    def close(self) -> None:
        """Release cached PDFium textpage and page handles deterministically."""
        self._chars_cache = None
        if self._textpage is not None:
            try:
                self._textpage.close()
            finally:
                self._textpage = None
        if self._page is not None:
            try:
                self._page.close()
            finally:
                self._page = None


class PdfDocumentView:
    """Lifecycle-managed wrapper around ``pypdfium2.PdfDocument``."""

    def __init__(self, source: Path | str | bytes | bytearray | memoryview) -> None:
        self._doc: pdfium.PdfDocument | None = None
        self._pages: dict[int, PdfPageView] = {}

        if isinstance(source, (bytes, bytearray, memoryview)):
            raw_source: str | Path | bytes = bytes(source)
            if not raw_source:
                raise ValueError("Failed to open PDF: empty byte stream")
        elif isinstance(source, (str, Path)):
            raw_source = str(source)
        else:
            raise ValueError(f"Unsupported PDF source type: {type(source).__name__}")

        try:
            self._doc = pdfium.PdfDocument(raw_source)
        except (pdfium.PdfiumError, OSError, TypeError, ValueError) as exc:
            raise ValueError(f"Failed to open PDF: {exc}") from exc

    def __len__(self) -> int:
        if self._doc is None:
            raise ValueError("PdfDocumentView has been closed")
        return len(self._doc)

    def __getitem__(self, index: int) -> PdfPageView:
        if self._doc is None:
            raise ValueError("PdfDocumentView has been closed")
        n_pages = len(self._doc)
        idx = int(index)
        if idx < 0:
            idx += n_pages
        if idx < 0 or idx >= n_pages:
            raise IndexError(f"Page index {index} out of range for {n_pages}-page document")
        if idx not in self._pages:
            self._pages[idx] = PdfPageView(self._doc[idx])
        return self._pages[idx]

    def __iter__(self) -> Iterator[PdfPageView]:
        for idx in range(len(self)):
            yield self[idx]

    def close(self) -> None:
        """Close all cached pages/textpages before closing the underlying document."""
        for pv in list(self._pages.values()):
            pv.close()
        self._pages.clear()
        if self._doc is not None:
            try:
                self._doc.close()
            finally:
                self._doc = None

    def __enter__(self) -> PdfDocumentView:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def open_pdf(source: Path | str | bytes | bytearray | memoryview) -> PdfDocumentView:
    """Open a PDF file path or byte buffer into a managed ``PdfDocumentView``."""
    return PdfDocumentView(source)


def ensure_page_view(page_or_view: PdfPageView | pdfium.PdfPage) -> PdfPageView:
    """Return ``page_or_view`` as a ``PdfPageView`` without double-wrapping."""
    if isinstance(page_or_view, PdfPageView):
        return page_or_view
    return PdfPageView(page_or_view)


def iter_page_views(
    doc_or_pages: PdfDocumentView | pdfium.PdfDocument | Sequence[PdfPageView | pdfium.PdfPage],
) -> Iterator[PdfPageView]:
    """Iterate ``PdfPageView`` objects from a document view, raw document, or page sequence."""
    if isinstance(doc_or_pages, PdfDocumentView):
        for idx in range(len(doc_or_pages)):
            yield doc_or_pages[idx]
        return
    if isinstance(doc_or_pages, pdfium.PdfDocument):
        for idx in range(len(doc_or_pages)):
            yield PdfPageView(doc_or_pages[idx])
        return
    for item in doc_or_pages:
        yield ensure_page_view(item)
