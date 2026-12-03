"""Pure pypdfium2 synthetic PDF authoring helpers using visual top-left coordinates."""
from __future__ import annotations

import ctypes
import importlib
import io
from pathlib import Path
from typing import Any, Iterable, Sequence

import pypdfium2 as pdfium
import pypdfium2.raw as raw


def load_pdf_adapter() -> Any:
    """Import ``src.ingestion.pdf_adapter``."""
    return importlib.import_module("src.ingestion.pdf_adapter")


VisualRect = load_pdf_adapter().VisualRect

_CIRCLE_KAPPA = 0.5522847498

_FONT_ALIAS_MAP: dict[str, str] = {
    "helv": "Helvetica",
    "helvetica": "Helvetica",
    "hebo": "Helvetica-Bold",
    "helvetica-bold": "Helvetica-Bold",
    "cour": "Courier",
    "courier": "Courier",
    "courier-bold": "Courier-Bold",
    "tiro": "Times-Roman",
    "times-roman": "Times-Roman",
    "times-bold": "Times-Bold",
}

_BOLD_VARIANT_MAP: dict[str, str] = {
    "Helvetica": "Helvetica-Bold",
    "Courier": "Courier-Bold",
    "Times-Roman": "Times-Bold",
}

_REGULAR_TTF_CANDIDATES = (
    Path(r"C:\Windows\Fonts\segoeui.ttf"),
    Path(r"C:\Windows\Fonts\arial.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
)

_BOLD_TTF_CANDIDATES = (
    Path(r"C:\Windows\Fonts\segoeuib.ttf"),
    Path(r"C:\Windows\Fonts\arialbd.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
)


def _find_ttf_path(bold: bool) -> Path:
    candidates = _BOLD_TTF_CANDIDATES if bold else _REGULAR_TTF_CANDIDATES
    for path in candidates:
        if path.is_file():
            return path
    if bold:
        for path in _REGULAR_TTF_CANDIDATES:
            if path.is_file():
                return path
    raise FileNotFoundError("No Unicode TrueType font file found for synthetic PDF generation")


def _resolve_standard_font(fontname: str, bold: bool) -> str:
    mapped = _FONT_ALIAS_MAP.get(fontname.lower(), fontname)
    if bold:
        return _BOLD_VARIANT_MAP.get(mapped, mapped)
    return mapped


def _norm_color(color: Sequence[float] | None) -> tuple[int, int, int, int] | None:
    if color is None:
        return None
    r, g, b = float(color[0]), float(color[1]), float(color[2])
    a = float(color[3]) if len(color) > 3 else 1.0
    if max(r, g, b) <= 1.0:
        return (
            max(0, min(255, int(round(r * 255.0)))),
            max(0, min(255, int(round(g * 255.0)))),
            max(0, min(255, int(round(b * 255.0)))),
            max(0, min(255, int(round(a * 255.0 if a <= 1.0 else a)))),
        )
    return (
        max(0, min(255, int(round(r)))),
        max(0, min(255, int(round(g)))),
        max(0, min(255, int(round(b)))),
        max(0, min(255, int(round(a * 255.0 if a <= 1.0 else a)))),
    )


def _encode_utf16_wchar(text: str) -> Any:
    encoded = (text + "\x00").encode("utf-16-le")
    return (ctypes.c_ushort * (len(encoded) // 2)).from_buffer_copy(encoded)


def _needs_unicode_ttf(text: str) -> bool:
    return any(ord(ch) > 255 for ch in text)


class PdfTestPageBuilder:
    """Visual top-left drawing and text builder for a single synthetic PDF page."""

    def __init__(
        self,
        builder: PdfTestBuilder,
        page: pdfium.PdfPage,
        *,
        visual_w: float,
        visual_h: float,
        u_w: float,
        u_h: float,
        rotation: int,
    ) -> None:
        self._builder = builder
        self._page: pdfium.PdfPage | None = page
        self._visual_w = float(visual_w)
        self._visual_h = float(visual_h)
        self._u_w = float(u_w)
        self._u_h = float(u_h)
        self._rot = int(rotation) % 360
        self._finalized = False

    @property
    def rect(self) -> VisualRect:
        """Visual page bounds in points."""
        return VisualRect(0.0, 0.0, self._visual_w, self._visual_h)

    @property
    def rotation(self) -> int:
        return self._rot

    def _visual_to_pdf(self, vx: float, vy: float) -> tuple[float, float]:
        if self._rot == 0:
            return (float(vx), self._u_h - float(vy))
        if self._rot == 90:
            return (float(vy), float(vx))
        if self._rot == 180:
            return (self._u_w - float(vx), float(vy))
        return (self._u_w - float(vy), self._u_h - float(vx))

    def _visual_vec_to_pdf(self, dx: float, dy: float) -> tuple[float, float]:
        if self._rot == 0:
            return (float(dx), -float(dy))
        if self._rot == 90:
            return (float(dy), float(dx))
        if self._rot == 180:
            return (-float(dx), float(dy))
        return (-float(dy), -float(dx))

    def _apply_path_style(
        self,
        path_obj: Any,
        *,
        color: Sequence[float] | None,
        width: float,
        fill: Sequence[float] | None,
    ) -> None:
        stroke_rgba = _norm_color(color) if (color is not None and width > 0.0) else None
        fill_rgba = _norm_color(fill)
        fill_mode = raw.FPDF_FILLMODE_WINDING if fill_rgba is not None else raw.FPDF_FILLMODE_NONE
        stroke_flag = 1 if stroke_rgba is not None else 0
        raw.FPDFPath_SetDrawMode(path_obj, fill_mode, stroke_flag)
        if stroke_rgba is not None:
            raw.FPDFPageObj_SetStrokeColor(path_obj, *stroke_rgba)
            raw.FPDFPageObj_SetStrokeWidth(path_obj, float(width))
        if fill_rgba is not None:
            raw.FPDFPageObj_SetFillColor(path_obj, *fill_rgba)

    def insert_text(
        self,
        point: Sequence[float],
        text: str,
        fontsize: float = 11.0,
        rotate: int = 0,
        bold: bool = False,
        fontname: str = "Helvetica",
        scale_matrix: float = 1.0,
    ) -> None:
        """Insert single or multi-line text at visual baseline coordinates ``(vx, vy)``."""
        if self._page is None or not text:
            return

        vx0, vy0 = float(point[0]), float(point[1])
        text_rot = int(rotate) % 360
        if text_rot == 0:
            d_vis, u_vis = (1.0, 0.0), (0.0, -1.0)
        elif text_rot == 90:
            d_vis, u_vis = (0.0, -1.0), (-1.0, 0.0)
        elif text_rot == 180:
            d_vis, u_vis = (-1.0, 0.0), (0.0, 1.0)
        elif text_rot == 270:
            d_vis, u_vis = (0.0, 1.0), (1.0, 0.0)
        else:
            raise ValueError(f"Unsupported text rotation: {rotate} (expected 0, 90, 180, or 270)")

        a_dir = self._visual_vec_to_pdf(*d_vis)
        c_dir = self._visual_vec_to_pdf(*u_vis)
        mat_scale = float(scale_matrix)
        a, b = a_dir[0] * mat_scale, a_dir[1] * mat_scale
        c, d = c_dir[0] * mat_scale, c_dir[1] * mat_scale

        resolved_std = _resolve_standard_font(fontname, bold=bold)
        is_bold = bold or ("bold" in resolved_std.lower())
        use_ttf = _needs_unicode_ttf(text)
        ttf_font = self._builder._get_ttf_font(is_bold) if use_ttf else None
        std_font_bytes = resolved_std.encode("ascii")

        line_step = float(fontsize) * mat_scale * 1.2
        # Step downward in visual line-advance direction (-u_vis)
        adv_vx, adv_vy = -u_vis[0] * line_step, -u_vis[1] * line_step

        for line_idx, line_str in enumerate(text.split("\n")):
            if not line_str:
                continue
            lx = vx0 + line_idx * adv_vx
            ly = vy0 + line_idx * adv_vy
            px, py = self._visual_to_pdf(lx, ly)

            if ttf_font is not None:
                text_obj = raw.FPDFPageObj_CreateTextObj(self._builder._doc.raw, ttf_font, float(fontsize))
            else:
                text_obj = raw.FPDFPageObj_NewTextObj(self._builder._doc.raw, std_font_bytes, float(fontsize))

            wchar_buf = _encode_utf16_wchar(line_str)
            raw.FPDFText_SetText(text_obj, wchar_buf)
            raw.FPDFPageObj_Transform(text_obj, a, b, c, d, px, py)
            raw.FPDFPage_InsertObject(self._page.raw, text_obj)

    def insert_textbox(
        self,
        rect: Sequence[float],
        text: str,
        fontsize: float = 11.0,
        bold: bool = False,
        fontname: str = "Helvetica",
    ) -> None:
        """Insert wrapped text inside a visual ``(x0, y0, x1, y1)`` rectangle."""
        x0, y0, x1, y1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
        box_w = max(x1 - x0, fontsize)
        approx_chars = max(1, int(box_w / max(fontsize * 0.52, 1.0)))

        lines: list[str] = []
        for para in text.split("\n"):
            words = para.split(" ")
            cur = ""
            for w in words:
                candidate = w if not cur else f"{cur} {w}"
                if len(candidate) <= approx_chars:
                    cur = candidate
                else:
                    if cur:
                        lines.append(cur)
                    cur = w
            if cur or not words:
                lines.append(cur)

        line_h = float(fontsize) * 1.2
        max_lines = max(1, int((y1 - y0) / line_h))
        for idx, line in enumerate(lines[:max_lines]):
            if line:
                self.insert_text(
                    (x0, y0 + float(fontsize) + idx * line_h),
                    line,
                    fontsize=fontsize,
                    bold=bold,
                    fontname=fontname,
                )

    def draw_rect(
        self,
        rect: Sequence[float],
        *,
        color: Sequence[float] | None = (0.0, 0.0, 0.0),
        width: float = 0.8,
        fill: Sequence[float] | None = None,
    ) -> None:
        """Draw an axis-aligned rectangle from visual ``(x0, y0, x1, y1)`` bounds."""
        if self._page is None:
            return
        px0, py0 = self._visual_to_pdf(float(rect[0]), float(rect[1]))
        px1, py1 = self._visual_to_pdf(float(rect[2]), float(rect[3]))
        rx0, ry0 = min(px0, px1), min(py0, py1)
        rw, rh = abs(px1 - px0), abs(py1 - py0)
        obj = raw.FPDFPageObj_CreateNewRect(rx0, ry0, rw, rh)
        self._apply_path_style(obj, color=color, width=width, fill=fill)
        raw.FPDFPage_InsertObject(self._page.raw, obj)

    def draw_line(
        self,
        p1: Sequence[float],
        p2: Sequence[float],
        *,
        color: Sequence[float] | None = (0.0, 0.0, 0.0),
        width: float = 0.8,
    ) -> None:
        """Draw a straight line segment between visual points ``p1`` and ``p2``."""
        if self._page is None:
            return
        x1, y1 = self._visual_to_pdf(float(p1[0]), float(p1[1]))
        x2, y2 = self._visual_to_pdf(float(p2[0]), float(p2[1]))
        obj = raw.FPDFPageObj_CreateNewPath(x1, y1)
        raw.FPDFPath_LineTo(obj, x2, y2)
        self._apply_path_style(obj, color=color, width=width, fill=None)
        raw.FPDFPage_InsertObject(self._page.raw, obj)

    def draw_circle(
        self,
        center: Sequence[float],
        radius: float,
        *,
        color: Sequence[float] | None = (0.0, 0.0, 0.0),
        width: float = 1.0,
        fill: Sequence[float] | None = None,
    ) -> None:
        """Draw a circle via 4 cubic Bezier quadrants around visual ``center``."""
        if self._page is None:
            return
        cx, cy = float(center[0]), float(center[1])
        r = float(radius)
        k = r * _CIRCLE_KAPPA

        v_pts = [
            (cx + r, cy),
            # Q1: right -> bottom
            (cx + r, cy + k), (cx + k, cy + r), (cx, cy + r),
            # Q2: bottom -> left
            (cx - k, cy + r), (cx - r, cy + k), (cx - r, cy),
            # Q3: left -> top
            (cx - r, cy - k), (cx - k, cy - r), (cx, cy - r),
            # Q4: top -> right
            (cx + k, cy - r), (cx + r, cy - k), (cx + r, cy),
        ]
        p_pts = [self._visual_to_pdf(vx, vy) for vx, vy in v_pts]
        obj = raw.FPDFPageObj_CreateNewPath(*p_pts[0])
        for seg_idx in range(4):
            c1 = p_pts[1 + seg_idx * 3]
            c2 = p_pts[2 + seg_idx * 3]
            end = p_pts[3 + seg_idx * 3]
            raw.FPDFPath_BezierTo(obj, c1[0], c1[1], c2[0], c2[1], end[0], end[1])
        raw.FPDFPath_Close(obj)
        self._apply_path_style(obj, color=color, width=width, fill=fill)
        raw.FPDFPage_InsertObject(self._page.raw, obj)

    def draw_polyline(
        self,
        points: Sequence[Sequence[float]],
        *,
        width: float = 1.0,
        color: Sequence[float] | None = (0.0, 0.0, 0.0),
        close: bool = False,
        fill: Sequence[float] | None = None,
        line_cap: int | None = None,
        line_join: int | None = None,
    ) -> None:
        """Draw a multi-segment polyline through visual ``points``."""
        if self._page is None or len(points) < 2:
            return
        p0 = self._visual_to_pdf(float(points[0][0]), float(points[0][1]))
        obj = raw.FPDFPageObj_CreateNewPath(*p0)
        for pt in points[1:]:
            px, py = self._visual_to_pdf(float(pt[0]), float(pt[1]))
            raw.FPDFPath_LineTo(obj, px, py)
        if close:
            raw.FPDFPath_Close(obj)
        self._apply_path_style(obj, color=color, width=width, fill=fill)
        if line_cap is not None:
            raw.FPDFPageObj_SetLineCap(obj, int(line_cap))
        if line_join is not None:
            raw.FPDFPageObj_SetLineJoin(obj, int(line_join))
        raw.FPDFPage_InsertObject(self._page.raw, obj)

    def insert_solid_image(
        self,
        rect: Sequence[float],
        *,
        width_px: int = 12,
        height_px: int = 12,
        argb: int = 0xFF336699,
    ) -> None:
        """Insert a solid-color raster bitmap image placed at visual ``rect``."""
        if self._page is None:
            return
        px0, py0 = self._visual_to_pdf(float(rect[0]), float(rect[1]))
        px1, py1 = self._visual_to_pdf(float(rect[2]), float(rect[3]))
        rx0, ry0 = min(px0, px1), min(py0, py1)
        rw, rh = max(abs(px1 - px0), 1.0), max(abs(py1 - py0), 1.0)

        bmp = raw.FPDFBitmap_Create(int(width_px), int(height_px), 0)
        try:
            raw.FPDFBitmap_FillRect(bmp, 0, 0, int(width_px), int(height_px), int(argb))
            img_obj = raw.FPDFPageObj_NewImageObj(self._builder._doc.raw)
            raw.FPDFImageObj_SetBitmap(None, 0, img_obj, bmp)
        finally:
            raw.FPDFBitmap_Destroy(bmp)

        raw.FPDFPageObj_Transform(img_obj, rw, 0.0, 0.0, rh, rx0, ry0)
        raw.FPDFPage_InsertObject(self._page.raw, img_obj)

    def _finalize(self) -> None:
        if self._page is not None and not self._finalized:
            self._page.gen_content()
            self._finalized = True

    def _close(self) -> None:
        if self._page is not None:
            try:
                self._page.close()
            finally:
                self._page = None


class PdfTestBuilder:
    """Synthetic multi-page PDF builder powered by pypdfium2."""

    def __init__(self) -> None:
        self._doc: pdfium.PdfDocument | None = pdfium.PdfDocument.new()
        self._pages: list[PdfTestPageBuilder] = []
        self._ttf_fonts: dict[bool, Any] = {}

    def _get_ttf_font(self, bold: bool) -> Any:
        if self._doc is None:
            raise ValueError("PdfTestBuilder has been closed")
        if bold not in self._ttf_fonts:
            font_bytes = _find_ttf_path(bold).read_bytes()
            buf = (ctypes.c_ubyte * len(font_bytes)).from_buffer_copy(font_bytes)
            font_handle = raw.FPDFText_LoadFont(
                self._doc.raw,
                buf,
                len(font_bytes),
                raw.FPDF_FONT_TRUETYPE,
                1,
            )
            self._ttf_fonts[bold] = font_handle
        return self._ttf_fonts[bold]

    def new_page(
        self,
        width: float = 612.0,
        height: float = 792.0,
        rotation: int = 0,
    ) -> PdfTestPageBuilder:
        """Create a page whose visual dimensions are ``(width, height)`` at ``rotation``."""
        if self._doc is None:
            raise ValueError("PdfTestBuilder has been closed")
        rot = int(rotation) % 360
        if rot not in (0, 90, 180, 270):
            raise ValueError(f"Unsupported page rotation: {rotation}")
        u_w, u_h = (float(width), float(height)) if rot in (0, 180) else (float(height), float(width))
        raw_page = self._doc.new_page(u_w, u_h)
        if rot != 0:
            raw_page.set_rotation(rot)
        page_builder = PdfTestPageBuilder(
            self,
            raw_page,
            visual_w=float(width),
            visual_h=float(height),
            u_w=u_w,
            u_h=u_h,
            rotation=rot,
        )
        self._pages.append(page_builder)
        return page_builder

    def save(self, path: Path | str) -> Path:
        """Generate content streams, write PDF to ``path``, and close all handles."""
        if self._doc is None:
            raise ValueError("PdfTestBuilder has been closed")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            for page in self._pages:
                page._finalize()
            self._doc.save(str(target))
        finally:
            self.close()
        return target

    def to_bytes(self) -> bytes:
        """Generate content streams, serialize PDF bytes, and close all handles."""
        if self._doc is None:
            raise ValueError("PdfTestBuilder has been closed")
        buf = io.BytesIO()
        try:
            for page in self._pages:
                page._finalize()
            self._doc.save(buf)
            return buf.getvalue()
        finally:
            self.close()

    def close(self) -> None:
        """Release all page, font, and document handles cleanly."""
        for page in self._pages:
            page._close()
        self._pages.clear()
        for font_handle in self._ttf_fonts.values():
            if font_handle:
                raw.FPDFFont_Close(font_handle)
        self._ttf_fonts.clear()
        if self._doc is not None:
            try:
                self._doc.close()
            finally:
                self._doc = None

    def __enter__(self) -> PdfTestBuilder:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def slice_pdf_pages(source_pdf: Path | str, out_path: Path | str, zero_based_pages: Iterable[int]) -> Path:
    """Slice 0-based page indices from ``source_pdf`` into ``out_path`` via pypdfium2."""
    src_path = Path(source_pdf)
    dst_path = Path(out_path)
    src = pdfium.PdfDocument(str(src_path))
    dst = pdfium.PdfDocument.new()
    try:
        valid_pages = [int(p) for p in zero_based_pages if 0 <= int(p) < len(src)]
        if not valid_pages:
            raise ValueError(f"No valid pages in {list(zero_based_pages)} for {src_path} (len={len(src)})")
        dst.import_pages(src, pages=valid_pages)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst.save(str(dst_path))
    finally:
        dst.close()
        src.close()
    return dst_path
