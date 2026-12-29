"""Structure-preserving in-place PDF translator using PyMuPDF (fitz)."""

from __future__ import annotations

import html
import os
import re
from collections import Counter
from typing import Any, Callable, Optional

import pymupdf as fitz

from chapter_runner import Unit, run_units
from job_store import JobStore, compute_file_hash
from translator_engine import BaseTranslator, TranslationCancelled, _log_event


def _has_alpha(text: str) -> bool:
    return any(ch.isalpha() for ch in text)


def _int_color_to_hex(color_int: int) -> str:
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8) & 0xFF
    b = color_int & 0xFF
    return f"#{r:02x}{g:02x}{b:02x}"


def _sample_bg_rgb(pixmap: fitz.Pixmap, rect: fitz.Rect) -> tuple[float, float, float]:
    """Sample median background RGB (0..1 floats) around the corners/edges of rect."""
    w, h = pixmap.width, pixmap.height
    if w <= 0 or h <= 0 or pixmap.n < 3:
        return (1.0, 1.0, 1.0)

    x0 = max(0, min(w - 1, int(rect.x0)))
    y0 = max(0, min(h - 1, int(rect.y0)))
    x1 = max(0, min(w - 1, int(rect.x1)))
    y1 = max(0, min(h - 1, int(rect.y1)))
    xm = max(0, min(w - 1, int((rect.x0 + rect.x1) / 2)))
    ym = max(0, min(h - 1, int((rect.y0 + rect.y1) / 2)))

    sample_points = [
        (max(0, x0 - 1), max(0, y0 - 1)),
        (min(w - 1, x1 + 1), max(0, y0 - 1)),
        (max(0, x0 - 1), min(h - 1, y1 + 1)),
        (min(w - 1, x1 + 1), min(h - 1, y1 + 1)),
        (xm, max(0, y0 - 1)),
        (xm, min(h - 1, y1 + 1)),
        (x0, ym),
        (x1, ym),
    ]

    rs, gs, bs = [], [], []
    for px, py in sample_points:
        pixel = pixmap.pixel(px, py)
        rs.append(pixel[0])
        gs.append(pixel[1])
        bs.append(pixel[2])

    rs.sort()
    gs.sort()
    bs.sort()
    mid = len(rs) // 2
    return (rs[mid] / 255.0, gs[mid] / 255.0, bs[mid] / 255.0)


def _merge_lines(lines: list[dict]) -> str:
    """Join lines within a block, repairing soft hyphenated line breaks."""
    raw_lines: list[str] = []
    for line in lines:
        spans = line.get("spans", [])
        line_text = "".join(span.get("text", "") for span in spans)
        if line_text.strip():
            raw_lines.append(line_text.rstrip())

    if not raw_lines:
        return ""

    joined = "\n".join(raw_lines)
    # Repair soft hyphenated words across line breaks (e.g. "inter-\nnational" -> "international")
    joined = re.sub(r"([A-Za-zÀ-ÖØ-öø-ÿ])-\s*\n\s*([A-Za-zÀ-ÖØ-öø-ÿ])", r"\1\2", joined)
    joined = re.sub(r"\s*\n\s*", " ", joined)
    return re.sub(r"\s{2,}", " ", joined).strip()


def _extract_block_style(block: dict, block_rect: fitz.Rect) -> dict:
    """Compute dominant font size, color, bold/italic, serif hint, and alignment."""
    size_weights: Counter[float] = Counter()
    color_weights: Counter[int] = Counter()
    bold_chars = 0
    italic_chars = 0
    serif_chars = 0
    total_chars = 0
    line_lefts: list[float] = []
    line_rights: list[float] = []

    for line in block.get("lines", []):
        lbbox = line.get("bbox")
        if lbbox:
            line_lefts.append(lbbox[0])
            line_rights.append(lbbox[2])
        for span in line.get("spans", []):
            txt = span.get("text", "").strip()
            if not txt:
                continue
            weight = len(txt)
            total_chars += weight
            size = round(float(span.get("size", 11.0)), 1)
            size_weights[size] += weight
            color_weights[int(span.get("color", 0))] += weight

            flags = int(span.get("flags", 0))
            font_name = (span.get("font") or "").lower()
            if (flags & 16) or "bold" in font_name or "black" in font_name or "heavy" in font_name:
                bold_chars += weight
            if (flags & 2) or "italic" in font_name or "oblique" in font_name:
                italic_chars += weight
            if any(s in font_name for s in ("times", "serif", "garamond", "georgia", "palatino", "cambria")):
                serif_chars += weight

    dominant_size = size_weights.most_common(1)[0][0] if size_weights else 11.0
    dominant_color = _int_color_to_hex(color_weights.most_common(1)[0][0]) if color_weights else "#000000"
    is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.55
    is_italic = total_chars > 0 and (italic_chars / total_chars) >= 0.55
    is_serif = total_chars > 0 and (serif_chars / total_chars) >= 0.55

    # Estimate alignment when multiple lines exist inside the bounding box
    text_align = "left"
    if len(line_lefts) >= 2 and block_rect.width > 20:
        left_margins = [abs(l - block_rect.x0) for l in line_lefts]
        right_margins = [abs(block_rect.x1 - r) for r in line_rights]
        centered_lines = sum(
            1
            for lm, rm in zip(left_margins, right_margins)
            if lm > 4 and rm > 4 and abs(lm - rm) < 6
        )
        if centered_lines >= len(line_lefts) * 0.6:
            text_align = "center"
        elif max(right_margins[:-1] or [0]) < 4.0 and max(left_margins) < 4.0:
            text_align = "justify"

    return {
        "font_size": max(5.5, dominant_size),
        "color": dominant_color,
        "bold": is_bold,
        "italic": is_italic,
        "serif": is_serif,
        "align": text_align,
    }


def _safe_expand_rect(rect: fitz.Rect, page_rect: fitz.Rect, all_rects: list[fitz.Rect], idx: int) -> fitz.Rect:
    """Expand rect slightly (+1.5pt right/bottom) when no other text block overlaps."""
    candidate = fitz.Rect(
        rect.x0,
        rect.y0,
        min(page_rect.x1 - 2.0, rect.x1 + 1.5),
        min(page_rect.y1 - 2.0, rect.y1 + 1.5),
    )
    for j, other in enumerate(all_rects):
        if j == idx:
            continue
        if candidate.intersects(other) and not rect.intersects(other):
            return fitz.Rect(rect)
    return candidate


def list_pdf_units(input_path: str) -> list[dict[str, Any]]:
    """List pages in a PDF file, enriching labels with PDF Outline/Bookmarks when available."""
    if not os.path.exists(input_path):
        return []
    try:
        doc = fitz.open(input_path)
        total = len(doc)
        outline_by_page: dict[int, str] = {}
        try:
            for item in doc.get_toc() or []:
                if len(item) >= 3:
                    p_1based = int(item[2])
                    title = str(item[1] or "").strip()
                    if 1 <= p_1based <= total and title and p_1based not in outline_by_page:
                        outline_by_page[p_1based] = title
        except Exception:
            pass
        doc.close()
        units: list[dict[str, Any]] = []
        for i in range(total):
            p_num = i + 1
            bm = outline_by_page.get(p_num, "")
            label = f"Pág. {p_num} — {bm}" if bm else f"Página {p_num}"
            units.append(
                {
                    "index": i,
                    "title": bm or f"Página {p_num}",
                    "display_label": label,
                    "section_type": "page",
                    "is_narrative": True,
                    "chapter_number": str(p_num),
                    "icon": "⚪",
                    "kind": "page",
                }
            )
        return units
    except Exception:
        return []


def extract_pdf_preview_snippet(
    input_path: str,
    min_chars: int = 200,
    max_pages: int = 10,
) -> str:
    """Fast scan of the first pages to extract a representative paragraph for preview."""
    if not os.path.exists(input_path):
        return ""
    best = ""
    doc = fitz.open(input_path)
    try:
        limit = min(len(doc), max(1, max_pages))
        for page_idx in range(limit):
            text_dict = doc[page_idx].get_text("dict", flags=fitz.TEXTFLAGS_TEXT)
            for blk in text_dict.get("blocks", []):
                if blk.get("type", -1) != 0:
                    continue
                text = _merge_lines(blk.get("lines", []))
                clean = text.strip()
                if not clean or not _has_alpha(clean):
                    continue
                if len(clean) >= min_chars:
                    return clean
                if len(clean) > len(best):
                    best = clean
    finally:
        doc.close()
    return best


def collect_pdf_units_for_estimate(input_path: str) -> list[Unit]:
    """Quickly collect PDF page units (text blocks only, no pixmap rendering) for workload estimation."""
    if not os.path.exists(input_path):
        return []
    units: list[Unit] = []
    doc = fitz.open(input_path)
    try:
        for page_idx in range(len(doc)):
            text_dict = doc[page_idx].get_text("dict", flags=fitz.TEXTFLAGS_TEXT)
            page_texts: list[str] = []
            for blk in text_dict.get("blocks", []):
                if blk.get("type", -1) != 0:
                    continue
                rect = fitz.Rect(blk["bbox"])
                if rect.is_empty or rect.width < 2 or rect.height < 2:
                    continue
                text = _merge_lines(blk.get("lines", []))
                if text and _has_alpha(text):
                    page_texts.append(text)
            units.append(Unit(index=page_idx, title=f"Página {page_idx + 1}", kind="page", texts=page_texts))
    finally:
        doc.close()
    return units


def translate_pdf(
    input_path: str,
    output_path: str,
    translator: BaseTranslator,
    bilingual: bool = False,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    job_store: Optional[JobStore] = None,
    chapter_range: Optional[tuple[int, int]] = None,
    chapter_done_cb: Optional[Callable[[int], None]] = None,
    skip_non_narrative: bool = False,
) -> str:
    """Translate a PDF in-place by redacting original text and inserting auto-fitted HTML boxes."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    doc = fitz.open(input_path)

    try:
        total_pages = len(doc)
        if progress_callback:
            progress_callback(0, 100, f"Analisando páginas ({total_pages} páginas)...")

        units: list[Unit] = []
        page_records: list[dict] = []
        start_r, end_r = chapter_range if chapter_range else (None, None)

        # Pass 1: extract all blocks, styles, and background colors across selected pages
        for page_idx in range(total_pages):
            if cancel_check and cancel_check():
                raise TranslationCancelled("Tradução cancelada pelo usuário.")

            one_based = page_idx + 1
            in_range = True if (start_r is None or end_r is None) else (start_r <= one_based <= end_r)
            if not in_range:
                units.append(
                    Unit(index=page_idx, title=f"Página {one_based}", kind="page", texts=[])
                )
                page_records.append(
                    {
                        "page_idx": page_idx,
                        "extracted_items": [],
                        "all_rects": [],
                    }
                )
                continue

            page = doc[page_idx]
            text_dict = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT)
            raw_blocks = text_dict.get("blocks", [])

            extracted_items: list[dict] = []
            all_rects: list[fitz.Rect] = []

            for blk in raw_blocks:
                if blk.get("type", -1) != 0:
                    continue
                rect = fitz.Rect(blk["bbox"])
                if rect.is_empty or rect.width < 2 or rect.height < 2:
                    continue
                text = _merge_lines(blk.get("lines", []))
                if not text or not _has_alpha(text):
                    continue
                style = _extract_block_style(blk, rect)
                all_rects.append(rect)
                extracted_items.append(
                    {
                        "rect": rect,
                        "text": text,
                        "style": style,
                    }
                )

            page_texts: list[str] = []
            if extracted_items:
                pixmap = page.get_pixmap(dpi=72, alpha=False)
                for item in extracted_items:
                    item["bg_rgb"] = _sample_bg_rgb(pixmap, item["rect"])
                    page_texts.append(item["text"])

            units.append(
                Unit(index=page_idx, title=f"Página {page_idx + 1}", kind="page", texts=page_texts)
            )
            page_records.append(
                {
                    "page_idx": page_idx,
                    "extracted_items": extracted_items,
                    "all_rects": all_rects,
                }
            )

        if total_pages > 0 and sum(len(u.texts) for u in units) == 0:
            warn_msg = (
                "[pdf] Aviso: nenhum texto selecionável detectado neste PDF "
                "(possivelmente PDF escaneado/somente imagens; requer OCR)."
            )
            _log_event(warn_msg)
            if progress_callback:
                progress_callback(0, 100, warn_msg)

        # Pass 2: translate pages in order via chapter_runner and track in job_store
        job_id = None
        if job_store:
            book_hash = compute_file_hash(input_path)
            job_id = job_store.create_or_resume_job(
                book_hash=book_hash,
                input_path=input_path,
                output_path=output_path,
                engine=translator.engine_name,
                model=translator.model_id,
                src_lang=translator.source_lang,
                tgt_lang=translator.target_lang,
                total_chapters=len(units),
            )

        try:
            translated_units = run_units(
                units=units,
                translator=translator,
                job_store=job_store,
                job_id=job_id,
                chapter_range=chapter_range,
                progress_cb=progress_callback,
                chapter_done_cb=chapter_done_cb,
                cancel_check=cancel_check,
                skip_non_narrative=skip_non_narrative,
            )
            if job_store and job_id:
                job_store.set_job_status(job_id, "done")
        except TranslationCancelled:
            if job_store and job_id:
                job_store.set_job_status(job_id, "cancelled")
            raise
        except Exception:
            if job_store and job_id:
                job_store.set_job_status(job_id, "failed")
            raise

        if progress_callback:
            progress_callback(100, 100, "Reescrevendo páginas do PDF...")

        # Pass 3: redact original text glyphs and insert auto-fitted HTML boxes
        img_flag = getattr(fitz, "PDF_REDACT_IMAGE_NONE", 0)
        art_flag = getattr(fitz, "PDF_REDACT_LINE_ART_NONE", 0)

        for rec in page_records:
            extracted_items = rec["extracted_items"]
            if not extracted_items:
                continue

            page = doc[rec["page_idx"]]
            all_rects = rec["all_rects"]
            translated_slice = translated_units[rec["page_idx"]]

            for item in extracted_items:
                page.add_redact_annot(item["rect"], fill=item["bg_rgb"])

            page.apply_redactions(images=img_flag, graphics=art_flag)

            for idx, (item, trans_txt) in enumerate(zip(extracted_items, translated_slice)):
                box_rect = _safe_expand_rect(item["rect"], page.rect, all_rects, idx)
                style = item["style"]
                font_family = "serif" if style["serif"] else "sans-serif"
                font_weight = "bold" if style["bold"] else "normal"
                font_style = "italic" if style["italic"] else "normal"

                css = (
                    f"* {{ "
                    f"font-family: {font_family}; "
                    f"font-size: {style['font_size']:.1f}pt; "
                    f"font-weight: {font_weight}; "
                    f"font-style: {font_style}; "
                    f"color: {style['color']}; "
                    f"text-align: {style['align']}; "
                    f"line-height: 1.18; "
                    f"margin: 0; padding: 0; "
                    f"}} "
                    f".orig {{ "
                    f"font-size: 0.78em; "
                    f"color: #555555; "
                    f"margin-bottom: 2px; "
                    f"}}"
                )

                safe_trans = html.escape(trans_txt).replace("\n", "<br/>")
                if bilingual:
                    safe_orig = html.escape(item["text"]).replace("\n", "<br/>")
                    html_str = f'<div class="orig">{safe_orig}</div><div class="trans">{safe_trans}</div>'
                else:
                    html_str = f"<div>{safe_trans}</div>"

                try:
                    page.insert_htmlbox(box_rect, html_str, css=css)
                except Exception:
                    expanded = fitz.Rect(
                        box_rect.x0,
                        box_rect.y0,
                        min(page.rect.x1 - 2.0, box_rect.x1 + 8.0),
                        min(page.rect.y1 - 2.0, box_rect.y1 + 8.0),
                    )
                    page.insert_htmlbox(expanded, html_str, css=css)

        if progress_callback:
            total_blocks = max(1, sum(len(u.texts) for u in units))
            progress_callback(total_blocks, total_blocks, "Salvando arquivo PDF final...")

        doc.save(output_path, garbage=3, deflate=True)
        return output_path
    finally:
        doc.close()
