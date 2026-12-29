"""Unified file-routing pipeline for EPUB, PDF, MOBI, and AZW3 translation."""

from __future__ import annotations

import os
from typing import Any, Callable, Optional

from epub_processor import translate_epub
from job_store import JobStore
from mobi_processor import translate_mobi
from pdf_processor import translate_pdf
from translator_engine import BaseTranslator, CacheOnlyTranslator, TranslationCache

SUPPORTED_EXTENSIONS = {".epub", ".pdf", ".mobi", ".azw3"}


def list_book_units(input_path: str) -> list[dict[str, Any]]:
    """Inspect book units (chapters for EPUB/MOBI/AZW3, pages for PDF)."""
    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".epub":
        from epub_processor import list_epub_units
        return list_epub_units(input_path)
    if ext == ".pdf":
        from pdf_processor import list_pdf_units
        return list_pdf_units(input_path)
    if ext in (".mobi", ".azw3"):
        from mobi_processor import list_mobi_units
        return list_mobi_units(input_path)
    return []


def extract_preview_snippet(input_path: str, min_chars: int = 200) -> str:
    """Quickly extract a representative paragraph (>= min_chars if available) without parsing the whole book."""
    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".epub":
        from epub_processor import extract_epub_preview_snippet
        return extract_epub_preview_snippet(input_path, min_chars=min_chars)
    if ext == ".pdf":
        from pdf_processor import extract_pdf_preview_snippet
        return extract_pdf_preview_snippet(input_path, min_chars=min_chars)
    if ext in (".mobi", ".azw3"):
        from mobi_processor import extract_mobi_preview_snippet
        return extract_mobi_preview_snippet(input_path, min_chars=min_chars)
    return ""


def translate_book(
    input_path: str,
    output_path: str,
    translator: BaseTranslator,
    bilingual: bool = False,
    mobi_output_format: str = "mobi",
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    job_store: Optional[JobStore] = None,
    chapter_range: Optional[tuple[int, int]] = None,
    chapter_done_cb: Optional[Callable[[int], None]] = None,
    skip_non_narrative: bool = False,
    strip_watermarks: bool = True,
) -> str:
    """Route translation to the appropriate structure-preserving processor."""
    ext = os.path.splitext(input_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Formato não suportado: '{ext}'. Use: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".epub":
        return translate_epub(
            input_path=input_path,
            output_path=output_path,
            translator=translator,
            bilingual=bilingual,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
            job_store=job_store,
            chapter_range=chapter_range,
            chapter_done_cb=chapter_done_cb,
            skip_non_narrative=skip_non_narrative,
            strip_watermarks=strip_watermarks,
        )

    if ext == ".pdf":
        return translate_pdf(
            input_path=input_path,
            output_path=output_path,
            translator=translator,
            bilingual=bilingual,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
            job_store=job_store,
            chapter_range=chapter_range,
            chapter_done_cb=chapter_done_cb,
            skip_non_narrative=skip_non_narrative,
        )

    return translate_mobi(
        input_path=input_path,
        output_path=output_path,
        translator=translator,
        bilingual=bilingual,
        output_format=mobi_output_format,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
        job_store=job_store,
        chapter_range=chapter_range,
        chapter_done_cb=chapter_done_cb,
        skip_non_narrative=skip_non_narrative,
    )


def export_partial(
    input_path: str,
    output_path: str,
    base_translator: BaseTranslator,
    cache: Optional[TranslationCache] = None,
    bilingual: bool = False,
    mobi_output_format: str = "mobi",
    chapter_range: Optional[tuple[int, int]] = None,
    skip_non_narrative: bool = False,
    strip_watermarks: bool = True,
) -> str:
    """Generate a partial translated book from currently cached segments without making any network calls."""
    cache_translator = CacheOnlyTranslator(base_translator, cache=cache)
    return translate_book(
        input_path=input_path,
        output_path=output_path,
        translator=cache_translator,
        bilingual=bilingual,
        mobi_output_format=mobi_output_format,
        chapter_range=chapter_range,
        skip_non_narrative=skip_non_narrative,
        strip_watermarks=strip_watermarks,
    )


def estimate_translation_workload(
    input_path: str,
    translator: BaseTranslator,
    chapter_range: Optional[tuple[int, int]] = None,
    skip_non_narrative: bool = False,
) -> dict[str, int]:
    """Estimate cached vs uncached segments, characters, API requests, and tokens before translating."""
    from chapter_runner import is_unit_included

    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".epub":
        from epub_processor import collect_epub_units_for_estimate
        units = collect_epub_units_for_estimate(input_path)
    elif ext == ".pdf":
        from pdf_processor import collect_pdf_units_for_estimate
        units = collect_pdf_units_for_estimate(input_path)
    elif ext in (".mobi", ".azw3"):
        from mobi_processor import collect_mobi_units_for_estimate
        units = collect_mobi_units_for_estimate(input_path)
    else:
        units = []

    included = [
        u for u in units
        if is_unit_included(u, chapter_range=chapter_range, skip_non_narrative=skip_non_narrative)
    ]

    all_texts: list[str] = []
    keys: list[str] = []
    for u in included:
        for txt in u.texts:
            if txt and txt.strip():
                all_texts.append(txt)
                keys.append(translator.cache_key_for(txt))

    cached_map = translator.cache.get_many(keys) if keys else {}
    cached_segments = 0
    uncached_segments = 0
    uncached_unique_texts: dict[str, str] = {}
    for txt, key in zip(all_texts, keys):
        if key in cached_map:
            cached_segments += 1
        else:
            uncached_segments += 1
            uncached_unique_texts.setdefault(key, txt.strip())

    unique_list = list(uncached_unique_texts.values())
    uncached_chars = sum(len(t) for t in unique_list)

    max_batch_items = max(1, int(getattr(translator, "max_batch_items", getattr(translator, "MAX_BATCH_ITEMS", 20))))
    max_batch_chars = max(500, int(getattr(translator, "max_batch_chars", getattr(translator, "MAX_BATCH_CHARS", 3200))))
    est_requests = 0
    if unique_list:
        cur_items = 0
        cur_chars = 0
        est_requests = 1
        for t in unique_list:
            t_len = len(t)
            if cur_items > 0 and (cur_items >= max_batch_items or cur_chars + t_len > max_batch_chars):
                est_requests += 1
                cur_items = 0
                cur_chars = 0
            cur_items += 1
            cur_chars += t_len

    est_input_tokens = int(uncached_chars / 3.8) + (est_requests * 180) if unique_list else 0
    est_output_tokens = int(uncached_chars / 3.2) if unique_list else 0

    return {
        "total_units": len(units),
        "included_units": len(included),
        "total_segments": len(all_texts),
        "cached_segments": cached_segments,
        "uncached_segments": uncached_segments,
        "uncached_unique": len(unique_list),
        "uncached_chars": uncached_chars,
        "est_input_tokens": est_input_tokens,
        "est_output_tokens": est_output_tokens,
        "est_requests": est_requests,
    }
