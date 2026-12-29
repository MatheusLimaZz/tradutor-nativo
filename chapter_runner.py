"""Unit-based chapter runner supporting sequential processing, grouping, and callbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from job_store import JobStore
from translator_engine import BaseTranslator, TranslationCancelled


@dataclass
class Unit:
    index: int
    title: str
    kind: str  # "chapter" | "page" | "toc"
    texts: list[str]
    section_type: str = "chapter"
    display_label: str = ""
    is_narrative: bool = True


def is_unit_included(
    unit: Unit,
    chapter_range: Optional[tuple[int, int]] = None,
    skip_non_narrative: bool = False,
) -> bool:
    """Return True if unit should be translated under skip_non_narrative and chapter_range filters."""
    if skip_non_narrative:
        if unit.kind == "toc" or not unit.is_narrative:
            return False
    if chapter_range is not None:
        start_r, end_r = chapter_range
        one_based = unit.index + 1
        if unit.kind in ("chapter", "page"):
            return start_r <= one_based <= end_r
        if unit.kind == "toc":
            return not skip_non_narrative
    return True


def run_units(
    units: list[Unit],
    translator: BaseTranslator,
    job_store: Optional[JobStore] = None,
    job_id: Optional[str] = None,
    chapter_range: Optional[tuple[int, int]] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    chapter_done_cb: Optional[Callable[[int], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    skip_non_narrative: bool = False,
) -> list[list[str]]:
    """Process translation units in order, respecting preferred group size and chapter ranges."""
    if not units:
        return []

    unit_results: list[Optional[list[str]]] = [None] * len(units)

    # 1. Initialize chapters and segments in job_store if provided (single batched transaction)
    if job_store and job_id:
        unit_records = [
            (
                u.index,
                u.display_label or u.title,
                u.kind,
                u.texts,
                [translator.cache_key_for(t) for t in u.texts],
                u.section_type,
            )
            for u in units
        ]
        job_store.init_units_batch(job_id, unit_records)

    # 2. Separate active units from skipped units based on chapter_range and semantic role
    included_units: list[Unit] = []
    skipped_updates: list[tuple[int, str, Optional[int]]] = []
    for u in units:
        if cancel_check and cancel_check():
            raise TranslationCancelled("Tradução cancelada pelo usuário.")

        if is_unit_included(u, chapter_range=chapter_range, skip_non_narrative=skip_non_narrative):
            included_units.append(u)
        else:
            # Skipped units retain their original source texts
            unit_results[u.index] = list(u.texts)
            if job_store and job_id:
                skipped_updates.append((u.index, "skipped", 0))
    if job_store and job_id and skipped_updates:
        job_store.set_chapters_status_batch(job_id, skipped_updates)

    # 3. Form groups of consecutive units up to translator.preferred_group_size
    preferred = getattr(translator, "preferred_group_size", 1)
    if preferred <= 0:
        preferred = 1

    groups: list[list[Unit]] = []
    current_group: list[Unit] = []
    current_count = 0

    for u in included_units:
        count = len(u.texts)
        if current_group and (current_count + count > preferred) and (current_count >= preferred):
            groups.append(current_group)
            current_group = []
            current_count = 0
        current_group.append(u)
        current_count += count

    if current_group:
        groups.append(current_group)

    # 4. Process groups in order
    total_segments_all = sum(len(u.texts) for u in included_units)
    done_segments_all = 0

    for group in groups:
        if cancel_check and cancel_check():
            raise TranslationCancelled("Tradução cancelada pelo usuário.")

        # Mark chapters as translating in a single transaction
        if job_store and job_id:
            job_store.set_chapters_status_batch(
                job_id,
                [(u.index, "translating", None) for u in group],
            )

        group_texts: list[str] = []
        slice_map: list[tuple[Unit, int, int]] = []
        for u in group:
            st = len(group_texts)
            group_texts.extend(u.texts)
            en = len(group_texts)
            slice_map.append((u, st, en))

        def _sub_progress(done_in_group: int, total_in_group: int) -> None:
            if progress_cb:
                current_total_done = done_segments_all + done_in_group
                progress_cb(
                    current_total_done,
                    max(1, total_segments_all),
                    f"Traduzindo: {current_total_done}/{total_segments_all} blocos...",
                )

        translated = translator.translate_batch(
            group_texts,
            cancel_check=cancel_check,
            progress_cb=_sub_progress if progress_cb else None,
        )

        done_updates: list[tuple[int, str, Optional[int]]] = []
        for u, st, en in slice_map:
            trans_slice = translated[st:en]
            unit_results[u.index] = trans_slice
            done_segments_all += len(trans_slice)
            if job_store and job_id:
                done_updates.append((u.index, "done", len(trans_slice)))
        if job_store and job_id and done_updates:
            job_store.set_chapters_status_batch(job_id, done_updates)
        if chapter_done_cb:
            for u, _st, _en in slice_map:
                chapter_done_cb(u.index)

    # Fill any remaining None with empty or original
    final_output: list[list[str]] = []
    for idx, res in enumerate(unit_results):
        if res is not None:
            final_output.append(res)
        else:
            final_output.append(list(units[idx].texts))

    return final_output
