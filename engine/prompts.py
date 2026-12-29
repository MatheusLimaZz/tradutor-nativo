"""Prompt composition, compact-marker parsing, context formatting, and punctuation normalization."""

from __future__ import annotations

import re
from typing import Any, Callable, Optional

from engine.cache import _log_event, is_ignorable_identical
from glossary import Glossary

_COMPACT_LINE_MARKER_RE = re.compile(r"(?:^|[\r\n])[ \t]*\[\[(\d+)\]\][ \t]*")
_COMPACT_ANY_MARKER_RE = re.compile(r"\[\[(\d+)\]\][ \t]*")
_CODE_FENCE_OPEN_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?")
_CODE_FENCE_CLOSE_RE = re.compile(r"\n?```\s*$")

# lowercase letter (or closing quote/bracket) + sentence punctuation glued to the next sentence.
_GLUED_SENTENCE_RE = re.compile(r"(?<=[a-zà-öø-ÿ0-9\)\]”’])([.!?…]+[”’\"]?)(?=[A-ZÀ-ÖØ-Þ“‘¿¡])")
_GLUED_COMMA_RE = re.compile(r"(?<=[a-zà-öø-ÿ])([,;])(?=[A-Za-zÀ-ÖØ-öø-ÿ])")


def _split_outer_whitespace(text: str) -> tuple[str, str, str]:
    if not text:
        return "", "", ""
    lstripped = text.lstrip()
    if not lstripped:
        return text, "", ""
    lead_len = len(text) - len(lstripped)
    core = lstripped.rstrip()
    trail_len = len(lstripped) - len(core)
    lead = text[:lead_len] if lead_len else ""
    trail = text[len(text) - trail_len :] if trail_len else ""
    return lead, core, trail


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_OPEN_RE.sub("", cleaned)
        cleaned = _CODE_FENCE_CLOSE_RE.sub("", cleaned)
    return cleaned.strip()


def _find_compact_markers(text: str) -> list[re.Match]:
    """Locate [[N]] markers preferring line starts, falling back to inline occurrences."""
    matches = list(_COMPACT_LINE_MARKER_RE.finditer(text))
    if not matches:
        matches = list(_COMPACT_ANY_MARKER_RE.finditer(text))
    return matches


def _parse_compact_response(raw: str, expected_count: int) -> dict[int, str]:
    """Parse [[N]] formatted response allowing multiline segments and [[N]]\\nText headers."""
    clean = _strip_code_fences(raw or "")
    if not clean or expected_count <= 0:
        return {}
    matches = _find_compact_markers(clean)
    parsed: dict[int, str] = {}
    for mi, m in enumerate(matches):
        idx = int(m.group(1))
        end_pos = matches[mi + 1].start() if mi + 1 < len(matches) else len(clean)
        val = clean[m.end() : end_pos].strip()
        if 0 <= idx < expected_count and val and idx not in parsed:
            parsed[idx] = val
    return parsed


def _finalize_compact_group(
    engine_name: str,
    group: list[str],
    parsed: dict[int, str],
    translate_compact_fn: Callable[[list[str]], list[str]],
    translate_single_fn: Callable[[str], str],
) -> list[str]:
    """Return full ordered translations from compact output, recovering missing or echoed-untranslated items."""
    if len(group) >= 2 and parsed:
        non_trivial = [
            i for i, src in enumerate(group)
            if len((src or "").strip()) > 20 and not is_ignorable_identical(src)
        ]
        echoed = [
            i for i in non_trivial
            if i in parsed and parsed[i].strip().lower() == group[i].strip().lower()
        ]
        if len(non_trivial) >= 2 and len(echoed) >= max(2, len(non_trivial) // 2):
            _log_event(
                f"[{engine_name}] Resposta devolvida no idioma original ({len(echoed)}/{len(group)} itens); recuperando..."
            )
            echoed_set = set(echoed)
            parsed = {k: v for k, v in parsed.items() if k not in echoed_set}

    missing = [i for i in range(len(group)) if not parsed.get(i)]
    if not missing:
        return [parsed[i] for i in range(len(group))]

    _log_event(
        f"[{engine_name}] Marcadores compactos incompletos ({len(group) - len(missing)}/{len(group)}); "
        f"recuperando {len(missing)} item(ns)..."
    )
    if len(group) == 1:
        return [translate_single_fn(group[0])]

    if len(parsed) >= max(2, len(group) // 2) and len(missing) < len(group):
        if len(missing) == 1:
            recovered = [translate_single_fn(group[missing[0]])]
        else:
            recovered = translate_compact_fn([group[i] for i in missing])
        merged = dict(parsed)
        for idx, val in zip(missing, recovered):
            merged[idx] = val
        return [merged[i] for i in range(len(group))]

    mid = len(group) // 2
    return translate_compact_fn(group[:mid]) + translate_compact_fn(group[mid:])


def fix_glued_punctuation(text: str) -> str:
    """Insert missing spaces after sentence punctuation (e.g. 'decisão.Os' -> 'decisão. Os')."""
    if not text:
        return text
    text = _GLUED_SENTENCE_RE.sub(r"\1 ", text)
    text = _GLUED_COMMA_RE.sub(r"\1 ", text)
    return text


def normalize_quotes_like_source(source: str, translated: str) -> str:
    """If the source uses typographic quotes, convert straight quotes in the translation to match."""
    if '"' not in translated:
        return translated
    if "“" in source or "”" in source:
        opening, closing = "“", "”"
    else:
        return translated
    out: list[str] = []
    for i, ch in enumerate(translated):
        if ch != '"':
            out.append(ch)
            continue
        prev = translated[i - 1] if i > 0 else ""
        is_open = prev == "" or prev.isspace() or prev in "([{—–-‘>"
        out.append(opening if is_open else closing)
    return "".join(out)


def _is_thinking_model(model_name: str) -> bool:
    low = (model_name or "").lower()
    return any(tok in low for tok in ("qwen3", "deepseek-r1", "qwq", "thinking"))


def _compose_system_prompt(
    source_lang: str,
    target_lang: str,
    glossary_obj: Glossary,
    raw_glossary: str,
    single: bool = False,
    batch_texts: Optional[list[str]] = None,
    compact: bool = False,
    batch_count: int = 0,
) -> str:
    src_desc = (
        "the source language detected automatically"
        if source_lang.lower() in ("auto", "detect", "automático")
        else source_lang
    )
    glossary_block = ""
    if batch_texts:
        rel = glossary_obj.relevant_for_batch(batch_texts)
        block = glossary_obj.to_prompt_block(rel)
        if block:
            glossary_block = f"\nGlossary / specific terminology rules (follow strictly):\n{block}\n"
    elif not glossary_obj.is_empty():
        block = glossary_obj.to_prompt_block()
        if block:
            glossary_block = f"\nGlossary / specific terminology rules (follow strictly):\n{block}\n"
    elif raw_glossary.strip():
        glossary_block = (
            "\nGlossary / specific terminology rules (follow strictly):\n"
            f"{raw_glossary.strip()}\n"
        )

    if single:
        return (
            f"You are an expert literary and technical book translator. "
            f"Translate the user's text from {src_desc} into {target_lang}. "
            f"Preserve tone, nuance, punctuation, and any inline XML/HTML placeholder tags "
            f"such as <t0>, </t0>, <br0/>, <em>, <strong> in their exact corresponding positions. "
            f"Do not explain, do not add notes, and do not wrap in markdown code blocks. "
            f"Return ONLY the translated text."
            f"{glossary_block}"
        )

    if compact:
        max_id = max(0, batch_count - 1)
        return (
            f"You are an expert literary and technical book translator. "
            f"Translate every numbered segment from {src_desc} into {target_lang}, maintaining natural flow, "
            f"literary quality, tone, and formatting.\n"
            f"Rules:\n"
            f"1. Output strictly one line per segment using compact marker format: [[N]] translated text\n"
            f"2. N runs from 0 to {max_id}. Keep exact ordering; do not skip, merge, or renumber markers.\n"
            f"3. Keep any inline tags like <t0>, </t0>, <br0/>, <em>, <strong> inside each segment "
            f"in their corresponding translated positions.\n"
            f"4. Output ONLY the [[N]] lines. No markdown fences, no commentary.\n"
            f"{glossary_block}"
        )

    return (
        f"You are an expert literary and technical book translator. "
        f"Translate every segment from {src_desc} into {target_lang}, maintaining natural flow, "
        f"literary quality, tone, and formatting.\n"
        f"Rules:\n"
        f"1. Keep EVERY <seg id=\"N\">...</seg> wrapper intact with its exact numeric id.\n"
        f"2. Keep any inline tags like <t0>, </t0>, <br0/>, <em>, <strong> inside each segment "
        f"in their corresponding translated positions without renaming or deleting them.\n"
        f"3. Output ONLY the translated <seg id=\"N\">...</seg> blocks. No markdown fences, no commentary.\n"
        f"{glossary_block}"
    )


def _format_context_block(translator: Any, first_item: str) -> str:
    if not getattr(translator, "use_context", True) or not hasattr(translator, "_current_core_to_first_idx"):
        return ""
    first_idx = getattr(translator, "_current_core_to_first_idx", {}).get(first_item)
    if first_idx is None or first_idx <= 0:
        return ""
    ordered = getattr(translator, "_current_ordered_texts", [])
    results = getattr(translator, "_current_results", [])
    res_lock = getattr(translator, "_results_lock", None)
    start = max(0, first_idx - 2)
    ctx_lines = []
    for k in range(start, first_idx):
        if k >= len(ordered):
            continue
        p_src = ordered[k].strip()
        if res_lock is not None:
            with res_lock:
                p_dst = results[k] if k < len(results) else None
        else:
            p_dst = results[k] if k < len(results) else None
        p_dst_str = p_dst.strip() if p_dst else "(ainda não traduzido)"
        ctx_lines.append(f"- Original: {p_src}\n  Tradução: {p_dst_str}")
    if not ctx_lines:
        return ""
    return (
        "[Contexto anterior imediato - NÃO traduzir, apenas referência de continuidade:]\n"
        + "\n".join(ctx_lines)
        + "\n\n[Segmentos a traduzir agora:]\n"
    )


def _format_qa_feedback_block(
    translator: Any,
    group: list[str],
    *,
    mode: str = "compact",
) -> str:
    """Build explicit QA correction instructions to append to system_prompt during surgical QA retries."""
    fb_map = getattr(translator, "_qa_feedback_map", None)
    if not fb_map or not group:
        return ""

    if mode == "single":
        info = fb_map.get(group[0])
        issues = (info or {}).get("issues") or []
        if not issues:
            return ""
        lines = [
            "[QA CORRECTION MODE — The previous translation FAILED automated quality checks. "
            "You MUST fix EVERY listed issue below while keeping natural literary translation "
            "and returning ONLY the corrected translated text:]",
            f"- Issues to fix: {'; '.join(issues)}",
        ]
        prev_dst = ((info or {}).get("previous_dst") or "").strip()
        if prev_dst:
            lines.append(f"- Previous rejected translation (do NOT repeat its errors): {prev_dst[:600]}")
        return "\n".join(lines)

    item_lines: list[str] = []
    for i, item in enumerate(group):
        info = fb_map.get(item)
        issues = (info or {}).get("issues") or []
        if not issues:
            continue
        label = f"[[{i}]]" if mode == "compact" else f'<seg id="{i}">'
        item_lines.append(f"- Segment {label}: {'; '.join(issues)}")

    if not item_lines:
        return ""

    return (
        "[QA CORRECTION MODE — You are retranslating segments that FAILED automated quality checks. "
        "For each listed segment below, you MUST fix ALL reported issues strictly "
        "(glossary terms, inline tags, completeness):]\n"
        + "\n".join(item_lines)
    )
