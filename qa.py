"""Automated translation Quality Assurance (QA) validation module."""

from __future__ import annotations

from collections import Counter
import re
from typing import Optional

from engine.cache import (
    _HOMOGLYPH_MAP,
    _IGNORABLE_WATERMARK_RE,
    _normalize_homoglyphs,
    is_ignorable_identical as _is_ignorable_identical,
)
from glossary import Glossary
from translator_engine import fix_glued_punctuation


def _compile_term_pattern(term: str, *, ignore_case: bool = True) -> re.Pattern:
    """Compile a word-boundary-safe pattern consistent with Glossary._get_compiled_entries."""
    src = term.strip()
    pattern = r"(?i)" if ignore_case else ""
    if re.match(r"^\w", src):
        pattern += r"\b"
    pattern += re.escape(src)
    if re.search(r"\w$", src):
        pattern += r"\b"
    return re.compile(pattern)


def check_segment(
    src: str,
    dst: str,
    glossary: Optional[Glossary] = None,
) -> list[str]:
    """Check a single translated segment against QA heuristics.

    Returns a list of detected issue messages (empty if compliant).
    """
    issues: list[str] = []

    src_strip = src.strip()
    dst_strip = dst.strip()

    # 1. Empty translation
    if not dst_strip and src_strip:
        issues.append("Tradução vazia.")
        return issues

    # 2. Identical to original (for non-trivial text, excluding onomatopoeia/watermarks)
    if (
        len(src_strip) > 15
        and src_strip.lower() == dst_strip.lower()
        and not _is_ignorable_identical(src_strip)
    ):
        issues.append("Texto traduzido idêntico ao original em inglês.")

    # 3. Mismatched tag counts (<tN>, </tN>, <brN/>)
    src_t_open = Counter(re.findall(r"<t\d+>", src))
    dst_t_open = Counter(re.findall(r"<t\d+>", dst))
    src_t_close = Counter(re.findall(r"</t\d+>", src))
    dst_t_close = Counter(re.findall(r"</t\d+>", dst))
    if src_t_open != dst_t_open or src_t_close != dst_t_close:
        issues.append(
            f"Tags de formatação divergentes: origem={sorted(src_t_open.items())}/{sorted(src_t_close.items())} "
            f"vs destino={sorted(dst_t_open.items())}/{sorted(dst_t_close.items())}"
        )

    src_br = Counter(re.findall(r"<br\d*/>", src))
    dst_br = Counter(re.findall(r"<br\d*/>", dst))
    if src_br != dst_br:
        issues.append(f"Quebras de linha <br/> divergentes: origem={sorted(src_br.items())} vs destino={sorted(dst_br.items())}")

    # 4. Glued punctuation check
    fixed_punct = fix_glued_punctuation(dst)
    if fixed_punct != dst:
        issues.append("Pontuação colada detectada (falta de espaço pós-pontuação).")

    # 5. Length ratio anomaly [0.4, 2.5] (only for paragraphs >= 30 chars)
    if len(src_strip) >= 30:
        ratio = len(dst_strip) / max(1, len(src_strip))
        if ratio < 0.4:
            issues.append(f"Tradução suspeitamente curta (razão {ratio:.2f} < 0.40).")
        elif ratio > 2.5:
            issues.append(f"Tradução suspeitamente longa (razão {ratio:.2f} > 2.50).")

    # 6. Glossary compliance ('keep' preserved and 'translate' not left verbatim)
    if glossary and not glossary.is_empty():
        relevant = glossary.relevant_for(src)
        covered_spans: list[tuple[int, int]] = []

        def _is_covered(start: int, end: int) -> bool:
            return any(cs <= start and end <= ce for cs, ce in covered_spans)

        for entry in relevant:
            src_pat = _compile_term_pattern(entry.source, ignore_case=True)
            matches = list(src_pat.finditer(src))
            uncovered = [m for m in matches if not _is_covered(m.start(), m.end())]
            if not uncovered:
                continue

            if entry.strategy == "keep":
                if any(ch.isupper() for ch in entry.source):
                    active = [m for m in uncovered if any(ch.isupper() for ch in m.group(0))]
                    if not active:
                        continue
                else:
                    active = uncovered
                covered_spans.extend((m.start(), m.end()) for m in active)
                if not src_pat.search(dst):
                    issues.append(f"Termo protegido ausente na tradução: '{entry.source}'.")
            elif (
                entry.strategy == "translate"
                and len(entry.source) >= 4
                and entry.target
                and entry.source.lower() != entry.target.lower()
            ):
                covered_spans.extend((m.start(), m.end()) for m in uncovered)
                tgt_pat = _compile_term_pattern(entry.target, ignore_case=True)
                if src_pat.search(dst) and not tgt_pat.search(dst):
                    issues.append(
                        f"Termo do glossário não traduzido: '{entry.source}' (esperado: '{entry.target}')."
                    )

    return issues


def run_qa_batch(
    segments: list[tuple[str, str, str]],  # (cache_key, src, dst)
    glossary: Optional[Glossary] = None,
) -> dict:
    """Run QA over a collection of segments, aggregating statistics and problem keys."""
    problematic: list[dict] = []
    issue_counts: dict[str, int] = {}

    for key, src, dst in segments:
        issues = check_segment(src, dst, glossary)
        if issues:
            problematic.append({
                "cache_key": key,
                "src": src,
                "dst": dst,
                "issues": issues,
            })
            for iss in issues:
                base_iss = iss.split(":")[0]
                issue_counts[base_iss] = issue_counts.get(base_iss, 0) + 1

    return {
        "total_checked": len(segments),
        "total_problematic": len(problematic),
        "problematic": problematic,
        "issue_counts": issue_counts,
    }
