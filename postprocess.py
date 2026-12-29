"""Editorial PT-BR post-processing rules (dialogue dashes, typography, spacing)."""

from __future__ import annotations

import re


def normalize_ellipsis(text: str) -> str:
    """Convert three dots '...' to typographic ellipsis '…' without altering longer dot runs."""
    if "..." not in text:
        return text
    # Replace exactly 3 dots not preceded or followed by another dot
    return re.sub(r"(?<!\.)\.\.\.(?!\.)", "…", text)


def normalize_spaces(text: str) -> str:
    """Normalize repeated whitespace and remove unwanted spaces before punctuation."""
    if not text:
        return text
    # Multiple spaces to single space
    text = re.sub(r"[ \t]{2,}", " ", text)
    # Space before punctuation: 'palavra , teste' -> 'palavra, teste'
    text = re.sub(r"\s+([,.;:!?…\)])", r"\1", text)
    # Space after opening bracket/quote: '( texto' -> '(texto'
    text = re.sub(r"([\(\[\{“])\s+", r"\1", text)
    return text


def quotes_to_em_dash(paragraph: str) -> str:
    """Convert opening dialogue quotes to Brazilian editorial em-dash ('—').

    Strict editorial safety rules:
    - ONLY applied when the paragraph starts with an opening quote ('“' or '"').
    - If total quote count is odd or contains placeholders like <tN>, do not alter.
    - If quotes appear only internally as citations within narration, do not alter.
    """
    if not paragraph:
        return paragraph

    stripped = paragraph.lstrip()
    lead_ws = paragraph[: len(paragraph) - len(stripped)]

    if not (stripped.startswith("“") or stripped.startswith('"')):
        return paragraph

    # Safety: check balanced quotes
    total_quotes = stripped.count('"') + stripped.count("“") + stripped.count("”")
    if total_quotes % 2 != 0:
        return paragraph

    # Safety: avoid modifying if inline tags are inside quotes
    if re.search(r"[\"“”][^\"“”]*<t\d+>[^\"“”]*[\"“”]", stripped):
        return paragraph

    # Regex matching pairs of quotes:
    # 1. Opening dialogue: starts at beginning
    # Examples:
    # “Fala.” -> — Fala.
    # “Fala,” disse ele. -> — Fala — disse ele.
    # “Fala,” disse ele. “Mais fala.” -> — Fala — disse ele. — Mais fala.
    # “Fala?” perguntou ela. -> — Fala? — perguntou ela.
    # Transform:
    # Opening quote at start -> "— "
    # Closing quote followed by speech tag (e.g. , disse / . disse / ? disse / ! disse) -> " — "
    # Closing quote at end of paragraph -> "" (dropped)
    # Intermediate opening quote -> " — "

    text = stripped
    # Standardize opening and closing quotes first
    # Replace initial quote with '— '
    text = re.sub(r'^[“"]\s*', "— ", text)

    # Next, handle closing quote followed by speech verbs/narration
    # E.g. 'fala,” disse' -> 'fala — disse'
    # 'fala.” disse' -> 'fala — disse'
    # 'fala?” perguntou' -> 'fala? — perguntou'
    # 'fala!” exclamou' -> 'fala! — exclamou'
    # Comma before closing quote (lowercase or uppercase proper name): 'fala,” disse' / 'fala,” Lumian'
    text = re.sub(r'[,][”"]\s*(?=[A-Za-zÀ-ÖØ-öø-ÿ])', " — ", text)
    # Terminal punctuation before closing quote followed by comma (PT-BR): 'fala?”, Franca' / 'fala?”, perguntou'
    text = re.sub(r'([.!?…])[”"]\s*,\s*(?=[A-Za-zÀ-ÖØ-öø-ÿ])', r"\1 — ", text)
    # Closing quote followed by comma without terminal punctuation (PT-BR): 'fala”, disse' / 'fala”, Lumian'
    text = re.sub(r'(?<![.!?…])[”"]\s*,\s*(?=[A-Za-zÀ-ÖØ-öø-ÿ])', " — ", text)
    # Terminal punctuation before closing quote followed by lowercase verb: 'fala?” perguntou'
    text = re.sub(r'([.!?…])[”"]\s*(?=[a-zà-öø-ÿ])', r"\1 — ", text)

    # Subsequent dialogue in the same paragraph: 'disse ele. “Mais fala.”' -> 'disse ele. — Mais fala.'
    text = re.sub(r'\.\s*[“"]\s*', ". — ", text)
    text = re.sub(r'—\s*disse\s+([^“"]*?)\.\s*[“"]\s*', r"— disse \1. — ", text)

    # Any remaining closing quote followed by uppercase (new sentence narration) -> drop quote
    text = re.sub(r'([.!?…])[”"]\s+(?=[A-ZÀ-ÖØ-Þ])', r"\1 ", text)

    # Trailing quote at end of paragraph -> drop
    text = re.sub(r'[”"]\s*$', "", text)

    # Clean any accidental double em-dash or malformed spacing
    text = re.sub(r"\s*—\s*", " — ", text)
    if text.startswith(" — "):
        text = "— " + text[3:]

    return lead_ws + text


def apply_editorial_postprocess(text: str, enable_dialogue_dash: bool = True) -> str:
    """Apply complete editorial pipeline for PT-BR text, preserving outer whitespace."""
    if not text:
        return text
    stripped = text.strip()
    if not stripped:
        return text
    lead = text[: len(text) - len(text.lstrip())]
    trail = text[len(text.rstrip()) :]

    res = normalize_ellipsis(stripped)
    res = normalize_spaces(res)
    if enable_dialogue_dash:
        res = quotes_to_em_dash(res)
    return f"{lead}{res}{trail}"
