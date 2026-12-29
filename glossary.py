"""Structured glossary representation, persistence, and segment-relevance matching."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
import re
from typing import Any, Optional


@dataclass
class GlossaryEntry:
    source: str
    target: str
    strategy: str = "translate"  # "keep" | "translate" | "adapt" | "auto"
    category: str = ""           # "person" | "place" | "technique" | "idiom" | ""
    gender: str = ""             # "m" | "f" | ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GlossaryEntry":
        return cls(
            source=data.get("source", "").strip(),
            target=data.get("target", "").strip(),
            strategy=data.get("strategy", "translate").strip().lower() or "translate",
            category=data.get("category", "").strip().lower(),
            gender=data.get("gender", "").strip().lower(),
            note=data.get("note", "").strip(),
        )


@dataclass
class Glossary:
    entries: list[GlossaryEntry] = field(default_factory=list)
    global_rules: list[str] = field(default_factory=list)
    _compiled_sig: Any = field(default=None, init=False, repr=False, compare=False)
    _compiled_entries: list[tuple[str, Optional[re.Pattern], GlossaryEntry]] = field(
        default_factory=list, init=False, repr=False, compare=False
    )
    _rules_sig: Any = field(default=None, init=False, repr=False, compare=False)
    _rules_fp_part: str = field(default="", init=False, repr=False, compare=False)

    def is_empty(self) -> bool:
        return not self.entries and not self.global_rules

    def _get_compiled_entries(self) -> list[tuple[str, Optional[re.Pattern], GlossaryEntry]]:
        """Compile and cache case-insensitive word-boundary patterns sorted by longest source first."""
        sig = tuple(e.source for e in self.entries)
        if self._compiled_sig == sig:
            return self._compiled_entries

        compiled: list[tuple[str, Optional[re.Pattern], GlossaryEntry]] = []
        sorted_entries = sorted(self.entries, key=lambda e: len(e.source), reverse=True)
        for entry in sorted_entries:
            src = entry.source.strip()
            if not src:
                continue
            pattern = r"(?i)"
            if re.match(r"^\w", src):
                pattern += r"\b"
            pattern += re.escape(src)
            if re.search(r"\w$", src):
                pattern += r"\b"
            try:
                cre: Optional[re.Pattern] = re.compile(pattern)
            except re.error:
                cre = None
            compiled.append((src.lower(), cre, entry))

        self._compiled_entries = compiled
        self._compiled_sig = sig
        return compiled

    def relevant_for(self, text: str) -> list[GlossaryEntry]:
        """Return entries that appear in the given text, sorted by longest term first."""
        if not text or not self.entries:
            return []
        text_low = text.lower()
        matched: list[GlossaryEntry] = []
        for src_low, cre, entry in self._get_compiled_entries():
            if src_low not in text_low:
                continue
            if cre is None or cre.search(text):
                matched.append(entry)
        return matched

    def relevant_for_batch(self, texts: list[str]) -> list[GlossaryEntry]:
        """Return unique entries that appear in any of the given texts in a single pass."""
        if not texts or not self.entries:
            return []
        joined = "\n".join(t for t in texts if t)
        if not joined:
            return []
        joined_low = joined.lower()
        seen_sources: set[str] = set()
        unique_matches: list[GlossaryEntry] = []
        for src_low, cre, entry in self._get_compiled_entries():
            if src_low in seen_sources or src_low not in joined_low:
                continue
            if cre is None or cre.search(joined):
                seen_sources.add(src_low)
                unique_matches.append(entry)
        return unique_matches

    def _get_rules_fp_part(self) -> str:
        if not self.global_rules:
            return ""
        sig = tuple(self.global_rules)
        if self._rules_sig != sig:
            clean_rules = sorted(r.strip() for r in self.global_rules if r.strip())
            self._rules_fp_part = ("RULES:" + ";".join(clean_rules)) if clean_rules else ""
            self._rules_sig = sig
        return self._rules_fp_part

    def fingerprint_for(self, text: str) -> str:
        """Stable hash of global rules and entries relevant to this text."""
        relevant = self.relevant_for(text)
        if not relevant and not self.global_rules:
            return ""

        parts: list[str] = []
        rules_part = self._get_rules_fp_part()
        if rules_part:
            parts.append(rules_part)

        if relevant:
            sorted_terms = sorted(
                (f"{e.source.lower()}={e.target.lower()}:{e.strategy}:{e.gender}" for e in relevant)
            )
            parts.append("TERMS:" + ";".join(sorted_terms))

        payload = "|".join(parts)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_prompt_block(self, entries: Optional[list[GlossaryEntry]] = None) -> str:
        """Generate formatted prompt text for LLM system prompt."""
        active_entries = entries if entries is not None else self.entries
        if not active_entries and not self.global_rules:
            return ""

        lines: list[str] = []
        if self.global_rules:
            lines.append("Translation Rules:")
            for r in self.global_rules:
                if r.strip():
                    lines.append(f"- {r.strip()}")

        if active_entries:
            lines.append("Glossary / Specific Terminology:")
            for e in active_entries:
                if e.strategy == "keep":
                    lines.append(f"- Keep original: '{e.source}'")
                elif e.strategy == "adapt":
                    note = f" ({e.note})" if e.note else ""
                    lines.append(f"- Adapt idiom: '{e.source}' -> '{e.target}'{note}")
                else:
                    gender_str = f" [gender: {e.gender}]" if e.gender else ""
                    note = f" ({e.note})" if e.note else ""
                    lines.append(f"- '{e.source}' -> '{e.target}'{gender_str}{note}")

        return "\n".join(lines)

    @classmethod
    def from_text(cls, raw: str) -> "Glossary":
        """Backward-compatible alias for parse_text."""
        return cls.parse_text(raw)

    @classmethod
    def parse_text(cls, raw: str) -> "Glossary":
        """Parse raw text (compatible with legacy multiline text input)."""
        if not raw:
            return cls()

        entries: list[GlossaryEntry] = []
        global_rules: list[str] = []

        delimiter_re = re.compile(r"\s*(?:=|->|→|:)\s*")

        for line in raw.splitlines():
            sline = line.strip()
            if not sline or sline.startswith("#"):
                continue

            parts = delimiter_re.split(sline, maxsplit=1)
            if len(parts) == 2 and parts[0] and parts[1]:
                src = parts[0].strip()
                tgt = parts[1].strip()
                low_tgt = tgt.lower()

                if low_tgt in ("(manter)", "[manter]", "manter", "(keep)", "[keep]", "keep") or low_tgt == src.lower():
                    entries.append(GlossaryEntry(source=src, target=src, strategy="keep"))
                else:
                    entries.append(GlossaryEntry(source=src, target=tgt, strategy="translate"))
            else:
                global_rules.append(sline)

        return cls(entries=entries, global_rules=global_rules)

    def to_text(self) -> str:
        """Serialize back to human-readable text."""
        lines: list[str] = []
        for r in self.global_rules:
            lines.append(r)
        for e in self.entries:
            if e.strategy == "keep":
                lines.append(f"{e.source} = (manter)")
            else:
                lines.append(f"{e.source} = {e.target}")
        return "\n".join(lines)

    def to_json(self, indent: int = 2) -> str:
        data = {
            "entries": [e.to_dict() for e in self.entries],
            "global_rules": self.global_rules,
        }
        return json.dumps(data, ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, json_str_or_dict: str | dict[str, Any]) -> "Glossary":
        if isinstance(json_str_or_dict, str):
            data = json.loads(json_str_or_dict)
        else:
            data = json_str_or_dict

        entries = [GlossaryEntry.from_dict(d) for d in data.get("entries", [])]
        global_rules = [str(r) for r in data.get("global_rules", [])]
        return cls(entries=entries, global_rules=global_rules)

    def merge(self, other: "Glossary", overwrite: bool = False) -> None:
        """Merge another glossary into self, optionally overwriting matching source terms."""
        existing_sources = {e.source.lower(): i for i, e in enumerate(self.entries)}
        for entry in other.entries:
            key = entry.source.lower()
            if key in existing_sources:
                if overwrite:
                    self.entries[existing_sources[key]] = entry
            else:
                self.entries.append(entry)
                existing_sources[key] = len(self.entries) - 1

        for rule in other.global_rules:
            if rule not in self.global_rules:
                self.global_rules.append(rule)


def get_book_glossary_path(book_hash: str) -> str:
    from app_paths import get_glossaries_dir
    gloss_dir = get_glossaries_dir()
    return os.path.join(gloss_dir, f"{book_hash}.json")


def load_book_glossary(book_hash: str) -> Glossary:
    path = get_book_glossary_path(book_hash)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return Glossary.from_json(f.read())
        except Exception:
            pass
    return Glossary()


def save_book_glossary(book_hash: str, glossary: Glossary) -> None:
    path = get_book_glossary_path(book_hash)
    with open(path, "w", encoding="utf-8") as f:
        f.write(glossary.to_json())
