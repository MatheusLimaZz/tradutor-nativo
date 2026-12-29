"""SQLite translation cache, cancellation exception, and rotating event logger."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import sys
import threading
import time
from typing import Callable, Optional
import unicodedata

from app_paths import get_cache_path, get_log_path

DEFAULT_CACHE_PATH = get_cache_path()
DEFAULT_LOG_PATH = get_log_path()
MAX_LOG_BYTES = 5 * 1024 * 1024
_LOG_LOCK = threading.Lock()
_LOG_LISTENERS: list[Callable[[str], None]] = []


def register_log_listener(cb: Callable[[str], None]) -> None:
    with _LOG_LOCK:
        if cb not in _LOG_LISTENERS:
            _LOG_LISTENERS.append(cb)


def unregister_log_listener(cb: Callable[[str], None]) -> None:
    with _LOG_LOCK:
        if cb in _LOG_LISTENERS:
            _LOG_LISTENERS.remove(cb)


def _log_event(message: str) -> None:
    """Append a timestamped diagnostic message to translator.log (with rotation) and notify listeners."""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    facade = sys.modules.get("translator_engine")
    log_path = getattr(facade, "DEFAULT_LOG_PATH", DEFAULT_LOG_PATH) if facade is not None else DEFAULT_LOG_PATH
    max_bytes = getattr(facade, "MAX_LOG_BYTES", MAX_LOG_BYTES) if facade is not None else MAX_LOG_BYTES
    try:
        with _LOG_LOCK:
            try:
                if os.path.exists(log_path) and os.path.getsize(log_path) >= max_bytes:
                    os.replace(log_path, f"{log_path}.1")
            except Exception:
                pass
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"[{ts}] {message}\n")
            listeners = list(_LOG_LISTENERS)
    except Exception:
        listeners = []

    for listener in listeners:
        try:
            listener(message)
        except Exception:
            pass


_IGNORABLE_WATERMARK_RE = re.compile(
    r"(freewe[bɓ]novel|novelfull|webnovel|readlightnovel|wuxiaworld)",
    re.IGNORECASE,
)

_HOMOGLYPH_MAP = str.maketrans({
    "ƒ": "f", "ſ": "f",
    "г": "r", "ɾ": "r", "ŕ": "r", "ř": "r", "ʀ": "r",
    "ē": "e", "ё": "e", "е": "e", "ℯ": "e", "є": "e", "э": "e",
    "ɓ": "b", "Ь": "b", "ь": "b", "в": "b",
    "૦": "o", "σ": "o", "ѳ": "o", "ο": "o", "о": "o", "0": "o", "ø": "o",
    "ѵ": "v", "ν": "v",
    "ɭ": "l", "1": "l", "ı": "i", "і": "i", "ι": "i",
    "๓": "m", "м": "m",
    "α": "a", "а": "a",
    "с": "c", "ϲ": "c",
    "η": "n", "п": "n", "и": "n",
    "τ": "t", "т": "t",
    "ω": "w", "ш": "w",
})

_FOREIGN_PROPER_PARTICLES = frozenset({
    "de", "da", "do", "dos", "das", "del", "della", "di",
    "du", "des", "la", "le", "les", "l", "d", "et", "en",
    "au", "aux", "sur", "sous", "von", "van", "der", "den",
})


def _normalize_homoglyphs(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower().translate(_HOMOGLYPH_MAP)


def is_ignorable_identical(text: str) -> bool:
    """Return True for onomatopoeia repetitions, pirate-site watermarks, or foreign proper-noun addresses."""
    clean = (text or "").strip()
    if not clean:
        return True
    if (
        _IGNORABLE_WATERMARK_RE.search(clean)
        or _IGNORABLE_WATERMARK_RE.search(_normalize_homoglyphs(clean))
        or any(0x1D400 <= ord(ch) <= 0x1D7FF for ch in clean)
    ):
        return True
    words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", clean)
    if len(clean) <= 45 and words and len({w.lower() for w in words}) <= 2:
        return True
    if len(clean) <= 90 and 2 <= len(words) <= 10:
        has_foreign_particle = any(w.lower() in _FOREIGN_PROPER_PARTICLES for w in words)
        all_proper_or_particle = all(
            w[0].isupper() or w.lower() in _FOREIGN_PROPER_PARTICLES for w in words
        )
        cap_count = sum(1 for w in words if w[0].isupper())
        if has_foreign_particle and all_proper_or_particle and cap_count * 2 >= len(words):
            return True
    return False


def _should_cache(core: str, translated_core: str) -> bool:
    """Avoid caching untranslated fallback strings after network errors/429s."""
    src = (core or "").strip()
    dst = (translated_core or "").strip()
    if not dst:
        return False
    if dst != src:
        return True
    # Short proper nouns, titles, sound effects, watermarks, and foreign addresses are legitimately identical.
    return (
        len(src) <= 15
        or (len(src) <= 30 and len(src.split()) <= 3)
        or is_ignorable_identical(src)
    )


class TranslationCancelled(Exception):
    """Raised when a translation job is cancelled by the user."""


class TranslationCache:
    """Thread-safe SQLite cache for translated segments."""

    def __init__(self, db_path: str = DEFAULT_CACHE_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA cache_size=-32000")
            self._conn.execute("PRAGMA temp_store=MEMORY")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS translations (
                    cache_key TEXT PRIMARY KEY,
                    source_text TEXT NOT NULL,
                    translated_text TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            cur = self._conn.execute("PRAGMA table_info(translations)")
            cols = [r[1] for r in cur.fetchall()]
            if "manual" not in cols:
                self._conn.execute("ALTER TABLE translations ADD COLUMN manual INTEGER DEFAULT 0")
            self._conn.commit()

    @staticmethod
    def make_key(
        engine: str,
        model: str,
        source_lang: str,
        target_lang: str,
        glossary: str,
        text: str,
    ) -> str:
        payload = f"{engine}|{model}|{source_lang}|{target_lang}|{glossary.strip()}|{text}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, cache_key: str) -> Optional[str]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT translated_text FROM translations WHERE cache_key = ?",
                (cache_key,),
            )
            row = cur.fetchone()
            return row[0] if row else None

    def get_many(self, cache_keys: list[str]) -> dict[str, str]:
        if not cache_keys:
            return {}
        unique_keys = list(dict.fromkeys(cache_keys))
        found: dict[str, str] = {}
        with self._lock:
            for i in range(0, len(unique_keys), 900):
                chunk = unique_keys[i : i + 900]
                placeholders = ",".join("?" for _ in chunk)
                cur = self._conn.execute(
                    f"SELECT cache_key, translated_text FROM translations WHERE cache_key IN ({placeholders})",
                    chunk,
                )
                for k, v in cur.fetchall():
                    found[k] = v
        return found

    def get_manual_keys(self, cache_keys: list[str]) -> set[str]:
        """Return subset of cache_keys that have been manually edited or approved (manual = 1)."""
        if not cache_keys:
            return set()
        unique_keys = list(dict.fromkeys(k for k in cache_keys if k))
        manual: set[str] = set()
        with self._lock:
            for i in range(0, len(unique_keys), 900):
                chunk = unique_keys[i : i + 900]
                placeholders = ",".join("?" for _ in chunk)
                cur = self._conn.execute(
                    f"SELECT cache_key FROM translations WHERE cache_key IN ({placeholders}) AND manual = 1",
                    chunk,
                )
                for row in cur.fetchall():
                    manual.add(row[0])
        return manual

    def set(self, cache_key: str, source_text: str, translated_text: str, manual: int = 0) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO translations (cache_key, source_text, translated_text, manual)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    translated_text = excluded.translated_text,
                    manual = excluded.manual
                WHERE translations.manual = 0 OR excluded.manual = 1
                """,
                (cache_key, source_text, translated_text, manual),
            )
            self._conn.commit()

    def set_many(self, rows: list[tuple[str, str, str]]) -> None:
        if not rows:
            return
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO translations (cache_key, source_text, translated_text, manual)
                VALUES (?, ?, ?, 0)
                ON CONFLICT(cache_key) DO UPDATE SET
                    translated_text = excluded.translated_text
                WHERE translations.manual = 0
                """,
                rows,
            )
            self._conn.commit()

    def delete(self, cache_key: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM translations WHERE cache_key = ?", (cache_key,))
            self._conn.commit()

    def delete_many(self, cache_keys: list[str], preserve_manual: bool = True) -> None:
        if not cache_keys:
            return
        sql_suffix = " AND manual = 0" if preserve_manual else ""
        with self._lock:
            for i in range(0, len(cache_keys), 900):
                chunk = cache_keys[i : i + 900]
                placeholders = ",".join("?" for _ in chunk)
                self._conn.execute(
                    f"DELETE FROM translations WHERE cache_key IN ({placeholders}){sql_suffix}",
                    chunk,
                )
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            cur = self._conn.execute("SELECT COUNT(*) FROM translations")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM translations")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
