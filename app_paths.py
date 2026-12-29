"""Persistent user data directory resolution and legacy migration for TradutorNativo."""

from __future__ import annotations

import os
import shutil
import sys
import threading

_MIGRATED = False
_MIGRATION_LOCK = threading.Lock()

_LEGACY_FILES = (
    "cache.db",
    "cache.db-wal",
    "cache.db-shm",
    "providers.json",
    "settings.json",
    "translator.log",
)


def migrate_legacy_data(legacy_dir: str, target_dir: str) -> list[str]:
    """Copy persistent user files from a legacy folder into target_dir without overwriting."""
    if not legacy_dir or not os.path.isdir(legacy_dir):
        return []
    if os.path.abspath(legacy_dir) == os.path.abspath(target_dir):
        return []

    os.makedirs(target_dir, exist_ok=True)
    migrated: list[str] = []
    target_had_cache_db = os.path.exists(os.path.join(target_dir, "cache.db"))

    for fname in _LEGACY_FILES:
        if fname in ("cache.db-wal", "cache.db-shm") and target_had_cache_db:
            # Never pair a legacy WAL/SHM with a different existing cache.db.
            continue
        src = os.path.join(legacy_dir, fname)
        dst = os.path.join(target_dir, fname)
        try:
            if os.path.isfile(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
                migrated.append(fname)
        except Exception:
            pass

    src_gloss = os.path.join(legacy_dir, "glossaries")
    dst_gloss = os.path.join(target_dir, "glossaries")
    try:
        if os.path.isdir(src_gloss) and not os.path.exists(dst_gloss):
            shutil.copytree(src_gloss, dst_gloss)
            migrated.append("glossaries")
    except Exception:
        pass

    return migrated


def get_data_dir() -> str:
    """Return persistent directory for user databases, profiles, settings, and glossaries."""
    global _MIGRATED
    if getattr(sys, "frozen", False):
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
        data_dir = os.path.join(base, "TradutorNativo")
        os.makedirs(data_dir, exist_ok=True)
        with _MIGRATION_LOCK:
            if not _MIGRATED:
                migrate_legacy_data(os.path.dirname(sys.executable), data_dir)
                _MIGRATED = True
        return data_dir
    return os.path.dirname(os.path.abspath(__file__))


def get_cache_path() -> str:
    """Return full path to cache.db inside the persistent data directory."""
    return os.path.join(get_data_dir(), "cache.db")


def get_log_path() -> str:
    """Return full path to translator.log inside the persistent data directory."""
    return os.path.join(get_data_dir(), "translator.log")


def get_providers_path() -> str:
    """Return full path to providers.json inside the persistent data directory."""
    return os.path.join(get_data_dir(), "providers.json")


def get_settings_path() -> str:
    """Return full path to settings.json inside the persistent data directory."""
    return os.path.join(get_data_dir(), "settings.json")


def get_glossaries_dir() -> str:
    """Ensure and return the book glossaries directory inside the persistent data directory."""
    gloss_dir = os.path.join(get_data_dir(), "glossaries")
    os.makedirs(gloss_dir, exist_ok=True)
    return gloss_dir


def get_asset_path(rel_path: str) -> str:
    """Resolve an asset file path inside bundled PyInstaller resources or source assets/."""
    import sys

    clean_rel = rel_path.lstrip("/\\")
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        base_dir = sys._MEIPASS  # type: ignore[attr-defined]
    else:
        base_dir = os.path.dirname(os.path.abspath(__file__))

    if clean_rel.startswith(("assets/", "assets\\")):
        return os.path.join(base_dir, clean_rel)
    return os.path.join(base_dir, "assets", clean_rel)


def get_default_output_dir() -> str:
    """Ensure and return the default translated-books output directory."""
    import sys

    if getattr(sys, "frozen", False):
        docs_dir = os.path.join(os.path.expanduser("~"), "Documents")
        if os.path.isdir(docs_dir):
            out_dir = os.path.join(docs_dir, "TradutorNativo")
            os.makedirs(out_dir, exist_ok=True)
            return out_dir

    out_dir = os.path.join(get_data_dir(), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir
