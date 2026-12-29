"""SQLite persistent job and chapter/segment tracking for book translations."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
from typing import Any, Optional


def compute_file_hash(file_path: str) -> str:
    """Compute sha256 of file in 1MB chunks."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


class JobStore:
    """Thread-safe SQLite store for tracking translation jobs, chapters, and segments."""

    def __init__(self, db_path: str) -> None:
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
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    book_hash TEXT,
                    input_path TEXT,
                    output_path TEXT,
                    engine TEXT,
                    model TEXT,
                    src_lang TEXT,
                    tgt_lang TEXT,
                    total_chapters INTEGER,
                    status TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS job_chapters (
                    job_id TEXT,
                    chapter INTEGER,
                    title TEXT,
                    kind TEXT,
                    total_segments INTEGER,
                    done_segments INTEGER,
                    status TEXT,
                    section_type TEXT DEFAULT '',
                    PRIMARY KEY (job_id, chapter)
                )
                """
            )
            cur = self._conn.execute("PRAGMA table_info(job_chapters)")
            ch_cols = [r[1] for r in cur.fetchall()]
            if "section_type" not in ch_cols:
                self._conn.execute(
                    "ALTER TABLE job_chapters ADD COLUMN section_type TEXT DEFAULT ''"
                )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS job_segments (
                    job_id TEXT,
                    chapter INTEGER,
                    idx INTEGER,
                    source_text TEXT,
                    cache_key TEXT,
                    PRIMARY KEY (job_id, chapter, idx)
                )
                """
            )
            self._conn.commit()

    def make_job_id(
        self,
        book_hash: str,
        engine: str,
        model: str,
        src_lang: str,
        tgt_lang: str,
    ) -> str:
        payload = f"{book_hash}|{engine}|{model}|{src_lang}|{tgt_lang}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def create_or_resume_job(
        self,
        book_hash: str,
        input_path: str,
        output_path: str,
        engine: str,
        model: str,
        src_lang: str,
        tgt_lang: str,
        total_chapters: int,
    ) -> str:
        job_id = self.make_job_id(book_hash, engine, model, src_lang, tgt_lang)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (job_id, book_hash, input_path, output_path, engine, model, src_lang, tgt_lang, total_chapters, status, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', CURRENT_TIMESTAMP)
                ON CONFLICT(job_id) DO UPDATE SET
                    input_path = excluded.input_path,
                    output_path = excluded.output_path,
                    total_chapters = excluded.total_chapters,
                    status = 'running',
                    updated_at = CURRENT_TIMESTAMP
                """,
                (job_id, book_hash, input_path, output_path, engine, model, src_lang, tgt_lang, total_chapters),
            )
            self._conn.commit()
        return job_id

    @staticmethod
    def _resolve_chapter_status(
        current_status: str,
        existing_keys: list[str],
        new_keys: list[str],
    ) -> str:
        """Reset 'done' chapters to 'queued' when cache keys changed (e.g., glossary edits)."""
        if current_status == "done" and existing_keys and existing_keys != new_keys:
            return "queued"
        return current_status

    def init_unit(
        self,
        job_id: str,
        chapter_idx: int,
        title: str,
        kind: str,
        texts: list[str],
        cache_keys: list[str],
        section_type: str = "",
    ) -> None:
        """Initialize or update a chapter unit and its segments."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT status FROM job_chapters WHERE job_id = ? AND chapter = ?",
                (job_id, chapter_idx),
            )
            row = cur.fetchone()
            raw_status = row[0] if row else "queued"
            old_keys = [
                r[0]
                for r in self._conn.execute(
                    "SELECT cache_key FROM job_segments WHERE job_id = ? AND chapter = ? ORDER BY idx",
                    (job_id, chapter_idx),
                ).fetchall()
            ]
            current_status = self._resolve_chapter_status(raw_status, old_keys, list(cache_keys))
            total = len(texts)

            self._conn.execute(
                """
                INSERT OR REPLACE INTO job_chapters (job_id, chapter, title, kind, total_segments, done_segments, status, section_type)
                VALUES (?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (job_id, chapter_idx, title, kind, total, current_status, section_type or ""),
            )

            segment_rows = [
                (job_id, chapter_idx, idx, txt, ckey)
                for idx, (txt, ckey) in enumerate(zip(texts, cache_keys))
            ]
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO job_segments (job_id, chapter, idx, source_text, cache_key)
                VALUES (?, ?, ?, ?, ?)
                """,
                segment_rows,
            )
            self._conn.commit()

    def init_units_batch(
        self,
        job_id: str,
        unit_records: list[tuple[Any, ...]],
    ) -> None:
        """Initialize or update all chapter units and their segments in one SQLite transaction."""
        if not unit_records:
            return
        with self._lock:
            existing_rows = self._conn.execute(
                "SELECT chapter, status FROM job_chapters WHERE job_id = ?",
                (job_id,),
            ).fetchall()
            status_by_chapter = {int(r[0]): r[1] for r in existing_rows}

            old_keys_by_chapter: dict[int, list[str]] = {}
            for ch, ckey in self._conn.execute(
                "SELECT chapter, cache_key FROM job_segments WHERE job_id = ? ORDER BY chapter, idx",
                (job_id,),
            ).fetchall():
                old_keys_by_chapter.setdefault(int(ch), []).append(ckey)

            chapter_rows = []
            segment_rows = []
            for rec in unit_records:
                chapter_idx, title, kind, texts, cache_keys = rec[:5]
                section_type = rec[5] if len(rec) > 5 else ""
                raw_status = status_by_chapter.get(chapter_idx, "queued")
                current_status = self._resolve_chapter_status(
                    raw_status,
                    old_keys_by_chapter.get(chapter_idx, []),
                    list(cache_keys),
                )
                chapter_rows.append(
                    (job_id, chapter_idx, title, kind, len(texts), 0, current_status, section_type or "")
                )
                for idx, (txt, ckey) in enumerate(zip(texts, cache_keys)):
                    segment_rows.append((job_id, chapter_idx, idx, txt, ckey))

            self._conn.executemany(
                """
                INSERT OR REPLACE INTO job_chapters (job_id, chapter, title, kind, total_segments, done_segments, status, section_type)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                chapter_rows,
            )
            if segment_rows:
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO job_segments (job_id, chapter, idx, source_text, cache_key)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    segment_rows,
                )
            self._conn.commit()

    def set_chapter_status(
        self,
        job_id: str,
        chapter_idx: int,
        status: str,
        done_segments: Optional[int] = None,
    ) -> None:
        with self._lock:
            if done_segments is not None:
                self._conn.execute(
                    """
                    UPDATE job_chapters
                    SET status = ?, done_segments = ?
                    WHERE job_id = ? AND chapter = ?
                    """,
                    (status, done_segments, job_id, chapter_idx),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE job_chapters
                    SET status = ?
                    WHERE job_id = ? AND chapter = ?
                    """,
                    (status, job_id, chapter_idx),
                )
            self._conn.commit()

    def set_chapters_status_batch(
        self,
        job_id: str,
        updates: list[tuple[int, str, Optional[int]]],
    ) -> None:
        """Update multiple chapter statuses in a single SQLite transaction."""
        if not updates:
            return
        with self._lock:
            with_done = [(st, ds, job_id, ch) for ch, st, ds in updates if ds is not None]
            without_done = [(st, job_id, ch) for ch, st, ds in updates if ds is None]
            if with_done:
                self._conn.executemany(
                    """
                    UPDATE job_chapters
                    SET status = ?, done_segments = ?
                    WHERE job_id = ? AND chapter = ?
                    """,
                    with_done,
                )
            if without_done:
                self._conn.executemany(
                    """
                    UPDATE job_chapters
                    SET status = ?
                    WHERE job_id = ? AND chapter = ?
                    """,
                    without_done,
                )
            self._conn.commit()

    def set_job_status(self, job_id: str, status: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE jobs
                SET status = ?, updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ?
                """,
                (status, job_id),
            )
            self._conn.commit()

    def get_latest_job(self, book_hash: str) -> Optional[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT job_id, book_hash, input_path, output_path, engine, model, src_lang, tgt_lang, total_chapters, status, updated_at
                FROM jobs
                WHERE book_hash = ?
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (book_hash,),
            )
            row = cur.fetchone()
            if row:
                cols = [
                    "job_id", "book_hash", "input_path", "output_path",
                    "engine", "model", "src_lang", "tgt_lang",
                    "total_chapters", "status", "updated_at"
                ]
                return dict(zip(cols, row))
            return None

    def get_chapters(self, job_id: str) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT chapter, title, kind, total_segments, done_segments, status, COALESCE(section_type, '')
                FROM job_chapters
                WHERE job_id = ?
                ORDER BY chapter ASC
                """,
                (job_id,),
            )
            cols = ["chapter", "title", "kind", "total_segments", "done_segments", "status", "section_type"]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def get_segments(self, job_id: str, chapter_idx: int) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT idx, source_text, cache_key
                FROM job_segments
                WHERE job_id = ? AND chapter = ?
                ORDER BY idx ASC
                """,
                (job_id, chapter_idx),
            )
            cols = ["idx", "source_text", "cache_key"]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def get_all_segments(self, job_id: str) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT chapter, idx, source_text, cache_key
                FROM job_segments
                WHERE job_id = ?
                ORDER BY chapter ASC, idx ASC
                """,
                (job_id,),
            )
            cols = ["chapter", "idx", "source_text", "cache_key"]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def get_segments_by_status(
        self,
        job_id: str,
        statuses: tuple[str, ...] = ("done",),
    ) -> list[dict[str, Any]]:
        if not statuses:
            return []
        placeholders = ",".join("?" for _ in statuses)
        with self._lock:
            cur = self._conn.execute(
                f"""
                SELECT s.chapter, s.idx, s.source_text, s.cache_key
                FROM job_segments s
                INNER JOIN job_chapters c
                    ON s.job_id = c.job_id AND s.chapter = c.chapter
                WHERE s.job_id = ? AND c.status IN ({placeholders})
                ORDER BY s.chapter ASC, s.idx ASC
                """,
                (job_id, *statuses),
            )
            cols = ["chapter", "idx", "source_text", "cache_key"]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def list_recent_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent translation jobs ordered by updated_at DESC with chapter completion counts."""
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT
                    j.job_id,
                    j.book_hash,
                    j.input_path,
                    j.output_path,
                    j.engine,
                    j.model,
                    j.src_lang,
                    j.tgt_lang,
                    j.total_chapters,
                    COALESCE(SUM(CASE WHEN c.status = 'done' THEN 1 ELSE 0 END), 0) AS done_chapters,
                    j.status,
                    j.updated_at
                FROM jobs j
                LEFT JOIN job_chapters c ON j.job_id = c.job_id
                GROUP BY j.job_id
                ORDER BY j.updated_at DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            )
            cols = [
                "job_id", "book_hash", "input_path", "output_path",
                "engine", "model", "src_lang", "tgt_lang",
                "total_chapters", "done_chapters", "status", "updated_at",
            ]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
