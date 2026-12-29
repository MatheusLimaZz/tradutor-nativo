"""Translation engine supporting Ollama (local LLM) and Google Translate (batch) with SQLite cache."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import sys
import threading
import time
from typing import Any, Callable, Generator, Optional

import requests
from requests.adapters import HTTPAdapter

from engine.cache import (
    DEFAULT_CACHE_PATH,
    DEFAULT_LOG_PATH,
    MAX_LOG_BYTES,
    TranslationCache,
    TranslationCancelled,
    _LOG_LISTENERS,
    _LOG_LOCK,
    _log_event,
    _should_cache,
    is_ignorable_identical,
    register_log_listener,
    unregister_log_listener,
)
from engine.prompts import (
    _COMPACT_ANY_MARKER_RE,
    _COMPACT_LINE_MARKER_RE,
    _GLUED_COMMA_RE,
    _GLUED_SENTENCE_RE,
    _compose_system_prompt,
    _finalize_compact_group,
    _find_compact_markers,
    _format_context_block,
    _format_qa_feedback_block,
    _is_thinking_model,
    _parse_compact_response,
    _split_outer_whitespace,
    _strip_code_fences,
    fix_glued_punctuation,
    normalize_quotes_like_source,
)
from glossary import Glossary, GlossaryEntry

_ORIGINAL_REQUESTS_POST = requests.post
_REASONING_LOCK = threading.Lock()
_UNSUPPORTED_REASONING_MODELS: set[tuple[str, str]] = set()
_XML_SEG_RE = re.compile(r'<seg\s+id=[\"\']?(\d+)[\"\']?\s*>([\s\S]*?)</seg>')
_SINGLE_SEG_RE = re.compile(r'^<seg\s+id=[\"\']?\d+[\"\']?\s*>([\s\S]*?)</seg>$')
_GOOGLE_DELIM_SPLIT_RE = re.compile(r"\s*\[\[\[\s*987\s*\]\]\]\s*")


def _make_session(pool_size: int = 12) -> requests.Session:
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


def _http_post(session: Optional[requests.Session], url: str, **kwargs) -> requests.Response:
    """Use keep-alive session in production, but honor patched requests.post in tests."""
    if session is None or requests.post is not _ORIGINAL_REQUESTS_POST:
        return requests.post(url, **kwargs)
    return session.post(url, **kwargs)


def _parse_retry_delay(resp: requests.Response) -> Optional[float]:
    """Extract retry delay in seconds from Retry-After header or Gemini/OpenAI JSON error body."""
    headers = getattr(resp, "headers", None) or {}
    retry_after = headers.get("Retry-After")
    if retry_after is not None:
        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            pass
    body = getattr(resp, "text", None) or ""
    if body:
        m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', body)
        if not m:
            m = re.search(r"retry in (\d+(?:\.\d+)?)s", body, re.IGNORECASE)
        if m:
            try:
                return max(0.5, float(m.group(1)))
            except ValueError:
                pass
    return None


def _sleep_with_cancel(seconds: float, cancel_check: Optional[Callable[[], bool]] = None) -> None:
    """Sleep in short slices so cancellation interrupts long 429 waits immediately."""
    if seconds <= 0:
        if cancel_check and cancel_check():
            raise TranslationCancelled("Tradução cancelada pelo usuário.")
        return
    if seconds <= 0.25 or cancel_check is None:
        time.sleep(seconds)
        if cancel_check and cancel_check():
            raise TranslationCancelled("Tradução cancelada pelo usuário.")
        return
    deadline = time.monotonic() + seconds
    while True:
        if cancel_check():
            raise TranslationCancelled("Tradução cancelada pelo usuário.")
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        time.sleep(min(0.25, rem))


class BaseTranslator:
    """Shared batching, whitespace-preservation, and SQLite caching logic."""

    engine_name = "base"
    preferred_group_size: int = 1
    editorial_ptbr: bool = False

    def __init__(
        self,
        source_lang: str = "auto",
        target_lang: str = "Português do Brasil",
        glossary: str | Glossary = "",
        cache: Optional[TranslationCache] = None,
        editorial_ptbr: bool = False,
    ) -> None:
        self.source_lang = source_lang or "auto"
        self.target_lang = target_lang or "Português do Brasil"
        self.editorial_ptbr = editorial_ptbr
        if isinstance(glossary, Glossary):
            self.glossary_obj = glossary
            self.glossary = glossary.to_text()
        else:
            self.glossary = glossary or ""
            self.glossary_obj = Glossary.parse_text(self.glossary)
        self.cache = cache or TranslationCache()

    @property
    def model_id(self) -> str:
        return "default"

    def _cache_key(self, core_text: str) -> str:
        fp = self.glossary_obj.fingerprint_for(core_text)
        return self.cache.make_key(
            self.engine_name,
            self.model_id,
            self.source_lang,
            self.target_lang,
            fp,
            core_text,
        )

    def _legacy_cache_key(self, core_text: str) -> str:
        return self.cache.make_key(
            self.engine_name,
            self.model_id,
            self.source_lang,
            self.target_lang,
            self.glossary,
            core_text,
        )

    def cache_key_for(self, raw_text: str) -> str:
        """Public helper to compute cache key for a raw segment."""
        if not raw_text or not raw_text.strip():
            return ""
        _lead, core, _trail = _split_outer_whitespace(raw_text)
        return self._cache_key(core)

    def translate_preview(self, text: str) -> tuple[str, float, Optional[float]]:
        """Translate a single snippet for preview without touching the SQLite cache."""
        self._last_preview_tps = None
        t0 = time.monotonic()
        lead, core, trail = _split_outer_whitespace(text)
        translated = self._translate_uncached([core])
        t1 = time.monotonic()
        latency_ms = (t1 - t0) * 1000.0
        core_trans = translated[0] if translated else core
        res = f"{lead}{core_trans}{trail}"
        tps = getattr(self, "_last_preview_tps", None)
        return res, latency_ms, tps

    def _translate_uncached(
        self,
        items: list[str],
        cancel_check: Optional[Callable[[], bool]] = None,
        batch_progress_cb: Optional[Callable[[int, int], None]] = None,
        on_batch_translated: Optional[Callable[[list[str], list[str]], None]] = None,
    ) -> list[str]:
        raise NotImplementedError

    def translate_batch(
        self,
        texts: list[str],
        cancel_check: Optional[Callable[[], bool]] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> list[str]:
        if not texts:
            return []

        results: list[Optional[str]] = [None] * len(texts)
        outer_ws: list[tuple[str, str]] = [("", "")] * len(texts)
        uncached_core_to_indices: dict[str, list[int]] = {}
        uncached_cores: list[str] = []

        pending_entries: list[tuple[int, str, str, str, str]] = []
        keys_to_lookup: list[str] = []
        core_to_key: dict[str, str] = {}

        for idx, raw in enumerate(texts):
            if cancel_check and cancel_check():
                raise TranslationCancelled("Tradução cancelada pelo usuário.")
            if not raw or not raw.strip():
                results[idx] = raw
                continue

            lead, core, trail = _split_outer_whitespace(raw)
            outer_ws[idx] = (lead, trail)
            key = core_to_key.get(core)
            if key is None:
                key = self._cache_key(core)
                core_to_key[core] = key
            keys_to_lookup.append(key)
            pending_entries.append((idx, lead, core, trail, key))

        cached_map = self.cache.get_many(keys_to_lookup)

        # Legacy fallback migration: if glossary is active and key was missed, check old whole-glossary key
        missing_entries = [e for e in pending_entries if e[4] not in cached_map]
        if missing_entries and self.glossary.strip():
            key_to_core = {e[4]: e[2] for e in missing_entries}
            legacy_keys_map = {self._legacy_cache_key(core): new_k for new_k, core in key_to_core.items()}
            legacy_found = self.cache.get_many(list(legacy_keys_map.keys()))
            if legacy_found:
                migrated_rows = []
                for leg_k, trans_val in legacy_found.items():
                    new_k = legacy_keys_map[leg_k]
                    cached_map[new_k] = trans_val
                    core_val = key_to_core.get(new_k)
                    if core_val is not None:
                        migrated_rows.append((new_k, core_val, trans_val))
                if migrated_rows:
                    self.cache.set_many(migrated_rows)

        for idx, lead, core, trail, key in pending_entries:
            cached = cached_map.get(key)
            if cached is not None:
                results[idx] = f"{lead}{cached}{trail}"
            else:
                if core not in uncached_core_to_indices:
                    uncached_core_to_indices[core] = []
                    uncached_cores.append(core)
                uncached_core_to_indices[core].append(idx)

        total = len(texts)
        done_count = sum(1 for item in results if item is not None)
        if not isinstance(self, CacheOnlyTranslator):
            _log_event(
                f"[{self.engine_name}] translate_batch: total={total}, cache_hits={done_count}, uncached_unique={len(uncached_cores)}"
            )
        if progress_cb:
            progress_cb(done_count, total)

        if uncached_cores:
            self._current_ordered_texts = texts
            self._current_results = results
            self._results_lock = threading.Lock()
            self._current_core_to_first_idx = {
                core: indices[0] for core, indices in uncached_core_to_indices.items()
            }
            self._skip_cache_cores: set[str] = set()
            written_cores: set[str] = set()

            def _on_uncached_progress(done_unique: int, _total_unique: int) -> None:
                if progress_cb:
                    estimated_done = min(
                        total,
                        done_count + int((total - done_count) * (done_unique / max(1, len(uncached_cores)))),
                    )
                    progress_cb(estimated_done, total)

            def _on_batch_translated(src_batch: list[str], dst_batch: list[str]) -> None:
                rows = []
                skip_set = getattr(self, "_skip_cache_cores", set())
                with self._results_lock:
                    for core, translated_core in zip(src_batch, dst_batch):
                        for idx in uncached_core_to_indices.get(core, ()):
                            lead, trail = outer_ws[idx]
                            results[idx] = f"{lead}{translated_core}{trail}"
                        if core not in skip_set and core not in written_cores and _should_cache(core, translated_core):
                            key = core_to_key.get(core)
                            if key is None:
                                key = self._cache_key(core)
                                core_to_key[core] = key
                            rows.append((key, core, translated_core))
                            written_cores.add(core)
                if rows:
                    self.cache.set_many(rows)

            translated_cores = self._translate_uncached(
                uncached_cores,
                cancel_check=cancel_check,
                batch_progress_cb=_on_uncached_progress,
                on_batch_translated=_on_batch_translated,
            )

            skip_set = getattr(self, "_skip_cache_cores", set())
            remaining_rows = []
            for core, translated_core in zip(uncached_cores, translated_cores):
                if core not in written_cores and core not in skip_set and _should_cache(core, translated_core):
                    key = core_to_key.get(core)
                    if key is None:
                        key = self._cache_key(core)
                        core_to_key[core] = key
                    remaining_rows.append((key, core, translated_core))
            if remaining_rows:
                self.cache.set_many(remaining_rows)
            for core, translated_core in zip(uncached_cores, translated_cores):
                for idx in uncached_core_to_indices[core]:
                    lead, trail = outer_ws[idx]
                    results[idx] = f"{lead}{translated_core}{trail}"

        if progress_cb:
            progress_cb(total, total)

        final_list = [r if r is not None else texts[i] for i, r in enumerate(results)]
        if getattr(self, "editorial_ptbr", False):
            from postprocess import apply_editorial_postprocess
            final_list = [apply_editorial_postprocess(t, enable_dialogue_dash=True) for t in final_list]
        return final_list


class CacheOnlyTranslator(BaseTranslator):
    """Offline cache-only translator that returns original text on cache miss without any network calls."""

    def __init__(
        self,
        base_translator: BaseTranslator,
        cache: Optional[TranslationCache] = None,
    ) -> None:
        super().__init__(
            source_lang=base_translator.source_lang,
            target_lang=base_translator.target_lang,
            glossary=base_translator.glossary_obj,
            cache=cache or base_translator.cache,
            editorial_ptbr=base_translator.editorial_ptbr,
        )
        self.base_translator = base_translator
        self.engine_name = base_translator.engine_name
        self.preferred_group_size = base_translator.preferred_group_size

    @property
    def model_id(self) -> str:
        return self.base_translator.model_id

    def _translate_uncached(
        self,
        items: list[str],
        cancel_check: Optional[Callable[[], bool]] = None,
        batch_progress_cb: Optional[Callable[[int, int], None]] = None,
        on_batch_translated: Optional[Callable[[list[str], list[str]], None]] = None,
    ) -> list[str]:
        # On cache miss, return original item as-is without network access
        if batch_progress_cb:
            batch_progress_cb(len(items), len(items))
        return list(items)


class OllamaTranslator(BaseTranslator):
    """Translator backed by local Ollama REST API."""

    engine_name = "ollama"
    preferred_group_size = 24
    DEFAULT_URL = "http://localhost:11434"
    MAX_BATCH_CHARS = 2400
    MAX_BATCH_ITEMS = 16

    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_URL,
        source_lang: str = "auto",
        target_lang: str = "Português do Brasil",
        glossary: str = "",
        cache: Optional[TranslationCache] = None,
        timeout: int = 180,
        editorial_ptbr: bool = False,
        use_context: bool = True,
        compact_format: bool = False,
        max_batch_chars: int = MAX_BATCH_CHARS,
        max_batch_items: int = MAX_BATCH_ITEMS,
    ) -> None:
        super().__init__(
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            cache=cache,
            editorial_ptbr=editorial_ptbr,
        )
        self.model = model
        self.base_url = (base_url or self.DEFAULT_URL).rstrip("/")
        self.timeout = timeout
        self.use_context = bool(use_context)
        self.compact_format = bool(compact_format)
        self.max_batch_chars = int(max_batch_chars)
        self.max_batch_items = int(max_batch_items)
        self.preferred_group_size = max(24, self.max_batch_items * 2)
        self._think_param_supported = True
        self._thread_local = threading.local()

    def _get_session(self) -> requests.Session:
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = _make_session(pool_size=4)
            self._thread_local.session = sess
        return sess

    @property
    def model_id(self) -> str:
        return self.model

    @staticmethod
    def check_status(base_url: str = DEFAULT_URL) -> dict:
        url = (base_url or OllamaTranslator.DEFAULT_URL).rstrip("/")
        try:
            resp = requests.get(f"{url}/api/tags", timeout=3)
            resp.raise_for_status()
            data = resp.json()
            models = [m["name"] for m in data.get("models", []) if "name" in m]
            return {"online": True, "models": models, "error": None, "url": url}
        except Exception as exc:
            return {"online": False, "models": [], "error": str(exc), "url": url}

    @staticmethod
    def pull_model_stream(
        base_url: str, model_name: str
    ) -> Generator[dict, None, None]:
        url = (base_url or OllamaTranslator.DEFAULT_URL).rstrip("/")
        with requests.post(
            f"{url}/api/pull",
            json={"name": model_name, "stream": True},
            stream=True,
            timeout=600,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    yield {"status": line}

    def _build_system_prompt(
        self,
        single: bool = False,
        batch_texts: Optional[list[str]] = None,
        compact: bool = False,
    ) -> str:
        return _compose_system_prompt(
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            glossary_obj=self.glossary_obj,
            raw_glossary=self.glossary,
            single=single,
            batch_texts=batch_texts,
            compact=compact,
            batch_count=len(batch_texts) if batch_texts else 0,
        )

    @staticmethod
    def _estimate_num_ctx(system_prompt: str, user_prompt: str) -> int:
        est_in = int((len(system_prompt) + len(user_prompt)) * 0.40)
        est_out = int(len(user_prompt) * 0.60) + 512
        return min(4096, max(1536, ((est_in + est_out + 511) // 512) * 512))

    def _call_chat(self, system_prompt: str, user_prompt: str) -> str:
        num_ctx = self._estimate_num_ctx(system_prompt, user_prompt)
        payload: dict = {
            "model": self.model,
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": 0.2, "num_ctx": num_ctx},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if _is_thinking_model(self.model) and self._think_param_supported:
            payload["think"] = False

        t0 = time.monotonic()
        resp = _http_post(
            self._get_session(),
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout,
        )
        if getattr(resp, "status_code", 200) == 400 and "think" in payload:
            self._think_param_supported = False
            payload.pop("think", None)
            resp = _http_post(
                self._get_session(),
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
        resp.raise_for_status()
        elapsed = max(0.001, time.monotonic() - t0)
        data = resp.json()
        eval_count = data.get("eval_count")
        eval_dur = data.get("eval_duration")
        if eval_count:
            if eval_dur:
                self._last_preview_tps = float(eval_count) / max(float(eval_dur) / 1e9, 0.001)
            else:
                self._last_preview_tps = float(eval_count) / elapsed
        return data.get("message", {}).get("content", "")

    def _translate_single(self, text: str) -> str:
        system_prompt = self._build_system_prompt(single=True, batch_texts=[text])
        qa_block = _format_qa_feedback_block(self, [text], mode="single")
        if qa_block:
            system_prompt = f"{system_prompt}\n\n{qa_block}"
        for attempt in range(3):
            try:
                raw = self._call_chat(system_prompt, text)
                cleaned = _strip_code_fences(raw)
                seg_match = _SINGLE_SEG_RE.match(cleaned)
                if seg_match:
                    cleaned = seg_match.group(1)
                if cleaned:
                    return fix_glued_punctuation(cleaned)
            except RuntimeError:
                raise
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.0 * (attempt + 1))
        return text

    def _translate_group_compact(self, group: list[str]) -> list[str]:
        context_block = _format_context_block(self, group[0])
        prompt_lines = [f"[[{i}]] {txt}" for i, txt in enumerate(group)]
        user_prompt = f"{context_block}" + "\n".join(prompt_lines)
        system_prompt = self._build_system_prompt(single=False, batch_texts=group, compact=True)
        qa_block = _format_qa_feedback_block(self, group, mode="compact")
        if qa_block:
            system_prompt = f"{system_prompt}\n\n{qa_block}"

        parsed: dict[int, str] = {}
        try:
            raw = self._call_chat(system_prompt, user_prompt)
            parsed = _parse_compact_response(raw, len(group))
        except RuntimeError:
            raise
        except Exception as exc:
            _log_event(f"[{self.engine_name}] Erro no formato compacto: {exc}")
            parsed = {}

        finalized = _finalize_compact_group(
            engine_name=self.engine_name,
            group=group,
            parsed=parsed,
            translate_compact_fn=self._translate_group_compact,
            translate_single_fn=self._translate_single,
        )
        return [fix_glued_punctuation(item) for item in finalized]

    def _translate_group(self, group: list[str]) -> list[str]:
        if len(group) == 1 and getattr(self, "_qa_feedback_map", None):
            return [self._translate_single(group[0])]
        if getattr(self, "compact_format", False) and not any("[[" in txt for txt in group):
            return self._translate_group_compact(group)

        context_block = _format_context_block(self, group[0])
        prompt_lines = [f'<seg id="{i}">{txt}</seg>' for i, txt in enumerate(group)]
        user_prompt = f"{context_block}" + "\n".join(prompt_lines)
        system_prompt = self._build_system_prompt(single=False, batch_texts=group)
        qa_block = _format_qa_feedback_block(self, group, mode="xml")
        if qa_block:
            system_prompt = f"{system_prompt}\n\n{qa_block}"

        parsed: dict[int, str] = {}
        try:
            raw = self._call_chat(system_prompt, user_prompt)
            cleaned = _strip_code_fences(raw)
            for match in _XML_SEG_RE.finditer(cleaned):
                seg_id = int(match.group(1))
                if 0 <= seg_id < len(group):
                    parsed[seg_id] = match.group(2).strip()
        except RuntimeError:
            raise
        except Exception as exc:
            _log_event(f"[{self.engine_name}] Falha na resposta em lote: {exc}")
            parsed = {}

        missing = sum(1 for idx in range(len(group)) if not (idx in parsed and parsed[idx]))
        if missing:
            _log_event(
                f"[{self.engine_name}] {missing}/{len(group)} segmento(s) fora do formato XML; recuperando individualmente..."
            )

        output: list[str] = []
        for idx, original in enumerate(group):
            if idx in parsed and parsed[idx]:
                output.append(fix_glued_punctuation(parsed[idx]))
            else:
                output.append(self._translate_single(original))
        return output

    def _translate_uncached(
        self,
        items: list[str],
        cancel_check: Optional[Callable[[], bool]] = None,
        batch_progress_cb: Optional[Callable[[int, int], None]] = None,
        on_batch_translated: Optional[Callable[[list[str], list[str]], None]] = None,
    ) -> list[str]:
        batches: list[list[str]] = []
        current_batch: list[str] = []
        current_chars = 0

        for item in items:
            item_len = len(item)
            if current_batch and (
                current_chars + item_len > self.max_batch_chars
                or len(current_batch) >= self.max_batch_items
            ):
                batches.append(current_batch)
                current_batch = []
                current_chars = 0
            current_batch.append(item)
            current_chars += item_len

        if current_batch:
            batches.append(current_batch)

        results: list[str] = []
        done_items = 0
        total_items = len(items)

        for batch in batches:
            if cancel_check and cancel_check():
                raise TranslationCancelled("Tradução cancelada pelo usuário.")
            translated_group = self._translate_group(batch)
            if on_batch_translated:
                on_batch_translated(batch, translated_group)
            results.extend(translated_group)
            done_items += len(batch)
            if batch_progress_cb:
                batch_progress_cb(done_items, total_items)

        return results


class LMStudioTranslator(OllamaTranslator):
    """Translator backed by LM Studio's OpenAI-compatible local server."""

    engine_name = "lmstudio"
    DEFAULT_URL = "http://localhost:1234"

    def __init__(
        self,
        model: str = "local-model",
        base_url: str = DEFAULT_URL,
        source_lang: str = "auto",
        target_lang: str = "Português do Brasil",
        glossary: str = "",
        cache: Optional[TranslationCache] = None,
        timeout: int = 180,
        editorial_ptbr: bool = False,
        use_context: bool = True,
        compact_format: bool = False,
        max_batch_chars: int = OllamaTranslator.MAX_BATCH_CHARS,
        max_batch_items: int = OllamaTranslator.MAX_BATCH_ITEMS,
    ) -> None:
        super().__init__(
            model=model or "local-model",
            base_url=base_url or self.DEFAULT_URL,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            cache=cache,
            timeout=timeout,
            editorial_ptbr=editorial_ptbr,
            use_context=use_context,
            compact_format=compact_format,
            max_batch_chars=max_batch_chars,
            max_batch_items=max_batch_items,
        )

    @staticmethod
    def _v1_url(base_url: str) -> str:
        url = (base_url or LMStudioTranslator.DEFAULT_URL).strip().rstrip("/")
        return url if url.endswith("/v1") else f"{url}/v1"

    @staticmethod
    def check_status(base_url: str = DEFAULT_URL) -> dict:
        clean_url = (base_url or LMStudioTranslator.DEFAULT_URL).strip().rstrip("/")
        v1 = LMStudioTranslator._v1_url(clean_url)
        try:
            resp = requests.get(f"{v1}/models", timeout=3)
            resp.raise_for_status()
            data = resp.json()
            models = [m["id"] for m in data.get("data", []) if "id" in m]
            return {"online": True, "models": models, "error": None, "url": clean_url}
        except Exception as exc:
            return {"online": False, "models": [], "error": str(exc), "url": clean_url}

    def _call_chat(self, system_prompt: str, user_prompt: str) -> str:
        v1 = self._v1_url(self.base_url)
        t0 = time.monotonic()
        resp = _http_post(
            self._get_session(),
            f"{v1}/chat/completions",
            json={
                "model": self.model or "local-model",
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        elapsed = max(0.001, time.monotonic() - t0)
        data = resp.json()
        usage = data.get("usage") or {}
        comp_tokens = usage.get("completion_tokens")
        if comp_tokens:
            self._last_preview_tps = float(comp_tokens) / elapsed
        choices = data.get("choices") or []
        if not choices:
            return ""
        return choices[0].get("message", {}).get("content", "")


class OpenAICompatibleTranslator(BaseTranslator):
    """Universal translator for OpenAI /v1 compatible servers (Ollama, LM Studio, Gemini, Groq, OpenRouter, etc.)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "",
        model: str = "default",
        temperature: float = 0.2,
        workers: int = 1,
        max_batch_chars: int = 2800,
        max_batch_items: int = 16,
        timeout: int = 180,
        cache_namespace: str = "openai",
        source_lang: str = "auto",
        target_lang: str = "Português do Brasil",
        glossary: str | Glossary = "",
        cache: Optional[TranslationCache] = None,
        use_context: bool = True,
        editorial_ptbr: bool = False,
        compact_format: bool = False,
        reasoning_effort: str = "",
    ) -> None:
        super().__init__(
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            cache=cache,
            editorial_ptbr=editorial_ptbr,
        )
        self.base_url = self._normalize_v1_url(base_url)
        self.api_key = api_key or ""
        self.model = (model or "default").strip().removeprefix("models/")
        self.temperature = float(temperature)
        self.workers = max(1, int(workers))
        self.max_batch_chars = int(max_batch_chars)
        self.max_batch_items = int(max_batch_items)
        self.preferred_group_size = max(self.max_batch_items * self.workers, self.max_batch_items)
        self.timeout = int(timeout)
        self._cache_namespace = cache_namespace or "openai"
        self.use_context = bool(use_context)
        self.compact_format = bool(compact_format)
        self.reasoning_effort = (reasoning_effort or "").strip().lower()
        self._reasoning_key = (self.base_url.lower(), self.model.lower())
        with _REASONING_LOCK:
            self._reasoning_supported = self._reasoning_key not in _UNSUPPORTED_REASONING_MODELS
        self._usage_lock = threading.Lock()
        self._rate_limit_lock = threading.Lock()
        self._rate_limit_gate = threading.Lock()
        self._last_429_ts: float = 0.0
        self._cooldown_until: float = 0.0
        self.usage_stats: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "requests": 0,
        }
        self._thread_local = threading.local()

    def _record_usage(self, usage: Optional[dict]) -> None:
        if not isinstance(usage, dict) or not usage:
            return
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        tt = int(usage.get("total_tokens") or (pt + ct))
        if pt <= 0 and ct <= 0 and tt <= 0:
            return
        with self._usage_lock:
            self.usage_stats["prompt_tokens"] += pt
            self.usage_stats["completion_tokens"] += ct
            self.usage_stats["total_tokens"] += tt
            self.usage_stats["requests"] += 1

    def get_usage_summary(self) -> dict[str, int]:
        with self._usage_lock:
            return dict(self.usage_stats)

    def _get_session(self) -> requests.Session:
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = _make_session(pool_size=max(8, self.workers * 3))
            self._thread_local.session = sess
        return sess

    @property
    def engine_name(self) -> str:
        return self._cache_namespace

    @property
    def model_id(self) -> str:
        return self.model

    @staticmethod
    def _normalize_v1_url(base_url: str) -> str:
        url = (base_url or "http://localhost:11434/v1").strip().rstrip("/")
        if url.endswith("/openai") or url.endswith("/v1"):
            return url
        return f"{url}/v1"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @classmethod
    def list_models(cls, base_url: str, api_key: str = "") -> list[str]:
        v1 = cls._normalize_v1_url(base_url)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            resp = requests.get(f"{v1}/models", headers=headers, timeout=5)
            resp.raise_for_status()
            data = resp.json()
            models_data = data.get("data", [])
            return [
                m["id"].removeprefix("models/")
                for m in models_data
                if isinstance(m, dict) and "id" in m
            ]
        except Exception:
            return []

    @classmethod
    def check_status(cls, base_url: str, api_key: str = "") -> dict:
        v1 = cls._normalize_v1_url(base_url)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            resp = requests.get(f"{v1}/models", headers=headers, timeout=3)
            resp.raise_for_status()
            data = resp.json()
            models = [m["id"] for m in data.get("data", []) if isinstance(m, dict) and "id" in m]
            return {"online": True, "models": models, "error": None, "url": v1}
        except Exception as exc:
            return {"online": False, "models": [], "error": str(exc), "url": v1}

    def _build_system_prompt(
        self,
        single: bool = False,
        batch_texts: Optional[list[str]] = None,
        compact: bool = False,
    ) -> str:
        return _compose_system_prompt(
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            glossary_obj=self.glossary_obj,
            raw_glossary=self.glossary,
            single=single,
            batch_texts=batch_texts,
            compact=compact,
            batch_count=len(batch_texts) if batch_texts else 0,
        )

    def _build_payload(self, system_prompt: str, user_prompt: str, stream: bool = False) -> dict:
        payload: dict = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if stream:
            payload["stream"] = True
        if self.reasoning_effort and self._reasoning_supported and self._reasoning_key not in _UNSUPPORTED_REASONING_MODELS:
            payload["reasoning_effort"] = self.reasoning_effort
        return payload

    def _post_with_retries(
        self,
        payload: dict,
        cancel_check: Optional[Callable[[], bool]] = None,
        stream: bool = False,
    ) -> tuple[requests.Response, float]:
        url = f"{self.base_url}/chat/completions"
        sess = self._get_session()
        post_kwargs: dict = {
            "headers": self._headers(),
            "json": payload,
            "timeout": self.timeout,
        }
        if stream:
            post_kwargs["stream"] = True

        def _close_resp(r) -> None:
            close_fn = getattr(r, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        rate_attempts = 0
        server_attempts = 0
        net_attempts = 0
        other_attempts = 0

        def _in_rate_limit_cooldown() -> bool:
            if self.workers <= 1:
                return False
            with self._rate_limit_lock:
                return self._last_429_ts > 0.0 and (time.monotonic() - self._last_429_ts) < 60.0

        while True:
            if cancel_check and cancel_check():
                raise TranslationCancelled("Tradução cancelada pelo usuário.")
            with self._rate_limit_lock:
                cooldown_rem = self._cooldown_until - time.monotonic()
            if cooldown_rem > 0:
                _sleep_with_cancel(cooldown_rem, cancel_check)
            try:
                t0 = time.monotonic()
                if _in_rate_limit_cooldown():
                    with self._rate_limit_gate:
                        t0 = time.monotonic()
                        resp = _http_post(sess, url, **post_kwargs)
                else:
                    resp = _http_post(sess, url, **post_kwargs)
                status = getattr(resp, "status_code", 200)

                if status == 400 and "reasoning_effort" in payload:
                    _close_resp(resp)
                    self._reasoning_supported = False
                    payload.pop("reasoning_effort", None)
                    with _REASONING_LOCK:
                        newly_recorded = self._reasoning_key not in _UNSUPPORTED_REASONING_MODELS
                        _UNSUPPORTED_REASONING_MODELS.add(self._reasoning_key)
                    if newly_recorded:
                        _log_event(
                            f"[{self.engine_name}] Parâmetro 'reasoning_effort' não suportado por {self.model}; desativando para chamadas futuras."
                        )
                    continue

                if status == 429:
                    rate_attempts += 1
                    with self._rate_limit_lock:
                        self._last_429_ts = time.monotonic()
                    parsed_delay = _parse_retry_delay(resp)
                    _close_resp(resp)
                    if rate_attempts > 6:
                        msg = (
                            f"[{self.engine_name}] Limite de requisições (HTTP 429) excedido após 6 tentativas."
                        )
                        _log_event(msg)
                        raise RuntimeError(msg)
                    delay = (
                        parsed_delay
                        if parsed_delay is not None
                        else min(60.0, 5.0 * (2 ** (rate_attempts - 1)))
                    )
                    with self._rate_limit_lock:
                        self._cooldown_until = max(self._cooldown_until, time.monotonic() + delay)
                    _log_event(
                        f"[{self.engine_name}] 429 Rate limit (tentativa {rate_attempts}/6). Aguardando {delay:.1f}s..."
                    )
                    _sleep_with_cancel(delay, cancel_check)
                    continue

                if status in (500, 502, 503, 504):
                    server_attempts += 1
                    parsed_delay = _parse_retry_delay(resp)
                    _close_resp(resp)
                    if server_attempts > 5:
                        msg = (
                            f"[{self.engine_name}] Servidor temporariamente indisponível (HTTP {status}) após 5 tentativas."
                        )
                        _log_event(msg)
                        raise RuntimeError(msg)
                    if status == 503:
                        fallback_delay = min(45.0, 5.0 * (2 ** (server_attempts - 1)))
                    else:
                        fallback_delay = min(30.0, 2.0 * (2 ** (server_attempts - 1)))
                    delay = parsed_delay if parsed_delay is not None else fallback_delay
                    _log_event(
                        f"[{self.engine_name}] Erro temporário do servidor (HTTP {status}, tentativa {server_attempts}/5). "
                        f"Aguardando {delay:.1f}s..."
                    )
                    _sleep_with_cancel(delay, cancel_check)
                    continue

                if status in (400, 401, 403, 404):
                    err_msg = (getattr(resp, "text", None) or "")[:300]
                    _close_resp(resp)
                    msg = f"[{self.engine_name}] Erro da API (HTTP {status}): {err_msg}"
                    _log_event(msg)
                    raise RuntimeError(msg)

                resp.raise_for_status()
                return resp, t0

            except (TranslationCancelled, RuntimeError):
                raise
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
                net_attempts += 1
                if net_attempts >= 3:
                    msg = f"[{self.engine_name}] Não foi possível conectar a {url} após 3 tentativas: {exc}"
                    _log_event(msg)
                    raise RuntimeError(msg) from exc
                wait_s = 1.5 * net_attempts
                _log_event(
                    f"[{self.engine_name}] Falha de conexão ({net_attempts}/3): {exc}. Tentando novamente em {wait_s:.0f}s..."
                )
                _sleep_with_cancel(wait_s, cancel_check)
            except Exception as exc:
                other_attempts += 1
                if other_attempts >= 4:
                    msg = f"[{self.engine_name}] _call_chat falhou após 4 tentativas: {exc}"
                    _log_event(msg)
                    raise RuntimeError(msg) from exc
                _sleep_with_cancel(1.0 * other_attempts, cancel_check)

    def _call_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> str:
        payload = self._build_payload(system_prompt, user_prompt, stream=False)
        resp, t0 = self._post_with_retries(payload, cancel_check=cancel_check, stream=False)
        elapsed = max(0.001, time.monotonic() - t0)
        data = resp.json()
        usage = data.get("usage") or {}
        self._record_usage(usage)
        comp_tokens = usage.get("completion_tokens")
        if comp_tokens:
            self._last_preview_tps = float(comp_tokens) / elapsed
        choices = data.get("choices") or []
        if not choices:
            return ""
        first_choice = choices[0] or {}
        if first_choice.get("finish_reason") == "length":
            _log_event(
                f"[{self.engine_name}] Aviso: resposta cortada por limite de tokens (finish_reason=length)."
            )
        return first_choice.get("message", {}).get("content", "")

    def _translate_single(
        self,
        text: str,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> str:
        system_prompt = self._build_system_prompt(single=True, batch_texts=[text])
        qa_block = _format_qa_feedback_block(self, [text], mode="single")
        if qa_block:
            system_prompt = f"{system_prompt}\n\n{qa_block}"
        for attempt in range(3):
            if cancel_check and cancel_check():
                raise TranslationCancelled("Tradução cancelada pelo usuário.")
            try:
                raw = self._call_chat(system_prompt, text, cancel_check=cancel_check)
                cleaned = _strip_code_fences(raw)
                seg_match = _SINGLE_SEG_RE.match(cleaned)
                if seg_match:
                    cleaned = seg_match.group(1)
                if cleaned:
                    return fix_glued_punctuation(cleaned)
            except (TranslationCancelled, RuntimeError):
                raise
            except Exception:
                if attempt == 2:
                    raise
                _sleep_with_cancel(1.0 * (attempt + 1), cancel_check)
        return text

    def _translate_group_compact(
        self,
        group: list[str],
        cancel_check: Optional[Callable[[], bool]] = None,
        on_segment: Optional[Callable[[int, str], None]] = None,
    ) -> list[str]:
        context_block = _format_context_block(self, group[0])
        prompt_lines = [f"[[{i}]] {txt}" for i, txt in enumerate(group)]
        user_prompt = f"{context_block}" + "\n".join(prompt_lines)
        system_prompt = self._build_system_prompt(single=False, batch_texts=group, compact=True)
        qa_block = _format_qa_feedback_block(self, group, mode="compact")
        if qa_block:
            system_prompt = f"{system_prompt}\n\n{qa_block}"

        parsed: dict[int, str] = {}
        try:
            if on_segment is not None:
                raw = self._call_chat_stream(
                    system_prompt,
                    user_prompt,
                    on_segment=on_segment,
                    cancel_check=cancel_check,
                )
            else:
                raw = self._call_chat(system_prompt, user_prompt, cancel_check=cancel_check)
            parsed = _parse_compact_response(raw, len(group))
        except (TranslationCancelled, RuntimeError):
            raise
        except Exception as exc:
            _log_event(f"[{self.engine_name}] Erro no formato compacto: {exc}")
            parsed = {}

        finalized = _finalize_compact_group(
            engine_name=self.engine_name,
            group=group,
            parsed=parsed,
            translate_compact_fn=lambda sub: self._translate_group_compact(sub, cancel_check=cancel_check),
            translate_single_fn=lambda item: self._translate_single(item, cancel_check=cancel_check),
        )
        return [fix_glued_punctuation(item) for item in finalized]

    def _call_chat_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        on_segment: Optional[Callable[[int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> str:
        payload = self._build_payload(system_prompt, user_prompt, stream=True)
        resp, t0 = self._post_with_retries(payload, cancel_check=cancel_check, stream=True)

        def _emit_from_matches(text: str, matches: list[re.Match], count: int, last_idx: int) -> int:
            if not on_segment or count <= 0:
                return last_idx
            for mi in range(count):
                seg_idx = int(matches[mi].group(1))
                if seg_idx > last_idx:
                    end_pos = matches[mi + 1].start() if mi + 1 < len(matches) else len(text)
                    on_segment(seg_idx, text[matches[mi].end() : end_pos].strip())
                    last_idx = seg_idx
            return last_idx

        if not hasattr(resp, "iter_lines"):
            elapsed = max(0.001, time.monotonic() - t0)
            data = resp.json()
            usage = data.get("usage") or {}
            self._record_usage(usage)
            if usage.get("completion_tokens"):
                self._last_preview_tps = float(usage["completion_tokens"]) / elapsed
            first_choice = (data.get("choices") or [{}])[0] or {}
            if first_choice.get("finish_reason") == "length":
                _log_event(
                    f"[{self.engine_name}] Aviso: resposta cortada por limite de tokens (finish_reason=length)."
                )
            content = first_choice.get("message", {}).get("content", "")
            if on_segment and content:
                m_all = _find_compact_markers(content)
                _emit_from_matches(content, m_all, len(m_all), -1)
            return content

        accumulated_chunks: list[str] = []
        non_sse_lines: list[str] = []
        saw_sse = False
        warned_length = False
        last_emitted_idx = -1

        try:
            for line in resp.iter_lines():
                if cancel_check and cancel_check():
                    raise TranslationCancelled("Tradução cancelada pelo usuário.")
                if not line:
                    continue
                decoded = line.decode("utf-8", errors="replace") if isinstance(line, bytes) else str(line)
                if decoded.startswith("data:"):
                    saw_sse = True
                    data_str = decoded[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk_json = json.loads(data_str)
                        usage = chunk_json.get("usage") or {}
                        if usage:
                            self._record_usage(usage)
                        if usage.get("completion_tokens"):
                            elapsed = max(0.001, time.monotonic() - t0)
                            self._last_preview_tps = float(usage["completion_tokens"]) / elapsed
                        first_choice = (chunk_json.get("choices") or [{}])[0] or {}
                        if not warned_length and first_choice.get("finish_reason") == "length":
                            warned_length = True
                            _log_event(
                                f"[{self.engine_name}] Aviso: resposta streaming cortada por limite de tokens (finish_reason=length)."
                            )
                        delta = (first_choice.get("delta") or {}).get("content", "")
                        if delta:
                            accumulated_chunks.append(delta)
                            if on_segment and "]" in delta:
                                cur_text = "".join(accumulated_chunks)
                                m_all = _find_compact_markers(cur_text)
                                if len(m_all) > 1:
                                    last_emitted_idx = _emit_from_matches(
                                        cur_text, m_all, len(m_all) - 1, last_emitted_idx
                                    )
                    except Exception:
                        pass
                elif not saw_sse:
                    non_sse_lines.append(decoded)
        finally:
            close_fn = getattr(resp, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        accumulated = "".join(accumulated_chunks)
        if not saw_sse and non_sse_lines:
            try:
                data = json.loads("\n".join(non_sse_lines))
                first_choice = (data.get("choices") or [{}])[0] or {}
                if first_choice.get("finish_reason") == "length":
                    _log_event(
                        f"[{self.engine_name}] Aviso: resposta cortada por limite de tokens (finish_reason=length)."
                    )
                accumulated = (first_choice.get("message") or {}).get("content", "")
            except Exception:
                accumulated = "\n".join(non_sse_lines)

        if on_segment and accumulated:
            m_all = _find_compact_markers(accumulated)
            _emit_from_matches(accumulated, m_all, len(m_all), last_emitted_idx)
        return accumulated

    def _translate_group(
        self,
        group: list[str],
        cancel_check: Optional[Callable[[], bool]] = None,
        on_segment: Optional[Callable[[int, str], None]] = None,
    ) -> list[str]:
        if len(group) == 1 and getattr(self, "_qa_feedback_map", None):
            return [self._translate_single(group[0], cancel_check=cancel_check)]
        if getattr(self, "compact_format", False) and not any("[[" in txt for txt in group):
            return self._translate_group_compact(
                group,
                cancel_check=cancel_check,
                on_segment=on_segment,
            )

        context_block = _format_context_block(self, group[0])
        prompt_lines = [f'<seg id="{i}">{txt}</seg>' for i, txt in enumerate(group)]
        user_prompt = f"{context_block}" + "\n".join(prompt_lines)
        system_prompt = self._build_system_prompt(single=False, batch_texts=group)
        qa_block = _format_qa_feedback_block(self, group, mode="xml")
        if qa_block:
            system_prompt = f"{system_prompt}\n\n{qa_block}"

        parsed: dict[int, str] = {}
        try:
            raw = self._call_chat(system_prompt, user_prompt, cancel_check=cancel_check)
            cleaned = _strip_code_fences(raw)
            for match in _XML_SEG_RE.finditer(cleaned):
                seg_id = int(match.group(1))
                if 0 <= seg_id < len(group):
                    parsed[seg_id] = match.group(2).strip()
        except (TranslationCancelled, RuntimeError):
            raise
        except Exception as exc:
            _log_event(f"[{self.engine_name}] Falha na resposta em lote: {exc}")
            parsed = {}

        missing = sum(1 for idx in range(len(group)) if not (idx in parsed and parsed[idx]))
        if missing:
            _log_event(
                f"[{self.engine_name}] {missing}/{len(group)} segmento(s) fora do formato XML; recuperando individualmente..."
            )

        output: list[str] = []
        for idx, original in enumerate(group):
            if idx in parsed and parsed[idx]:
                output.append(fix_glued_punctuation(parsed[idx]))
            else:
                output.append(self._translate_single(original, cancel_check=cancel_check))
        return output

    def _translate_uncached(
        self,
        items: list[str],
        cancel_check: Optional[Callable[[], bool]] = None,
        batch_progress_cb: Optional[Callable[[int, int], None]] = None,
        on_batch_translated: Optional[Callable[[list[str], list[str]], None]] = None,
    ) -> list[str]:
        batches: list[list[str]] = []
        current_batch: list[str] = []
        current_chars = 0

        for item in items:
            item_len = len(item)
            if current_batch and (
                current_chars + item_len > self.max_batch_chars
                or len(current_batch) >= self.max_batch_items
            ):
                batches.append(current_batch)
                current_batch = []
                current_chars = 0
            current_batch.append(item)
            current_chars += item_len

        if current_batch:
            batches.append(current_batch)

        batch_results: list[Optional[list[str]]] = [None] * len(batches)
        done_items = 0
        streamed_items = 0
        prog_lock = threading.Lock()
        total_items = len(items)

        def _make_on_segment(batch_idx: int) -> Optional[Callable[[int, str], None]]:
            if not (getattr(self, "compact_format", False) and batch_progress_cb):
                return None
            seen_ids: set[int] = set()

            def _on_seg(seg_idx: int, _text: str) -> None:
                nonlocal streamed_items
                if seg_idx < 0 or seg_idx >= len(batches[batch_idx]):
                    return
                with prog_lock:
                    if seg_idx in seen_ids:
                        return
                    seen_ids.add(seg_idx)
                    streamed_items += 1
                    cur = max(done_items, min(total_items, streamed_items))
                batch_progress_cb(cur, total_items)

            return _on_seg

        if self.workers <= 1 or len(batches) <= 1:
            for idx, batch in enumerate(batches):
                if cancel_check and cancel_check():
                    raise TranslationCancelled("Tradução cancelada pelo usuário.")
                translated_group = self._translate_group(
                    batch,
                    cancel_check=cancel_check,
                    on_segment=_make_on_segment(idx),
                )
                batch_results[idx] = translated_group
                if on_batch_translated:
                    on_batch_translated(batch, translated_group)
                with prog_lock:
                    done_items += len(batch)
                    streamed_items = max(streamed_items, done_items)
                    cur = max(done_items, min(total_items, streamed_items))
                if batch_progress_cb:
                    batch_progress_cb(cur, total_items)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as executor:
                future_to_idx = {
                    executor.submit(
                        self._translate_group,
                        batch,
                        cancel_check,
                        _make_on_segment(idx),
                    ): idx
                    for idx, batch in enumerate(batches)
                }
                for future in concurrent.futures.as_completed(future_to_idx):
                    if cancel_check and cancel_check():
                        for pending in future_to_idx:
                            pending.cancel()
                        raise TranslationCancelled("Tradução cancelada pelo usuário.")
                    idx = future_to_idx[future]
                    translated_group = future.result()
                    batch_results[idx] = translated_group
                    if on_batch_translated:
                        on_batch_translated(batches[idx], translated_group)
                    with prog_lock:
                        done_items += len(batches[idx])
                        streamed_items = max(streamed_items, done_items)
                        cur = max(done_items, min(total_items, streamed_items))
                    if batch_progress_cb:
                        batch_progress_cb(cur, total_items)

        output: list[str] = []
        for sub in batch_results:
            if sub:
                output.extend(sub)
        return output


class GoogleBatchTranslator(BaseTranslator):
    """Free Google Translate engine via dual endpoint (batchexecute RPC + GTX) with rate-control."""

    engine_name = "google"
    preferred_group_size = 320
    BATCHEXECUTE_URLS = (
        "https://translate.google.com/_/TranslateWebserverUi/data/batchexecute",
        "https://translate.google.com.br/_/TranslateWebserverUi/data/batchexecute",
    )
    GTX_URL = "https://translate.googleapis.com/translate_a/single"
    MAX_BATCH_CHARS = 4500
    MAX_BATCH_ITEMS = 40
    MAX_WORKERS = 4
    DELIMITER = "\n[[[987]]]\n"

    _consecutive_429: int = 0
    _last_429_ts: float = 0.0
    _rate_lock = threading.Lock()

    @classmethod
    def _record_429(cls) -> None:
        with cls._rate_lock:
            cls._consecutive_429 += 1
            cls._last_429_ts = time.monotonic()
            count = cls._consecutive_429
        if count >= 3:
            delay = min(40.0, 10.0 * (2 ** min(count - 3, 2)))
            _log_event(f"[google] {count} erros 429 consecutivos. Reduzindo concorrência para 1 e aguardando {delay:.1f}s...")
            time.sleep(delay)

    @classmethod
    def _record_success(cls) -> None:
        with cls._rate_lock:
            if cls._consecutive_429 > 0 and (time.monotonic() - cls._last_429_ts > 60):
                cls._consecutive_429 = 0

    @classmethod
    def _current_workers(cls) -> int:
        with cls._rate_lock:
            if cls._consecutive_429 >= 3:
                if time.monotonic() - cls._last_429_ts > 300:  # 5 min reset
                    cls._consecutive_429 = 0
                    return cls.MAX_WORKERS
                return 1
            return cls.MAX_WORKERS

    LANG_MAP = {
        "auto": "auto",
        "automático": "auto",
        "português do brasil": "pt",
        "português (brasil)": "pt",
        "portuguese": "pt",
        "pt-br": "pt",
        "pt": "pt",
        "inglês": "en",
        "english": "en",
        "en": "en",
        "espanhol": "es",
        "spanish": "es",
        "es": "es",
        "francês": "fr",
        "french": "fr",
        "fr": "fr",
        "alemão": "de",
        "german": "de",
        "de": "de",
        "italiano": "it",
        "italian": "it",
        "it": "it",
        "japonês": "ja",
        "japanese": "ja",
        "ja": "ja",
        "chinês": "zh-CN",
        "chinese": "zh-CN",
        "zh": "zh-CN",
        "zh-cn": "zh-CN",
        "coreano": "ko",
        "korean": "ko",
        "ko": "ko",
        "russo": "ru",
        "russian": "ru",
        "ru": "ru",
    }

    _PTBR_M_TO_F = {
        "o": "a", "os": "as",
        "do": "da", "dos": "das",
        "no": "na", "nos": "nas",
        "ao": "à", "aos": "às",
        "pelo": "pela", "pelos": "pelas",
        "um": "uma", "uns": "umas",
        "este": "esta", "esse": "essa", "aquele": "aquela",
    }
    _PTBR_F_TO_M = {
        "a": "o", "as": "os",
        "da": "do", "das": "dos",
        "na": "no", "nas": "nos",
        "à": "ao", "às": "aos",
        "pela": "pelo", "pelas": "pelos",
        "uma": "um", "umas": "uns",
        "esta": "este", "essa": "esse", "aquela": "aquele",
    }

    _PTBR_M_TO_F_ALT = "|".join(sorted(_PTBR_M_TO_F.keys(), key=len, reverse=True))
    _PTBR_F_TO_M_ALT = "|".join(sorted(_PTBR_F_TO_M.keys(), key=len, reverse=True))
    _PTBR_DET_RE_CACHE: dict[tuple[str, str], re.Pattern] = {}

    @classmethod
    def _apply_ptbr_gender_agreement(
        cls,
        text: str,
        token_pattern: str,
        target_term: str,
        gender: str,
    ) -> str:
        """Adjust immediately preceding PT-BR determiner/article to match target term's gender."""
        mapping = cls._PTBR_M_TO_F if gender == "f" else (cls._PTBR_F_TO_M if gender == "m" else None)
        if not mapping:
            return re.sub(token_pattern, target_term, text, flags=re.IGNORECASE)

        cache_key = (gender, token_pattern)
        det_re = cls._PTBR_DET_RE_CACHE.get(cache_key)
        if det_re is None:
            words_alt = cls._PTBR_M_TO_F_ALT if gender == "f" else cls._PTBR_F_TO_M_ALT
            det_re = re.compile(
                rf"(?<![A-Za-zÀ-ÖØ-öø-ÿ])({words_alt})(\s+){token_pattern}",
                flags=re.IGNORECASE,
            )
            cls._PTBR_DET_RE_CACHE[cache_key] = det_re

        def _fix_det(match: re.Match) -> str:
            det = match.group(1)
            ws = match.group(2)
            replacement = mapping.get(det.lower(), det)
            if det.isupper():
                replacement = replacement.upper()
            elif det[0].isupper():
                replacement = replacement[0].upper() + replacement[1:]
            return f"{replacement}{ws}{target_term}"

        text = det_re.sub(_fix_det, text)
        return re.sub(token_pattern, target_term, text, flags=re.IGNORECASE)

    def _protect_keep_terms(self, text: str, keep_entries: list[GlossaryEntry]) -> tuple[str, dict[int, str]]:
        """Protect strategy='keep' terms with ⟦ZQX{idx}⟧ tokens.

        Candidate probe selected ⟦ZQX{n}⟧ (Unicode white square brackets) as it
        reliably survives Google Translate unaltered without being stripped or translated.
        """
        token_map: dict[int, str] = {}
        sorted_entries = sorted(keep_entries, key=lambda e: len(e.source), reverse=True)
        for idx, entry in enumerate(sorted_entries):
            pattern = re.compile(r"\b" + re.escape(entry.source) + r"\b", re.IGNORECASE)
            if pattern.search(text):
                token = f"⟦ZQX{idx}⟧"
                text = pattern.sub(token, text)
                token_map[idx] = entry.source
        return text, token_map

    def _restore_keep_tokens(self, text: str, token_map: dict[int, str]) -> tuple[str, bool]:
        """Restore tokens using tolerant regex. Returns (restored_text, all_found)."""
        all_ok = True
        for idx, orig_term in token_map.items():
            pattern = re.compile(r"⟦\s*ZQX\s*" + str(idx) + r"\s*⟧", re.IGNORECASE)
            if pattern.search(text):
                text = pattern.sub(orig_term, text)
            else:
                all_ok = False
        return text, all_ok

    @staticmethod
    def _term_pattern(source: str) -> re.Pattern:
        """Match single capitalized words case-sensitively to avoid clobbering common lowercase nouns."""
        clean = (source or "").strip()
        flags = 0 if (" " not in clean and clean[:1].isupper()) else re.IGNORECASE
        return re.compile(r"\b" + re.escape(clean) + r"\b", flags)

    def _protect_translate_terms(
        self,
        text: str,
        translate_entries: list[GlossaryEntry],
    ) -> tuple[str, dict[int, GlossaryEntry]]:
        """Protect strategy='translate'/'adapt' terms with ⟦ZQY{idx}⟧ so Google doesn't mistranslate them."""
        token_map: dict[int, GlossaryEntry] = {}
        sorted_entries = sorted(translate_entries, key=lambda e: len(e.source), reverse=True)
        for idx, entry in enumerate(sorted_entries):
            if not entry.source or not entry.target or entry.source.lower() == entry.target.lower():
                continue
            pattern = self._term_pattern(entry.source)
            if pattern.search(text):
                token = f"⟦ZQY{idx}⟧"
                text = pattern.sub(token, text)
                token_map[idx] = entry
        return text, token_map

    def _restore_translate_tokens(
        self,
        text: str,
        token_map: dict[int, GlossaryEntry],
    ) -> tuple[str, bool]:
        """Restore ⟦ZQY{idx}⟧ tokens to target terms, applying PT-BR gender agreement when configured."""
        all_ok = True
        for idx, entry in token_map.items():
            tok_pat = r"⟦\s*ZQY\s*" + str(idx) + r"\s*⟧"
            if re.search(tok_pat, text, flags=re.IGNORECASE):
                if self.tgt_code == "pt" and entry.gender in ("m", "f"):
                    text = self._apply_ptbr_gender_agreement(text, tok_pat, entry.target, entry.gender)
                else:
                    text = re.sub(tok_pat, entry.target, text, flags=re.IGNORECASE)
            else:
                all_ok = False
        return text, all_ok

    def __init__(
        self,
        source_lang: str = "auto",
        target_lang: str = "pt-BR",
        glossary: str | Glossary = "",
        cache: Optional[TranslationCache] = None,
        editorial_ptbr: bool = False,
    ) -> None:
        super().__init__(
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            cache=cache,
            editorial_ptbr=editorial_ptbr,
        )
        self.src_code = self._normalize_lang(source_lang, default="auto")
        self.tgt_code = self._normalize_lang(target_lang, default="pt")
        self._thread_local = threading.local()
        self._compiled_glossary_sig: Any = None
        self._compiled_keep: list[tuple[int, str, str, re.Pattern, re.Pattern]] = []
        self._compiled_translate: list[tuple[int, GlossaryEntry, str, re.Pattern, re.Pattern, str]] = []

    def _get_compiled_glossary(
        self,
    ) -> tuple[
        list[tuple[int, str, str, re.Pattern, re.Pattern]],
        list[tuple[int, GlossaryEntry, str, re.Pattern, re.Pattern, str]],
    ]:
        entries = self.glossary_obj.entries if self.glossary_obj else []
        if not entries:
            return [], []
        sig = tuple((e.source, e.target, e.strategy, e.gender) for e in entries)
        if self._compiled_glossary_sig == sig:
            return self._compiled_keep, self._compiled_translate

        keep_sorted = sorted(
            (e for e in entries if e.strategy == "keep" and e.source),
            key=lambda e: len(e.source),
            reverse=True,
        )
        compiled_keep = [
            (
                idx,
                e.source,
                e.source.lower(),
                re.compile(r"\b" + re.escape(e.source) + r"\b", re.IGNORECASE),
                re.compile(r"⟦\s*ZQX\s*" + str(idx) + r"\s*⟧", re.IGNORECASE),
            )
            for idx, e in enumerate(keep_sorted)
        ]

        trans_sorted = sorted(
            (
                e
                for e in entries
                if e.strategy in ("translate", "adapt")
                and e.source
                and e.target
                and e.source.lower() != e.target.lower()
            ),
            key=lambda e: len(e.source),
            reverse=True,
        )
        compiled_trans = []
        for idx, e in enumerate(trans_sorted):
            tok_pat = r"⟦\s*ZQY\s*" + str(idx) + r"\s*⟧"
            compiled_trans.append(
                (
                    idx,
                    e,
                    e.source.lower(),
                    self._term_pattern(e.source),
                    re.compile(tok_pat, re.IGNORECASE),
                    tok_pat,
                )
            )

        self._compiled_keep = compiled_keep
        self._compiled_translate = compiled_trans
        self._compiled_glossary_sig = sig
        return compiled_keep, compiled_trans

    def _get_session(self) -> requests.Session:
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = _make_session(pool_size=max(12, self.MAX_WORKERS * 3))
            sess.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"})
            self._thread_local.session = sess
        return sess

    @property
    def model_id(self) -> str:
        return f"google:{self.src_code}->{self.tgt_code}"

    def translate_batch(
        self,
        texts: list[str],
        cancel_check: Optional[Callable[[], bool]] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> list[str]:
        """Translate, then clean typical Google artifacts (also repairs older cached entries)."""
        results = super().translate_batch(texts, cancel_check=cancel_check, progress_cb=progress_cb)
        cleaned: list[str] = []
        for src, dst in zip(texts, results):
            if dst and dst is not src and dst != src:
                dst = fix_glued_punctuation(dst)
                dst = normalize_quotes_like_source(src, dst)
            cleaned.append(dst)
        return cleaned

    @classmethod
    def _normalize_lang(cls, lang: str, default: str) -> str:
        if not lang:
            return default
        key = lang.strip().lower()
        return cls.LANG_MAP.get(key, lang.strip())

    @staticmethod
    def _join_batchexecute_sentences(sents: list) -> str:
        """Join batchexecute sentence chunks, restoring the inter-sentence spaces.

        Unlike the GTX endpoint, batchexecute strips the trailing space of each
        sentence and instead flags (index 2 == True) sentences that were preceded
        by a space in the source text.
        """
        out: list[str] = []
        for s in sents:
            if not (isinstance(s, list) and s and s[0]):
                continue
            needs_space = len(s) > 2 and s[2] is True
            if out and needs_space and not out[-1][-1:].isspace() and not s[0][:1].isspace():
                out.append(" ")
            out.append(s[0])
        return "".join(out)

    def _request_batchexecute(self, payload: str, url_idx: int = 0) -> Optional[str]:
        sess = self._get_session()
        url = self.BATCHEXECUTE_URLS[url_idx % len(self.BATCHEXECUTE_URLS)]
        inner_arg = json.dumps([[payload, self.src_code, self.tgt_code, True], [None]], ensure_ascii=False)
        outer_req = json.dumps([[["MkEWBc", inner_arg, None, "generic"]]], ensure_ascii=False)
        resp = sess.post(
            url,
            data={"f.req": outer_req},
            timeout=15,
        )
        if resp.status_code == 429:
            self._record_429()
        resp.raise_for_status()
        for line in resp.text.splitlines():
            if "MkEWBc" not in line:
                continue
            outer = json.loads(line)
            if (
                not isinstance(outer, list)
                or not outer
                or not isinstance(outer[0], list)
                or len(outer[0]) < 3
                or not outer[0][2]
            ):
                continue
            inner = json.loads(outer[0][2])
            sents = inner[1][0][0][5]
            translated = self._join_batchexecute_sentences(sents)
            if translated:
                return translated
        return None

    def _request_gtx(self, payload: str) -> Optional[str]:
        sess = self._get_session()
        resp = sess.post(
            self.GTX_URL,
            params={
                "client": "gtx",
                "sl": self.src_code,
                "tl": self.tgt_code,
                "dt": "t",
            },
            data={"q": payload},
            timeout=15,
        )
        if resp.status_code == 429:
            self._record_429()
        resp.raise_for_status()
        data = resp.json()
        chunks = data[0] if isinstance(data, list) and data else []
        translated = "".join(
            part[0] for part in chunks if isinstance(part, list) and part and part[0]
        )
        return translated or None

    def _request_google(self, payload: str) -> str:
        transports = [
            ("batchexecute-com", lambda: self._request_batchexecute(payload, 0)),
            ("gtx", lambda: self._request_gtx(payload)),
            ("batchexecute-br", lambda: self._request_batchexecute(payload, 1)),
            ("gtx-retry", lambda: self._request_gtx(payload)),
        ]
        for attempt, (name, fn) in enumerate(transports):
            try:
                translated = fn()
                if translated:
                    self._record_success()
                    return translated
            except requests.HTTPError as exc:
                is_429 = exc.response is not None and exc.response.status_code == 429
                if is_429:
                    self._record_429()
                _log_event(f"[google:{name}] tentativa {attempt + 1}/4 falhou ({exc.__class__.__name__}: {exc})")
                if attempt < len(transports) - 1:
                    time.sleep((1.2 if is_429 else 0.4) * (attempt + 1))
            except Exception as exc:
                _log_event(f"[google:{name}] tentativa {attempt + 1}/4 falhou ({exc.__class__.__name__}: {exc})")
                if attempt < len(transports) - 1:
                    time.sleep(0.4 * (attempt + 1))
        _log_event(f"[google] todas as tentativas falharam para lote de {len(payload)} chars; mantendo texto original sem cachear.")
        return payload

    def _translate_group(
        self,
        group: list[str],
        cancel_check: Optional[Callable[[], bool]] = None,
        allow_protection: bool = True,
    ) -> list[str]:
        if cancel_check and cancel_check():
            raise TranslationCancelled("Tradução cancelada pelo usuário.")

        compiled_keep, compiled_trans = self._get_compiled_glossary()
        active_keep = compiled_keep if allow_protection else []
        active_trans_protect = compiled_trans if allow_protection else []
        has_glossary = bool(active_keep or compiled_trans)

        # Apply token protection to keep and translate/adapt entries using precompiled patterns
        protected_group: list[str] = []
        keep_maps: list[list[tuple[str, re.Pattern]]] = []
        trans_maps: list[list[tuple[GlossaryEntry, re.Pattern, str]]] = []
        if has_glossary:
            for s in group:
                p_text = s
                k_list: list[tuple[str, re.Pattern]] = []
                t_list: list[tuple[GlossaryEntry, re.Pattern, str]] = []
                if active_keep:
                    p_low = p_text.lower()
                    for idx, src_term, src_low, prot_re, rest_re in active_keep:
                        if src_low in p_low and prot_re.search(p_text):
                            p_text = prot_re.sub(f"⟦ZQX{idx}⟧", p_text)
                            p_low = p_text.lower()
                            k_list.append((src_term, rest_re))
                if active_trans_protect:
                    p_low = p_text.lower()
                    for idx, entry, src_low, prot_re, rest_re, tok_pat in active_trans_protect:
                        if src_low in p_low and prot_re.search(p_text):
                            p_text = prot_re.sub(f"⟦ZQY{idx}⟧", p_text)
                            p_low = p_text.lower()
                            t_list.append((entry, rest_re, tok_pat))
                protected_group.append(p_text)
                keep_maps.append(k_list)
                trans_maps.append(t_list)
        else:
            protected_group = list(group)

        if len(group) == 1:
            raw_res = [self._request_google(protected_group[0])]
        else:
            joined = self.DELIMITER.join(protected_group)
            translated = self._request_google(joined)
            if translated == joined:
                raw_res = list(protected_group)
            else:
                parts = _GOOGLE_DELIM_SPLIT_RE.split(translated)
                if len(parts) == len(group):
                    raw_res = [p.strip() if p.strip() else orig for p, orig in zip(parts, protected_group)]
                else:
                    mid = len(group) // 2
                    return self._translate_group(
                        group[:mid], cancel_check=cancel_check, allow_protection=allow_protection
                    ) + self._translate_group(
                        group[mid:], cancel_check=cancel_check, allow_protection=allow_protection
                    )

        if not has_glossary:
            return [
                normalize_quotes_like_source(orig_text, fix_glued_punctuation(seg_res))
                if (seg_res and seg_res != orig_text)
                else seg_res
                for orig_text, seg_res in zip(group, raw_res)
            ]

        # Restore translate tokens BEFORE keep tokens so translate sub-words can NEVER clobber keep names
        final_group: list[str] = []
        for i, text in enumerate(raw_res):
            k_list = keep_maps[i]
            t_list = trans_maps[i]
            orig_text = group[i]
            seg_res = text
            lost_token = False

            if k_list:
                for _src_term, rest_re in k_list:
                    if not rest_re.search(seg_res):
                        lost_token = True
                        break
            if t_list and not lost_token:
                for entry, rest_re, tok_pat in t_list:
                    if rest_re.search(seg_res):
                        if self.tgt_code == "pt" and entry.gender in ("m", "f"):
                            seg_res = self._apply_ptbr_gender_agreement(seg_res, tok_pat, entry.target, entry.gender)
                        else:
                            seg_res = rest_re.sub(entry.target, seg_res)
                    else:
                        lost_token = True
                        break

            if lost_token:
                _log_event("[google:glossary] Token de proteção perdido no segmento. Retraduzindo sem proteção...")
                seg_res = self._request_google(orig_text)
                temp_k_list: list[tuple[str, re.Pattern]] = []
                if active_keep:
                    seg_low = seg_res.lower()
                    for idx, src_term, src_low, prot_re, rest_re in active_keep:
                        if src_low in seg_low and prot_re.search(seg_res):
                            seg_res = prot_re.sub(f"⟦ZQX{idx}⟧", seg_res)
                            seg_low = seg_res.lower()
                            temp_k_list.append((src_term, rest_re))
                if compiled_trans:
                    seg_low = seg_res.lower()
                    for _idx, entry, src_low, prot_re, _rest_re, _tok_pat in compiled_trans:
                        if src_low in seg_low and prot_re.search(seg_res):
                            seg_res = prot_re.sub(entry.target, seg_res)
                            seg_low = seg_res.lower()
                for src_term, rest_re in temp_k_list:
                    seg_res = rest_re.sub(src_term, seg_res)
            else:
                if compiled_trans:
                    seg_low = seg_res.lower()
                    for _idx, entry, src_low, prot_re, _rest_re, _tok_pat in compiled_trans:
                        if src_low in seg_low and prot_re.search(seg_res):
                            seg_res = prot_re.sub(entry.target, seg_res)
                            seg_low = seg_res.lower()
                for src_term, rest_re in k_list:
                    seg_res = rest_re.sub(src_term, seg_res)

            if seg_res and seg_res != orig_text:
                seg_res = fix_glued_punctuation(seg_res)
                seg_res = normalize_quotes_like_source(orig_text, seg_res)

            final_group.append(seg_res)

        return final_group

    def _translate_uncached(
        self,
        items: list[str],
        cancel_check: Optional[Callable[[], bool]] = None,
        batch_progress_cb: Optional[Callable[[int, int], None]] = None,
        on_batch_translated: Optional[Callable[[list[str], list[str]], None]] = None,
    ) -> list[str]:
        batches: list[list[str]] = []
        current_batch: list[str] = []
        current_chars = 0

        for item in items:
            item_len = len(item)
            if current_batch and (
                current_chars + item_len > self.MAX_BATCH_CHARS
                or len(current_batch) >= self.MAX_BATCH_ITEMS
            ):
                batches.append(current_batch)
                current_batch = []
                current_chars = 0
            current_batch.append(item)
            current_chars += item_len

        if current_batch:
            batches.append(current_batch)

        batch_results: list[Optional[list[str]]] = [None] * len(batches)
        done_items = 0
        total_items = len(items)

        current_workers = self._current_workers()
        with concurrent.futures.ThreadPoolExecutor(max_workers=current_workers) as executor:
            future_to_idx = {
                executor.submit(self._translate_group, batch, cancel_check): idx
                for idx, batch in enumerate(batches)
            }
            for future in concurrent.futures.as_completed(future_to_idx):
                if cancel_check and cancel_check():
                    for pending in future_to_idx:
                        pending.cancel()
                    raise TranslationCancelled("Tradução cancelada pelo usuário.")
                idx = future_to_idx[future]
                translated_group = future.result()
                batch_results[idx] = translated_group
                if on_batch_translated:
                    on_batch_translated(batches[idx], translated_group)
                done_items += len(batches[idx])
                if batch_progress_cb:
                    batch_progress_cb(done_items, total_items)

        output: list[str] = []
        for sub in batch_results:
            if sub:
                output.extend(sub)
        return output


class HybridTranslator(BaseTranslator):
    """Hybrid translation engine: Google Translate draft + LLM contextual revision."""

    engine_name = "hybrid"

    def __init__(
        self,
        reviewer_profile: Any,
        source_lang: str = "auto",
        target_lang: str = "Português do Brasil",
        glossary: str | Glossary = "",
        cache: Optional[TranslationCache] = None,
        editorial_ptbr: bool = False,
        use_context: bool = True,
    ) -> None:
        super().__init__(
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            cache=cache,
            editorial_ptbr=editorial_ptbr,
        )
        self.reviewer_profile = reviewer_profile
        self.use_context = bool(use_context)
        raw_model = getattr(reviewer_profile, "model", "default")
        self.google = GoogleBatchTranslator(
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            cache=cache,
            editorial_ptbr=False,
        )
        self.reviewer = OpenAICompatibleTranslator(
            base_url=getattr(reviewer_profile, "base_url", "http://localhost:11434/v1"),
            api_key=reviewer_profile.get_api_key() if hasattr(reviewer_profile, "get_api_key") else "",
            model=raw_model,
            temperature=getattr(reviewer_profile, "temperature", 0.2),
            workers=getattr(reviewer_profile, "workers", 2),
            max_batch_chars=getattr(reviewer_profile, "max_batch_chars", 2800),
            max_batch_items=getattr(reviewer_profile, "max_batch_items", 16),
            timeout=getattr(reviewer_profile, "timeout", 180),
            use_context=use_context,
            cache=None,
            editorial_ptbr=False,
            reasoning_effort=getattr(reviewer_profile, "reasoning_effort", ""),
        )
        self.reviewer_model = self.reviewer.model
        self.preferred_group_size = max(
            64,
            self.reviewer.max_batch_items * max(1, self.reviewer.workers) * 2,
        )

    @property
    def model_id(self) -> str:
        return f"google+{self.reviewer_model}"

    def get_usage_summary(self) -> dict[str, int]:
        return self.reviewer.get_usage_summary()

    def _build_review_system_prompt(self, src_texts: list[str]) -> str:
        glossary_block = ""
        if src_texts:
            rel = self.glossary_obj.relevant_for_batch(src_texts)
            block = self.glossary_obj.to_prompt_block(rel)
            if block:
                glossary_block = f"\nGlossary / specific terminology rules (follow strictly):\n{block}\n"
        elif not self.glossary_obj.is_empty():
            block = self.glossary_obj.to_prompt_block()
            if block:
                glossary_block = f"\nGlossary / specific terminology rules (follow strictly):\n{block}\n"
        elif self.glossary.strip():
            glossary_block = (
                "\nGlossary / specific terminology rules (follow strictly):\n"
                f"{self.glossary.strip()}\n"
            )

        return (
            "You are a literary translation editor. Refine each <draft> translation of <src> into natural, "
            f"fluent {self.target_lang} with minimal edits, fixing phrasing and agreement while preserving "
            "glossary terms and inline tags (<t0>, </t0>, <br0/>).\n"
            'Output ONLY <seg id="N">revised text</seg> blocks. No markdown fences.'
            f"{glossary_block}"
        )

    def _review_group(
        self,
        group: list[tuple[str, str]],
        raise_on_fatal: bool = False,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> tuple[list[str], set[int]]:
        context_block = _format_context_block(self, group[0][0]) if group else ""
        prompt_lines = [
            f'<seg id="{i}"><src>{src}</src><draft>{draft}</draft></seg>'
            for i, (src, draft) in enumerate(group)
        ]
        user_prompt = f"{context_block}" + "\n".join(prompt_lines)
        src_items = [src for src, _ in group]
        system_prompt = self._build_review_system_prompt(src_items)
        qa_block = _format_qa_feedback_block(self, src_items, mode="xml")
        if qa_block:
            system_prompt = f"{system_prompt}\n\n{qa_block}"

        parsed: dict[int, str] = {}
        try:
            raw = self.reviewer._call_chat(system_prompt, user_prompt, cancel_check=cancel_check)
            clean = _strip_code_fences(raw)
            for match in _XML_SEG_RE.finditer(clean):
                idx = int(match.group(1))
                if 0 <= idx < len(group):
                    parsed[idx] = match.group(2).strip()
        except TranslationCancelled:
            raise
        except RuntimeError as exc:
            if raise_on_fatal:
                raise
            _log_event(f"[hybrid] Falha na revisão por IA ({exc}). Mantendo rascunho do Google sem gravar no cache híbrido.")
            parsed = {}
        except Exception as exc:
            _log_event(f"[hybrid] Falha na revisão por IA ({exc}). Mantendo rascunho do Google sem gravar no cache híbrido.")
            parsed = {}

        output: list[str] = []
        fallback_indices: set[int] = set()
        for i, (_src, draft) in enumerate(group):
            if i in parsed and parsed[i]:
                output.append(fix_glued_punctuation(parsed[i]))
            else:
                output.append(draft)
                fallback_indices.add(i)
        return output, fallback_indices

    def _translate_uncached(
        self,
        items: list[str],
        cancel_check: Optional[Callable[[], bool]] = None,
        batch_progress_cb: Optional[Callable[[int, int], None]] = None,
        on_batch_translated: Optional[Callable[[list[str], list[str]], None]] = None,
    ) -> list[str]:
        drafts = self.google.translate_batch(items, cancel_check=cancel_check)

        pairs = list(zip(items, drafts))
        max_items = max(1, min(32, getattr(self.reviewer, "max_batch_items", 16)))
        max_chars = max(800, int(getattr(self.reviewer, "max_batch_chars", 2800) * 0.75))

        sub_batches: list[list[tuple[str, str]]] = []
        current_chunk: list[tuple[str, str]] = []
        current_chars = 0
        for pair in pairs:
            pair_len = len(pair[0]) + len(pair[1])
            if current_chunk and (current_chars + pair_len > max_chars or len(current_chunk) >= max_items):
                sub_batches.append(current_chunk)
                current_chunk = []
                current_chars = 0
            current_chunk.append(pair)
            current_chars += pair_len
        if current_chunk:
            sub_batches.append(current_chunk)

        if not sub_batches:
            return []

        if not hasattr(self, "_skip_cache_cores"):
            self._skip_cache_cores = set()
        skip_lock = threading.Lock()
        batch_results: list[Optional[list[str]]] = [None] * len(sub_batches)
        done_items = 0
        total_items = len(items)

        def _handle_chunk_result(sub_idx: int, chunk: list[tuple[str, str]], reviewed: list[str], fb_indices: set[int]) -> None:
            nonlocal done_items
            batch_results[sub_idx] = reviewed
            if fb_indices:
                with skip_lock:
                    for fi in fb_indices:
                        self._skip_cache_cores.add(chunk[fi][0])
            if on_batch_translated:
                on_batch_translated([p[0] for p in chunk], reviewed)
            done_items += len(chunk)
            if batch_progress_cb:
                batch_progress_cb(done_items, total_items)

        rev_workers = max(1, getattr(self.reviewer, "workers", 1))
        if rev_workers <= 1 or len(sub_batches) <= 1:
            for sub_idx, chunk in enumerate(sub_batches):
                if cancel_check and cancel_check():
                    raise TranslationCancelled("Tradução cancelada pelo usuário.")
                reviewed, fb_indices = self._review_group(
                    chunk,
                    raise_on_fatal=(sub_idx == 0),
                    cancel_check=cancel_check,
                )
                _handle_chunk_result(sub_idx, chunk, reviewed, fb_indices)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=rev_workers) as executor:
                future_to_idx = {
                    executor.submit(
                        self._review_group,
                        chunk,
                        sub_idx == 0,
                        cancel_check,
                    ): sub_idx
                    for sub_idx, chunk in enumerate(sub_batches)
                }
                for future in concurrent.futures.as_completed(future_to_idx):
                    if cancel_check and cancel_check():
                        for pending in future_to_idx:
                            pending.cancel()
                        raise TranslationCancelled("Tradução cancelada pelo usuário.")
                    sub_idx = future_to_idx[future]
                    reviewed, fb_indices = future.result()
                    _handle_chunk_result(sub_idx, sub_batches[sub_idx], reviewed, fb_indices)

        results: list[str] = []
        for sub in batch_results:
            if sub:
                results.extend(sub)
        return results


def build_translator(
    engine: str,
    source_lang: str = "auto",
    target_lang: str = "Português do Brasil",
    ollama_url: str = OllamaTranslator.DEFAULT_URL,
    ollama_model: str = "qwen2.5:7b",
    lmstudio_url: str = LMStudioTranslator.DEFAULT_URL,
    lmstudio_model: str = "local-model",
    glossary: str | Glossary = "",
    cache: Optional[TranslationCache] = None,
    openai_base_url: str = "http://localhost:11434/v1",
    openai_api_key: str = "",
    openai_model: str = "default",
    openai_temperature: float = 0.2,
    openai_workers: int = 1,
    openai_cache_namespace: str = "openai",
    provider_profile: Any = None,
    editorial_ptbr: bool = False,
    use_context: bool = True,
    compact_format: Optional[bool] = None,
) -> BaseTranslator:
    """Factory to instantiate the requested translator engine."""
    if engine == "hybrid":
        if provider_profile is None:
            from providers import load_profiles
            profs = load_profiles()
            provider_profile = profs[0] if profs else None
        return HybridTranslator(
            reviewer_profile=provider_profile,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            cache=cache,
            editorial_ptbr=editorial_ptbr,
            use_context=use_context,
        )
    if engine == "local_llm" and provider_profile is None:
        from providers import get_profile_by_id, load_profiles
        provider_profile = get_profile_by_id("ollama_local") or (load_profiles()[0] if load_profiles() else None)
    if provider_profile is not None:
        from providers import is_ollama_profile

        compact_fmt = (
            compact_format
            if compact_format is not None
            else getattr(provider_profile, "compact_format", False)
        )
        if is_ollama_profile(provider_profile):
            ol_base = (provider_profile.base_url or OllamaTranslator.DEFAULT_URL).strip().rstrip("/")
            if ol_base.endswith("/v1"):
                ol_base = ol_base[:-3]
            return OllamaTranslator(
                model=provider_profile.model or ollama_model,
                base_url=ol_base,
                source_lang=source_lang,
                target_lang=target_lang,
                glossary=glossary,
                cache=cache,
                timeout=getattr(provider_profile, "timeout", 180),
                editorial_ptbr=editorial_ptbr,
                use_context=use_context,
                compact_format=compact_fmt,
                max_batch_chars=getattr(provider_profile, "max_batch_chars", 3200),
                max_batch_items=getattr(provider_profile, "max_batch_items", 20),
            )
        return OpenAICompatibleTranslator(
            base_url=provider_profile.base_url,
            api_key=provider_profile.get_api_key(),
            model=provider_profile.model,
            temperature=provider_profile.temperature,
            workers=provider_profile.workers,
            max_batch_chars=provider_profile.max_batch_chars,
            max_batch_items=provider_profile.max_batch_items,
            timeout=provider_profile.timeout,
            cache_namespace=provider_profile.cache_namespace,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            cache=cache,
            use_context=use_context,
            editorial_ptbr=editorial_ptbr,
            compact_format=compact_fmt,
            reasoning_effort=getattr(provider_profile, "reasoning_effort", ""),
        )
    if engine in ("openai_compat", "openai"):
        return OpenAICompatibleTranslator(
            base_url=openai_base_url,
            api_key=openai_api_key,
            model=openai_model,
            temperature=openai_temperature,
            workers=openai_workers,
            cache_namespace=openai_cache_namespace,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            cache=cache,
            use_context=use_context,
            editorial_ptbr=editorial_ptbr,
            compact_format=bool(compact_format) if compact_format is not None else False,
        )
    if engine == "ollama":
        return OllamaTranslator(
            model=ollama_model,
            base_url=ollama_url,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            cache=cache,
            editorial_ptbr=editorial_ptbr,
            use_context=use_context,
            compact_format=True if compact_format is None else bool(compact_format),
        )
    if engine == "lmstudio":
        return LMStudioTranslator(
            model=lmstudio_model,
            base_url=lmstudio_url,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            cache=cache,
            editorial_ptbr=editorial_ptbr,
            use_context=use_context,
            compact_format=True if compact_format is None else bool(compact_format),
        )
    if engine == "google":
        return GoogleBatchTranslator(
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            cache=cache,
            editorial_ptbr=editorial_ptbr,
        )
    raise ValueError(f"Motor de tradução desconhecido: {engine}")
