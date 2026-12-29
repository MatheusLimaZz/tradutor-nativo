"""Background Qt workers for translation, QA, preview, estimation, model discovery, and Calibre."""

from __future__ import annotations

import sys
import threading
import time
from typing import Any, Optional

from PySide6.QtCore import QObject, QThread, Signal

from book_analyzer import analyze_book, auto_generate_book_glossary, classify_terms_with_llm
from glossary import Glossary, load_book_glossary
from job_store import JobStore, compute_file_hash
from mobi_processor import add_book_to_calibre, find_ebook_convert
from pipeline import estimate_translation_workload, export_partial, translate_book
from providers import ProviderProfile, discover_local_servers
from qa import check_segment, run_qa_batch
from translator_engine import (
    BaseTranslator,
    HybridTranslator,
    LMStudioTranslator,
    OllamaTranslator,
    OpenAICompatibleTranslator,
    TranslationCache,
    TranslationCancelled,
    _split_outer_whitespace,
    build_translator,
    register_log_listener,
    unregister_log_listener,
)


def _resolve_build_translator():
    facade = sys.modules.get("native_app")
    if facade is not None and hasattr(facade, "build_translator"):
        return facade.build_translator
    return build_translator


def _build_translator_from_settings(
    settings: dict[str, Any],
    cache: TranslationCache,
) -> BaseTranslator:
    """Construct a translator instance from a translation settings snapshot."""
    builder = _resolve_build_translator()
    return builder(
        engine=settings["engine"],
        source_lang=settings["source_lang"],
        target_lang=settings["target_lang"],
        ollama_url=settings.get("ollama_url", OllamaTranslator.DEFAULT_URL),
        ollama_model=settings.get("ollama_model", "qwen2.5:7b"),
        lmstudio_url=settings.get("lmstudio_url", LMStudioTranslator.DEFAULT_URL),
        lmstudio_model=settings.get("lmstudio_model", "local-model"),
        glossary=settings.get("glossary", ""),
        cache=cache,
        provider_profile=settings.get("provider_profile"),
        editorial_ptbr=settings.get("editorial_ptbr", False),
        use_context=settings.get("use_context", True),
    )


class StatusWorker(QObject):
    status_ready = Signal(dict)

    def __init__(self, ollama_url: str, lmstudio_url: str, cache: TranslationCache) -> None:
        super().__init__()
        self.ollama_url = ollama_url
        self.lmstudio_url = lmstudio_url
        self.cache = cache
        self._running = False

    def isRunning(self) -> bool:
        return self._running

    def start(self) -> None:
        self._running = True
        t = threading.Thread(target=self.run, daemon=True)
        t.start()

    def run(self) -> None:
        try:
            local_info = discover_local_servers(self.ollama_url, self.lmstudio_url)
            ebook_convert = find_ebook_convert()
            try:
                cache_count = self.cache.count()
            except Exception:
                cache_count = 0

            self.status_ready.emit(
                {
                    "ollama": local_info["ollama"],
                    "lmstudio": local_info["lmstudio"],
                    "discovered_ports": local_info["discovered_ports"],
                    "all_local_online": local_info["all_local_online"],
                    "servers": local_info["servers"],
                    "calibre_found": bool(ebook_convert),
                    "cache_segments": cache_count,
                }
            )
        finally:
            self._running = False


class PartialExportWorker(QObject):
    export_ok = Signal(str)
    export_failed = Signal(str)

    def __init__(
        self,
        input_path: str,
        output_path: str,
        base_translator: BaseTranslator,
        cache: TranslationCache,
        bilingual: bool,
        mobi_output_format: str,
        chapter_range: Optional[tuple[int, int]] = None,
        skip_non_narrative: bool = False,
        strip_watermarks: bool = True,
    ) -> None:
        super().__init__()
        self.input_path = input_path
        self.output_path = output_path
        self.base_translator = base_translator
        self.cache = cache
        self.bilingual = bilingual
        self.mobi_output_format = mobi_output_format
        self.chapter_range = chapter_range
        self.skip_non_narrative = skip_non_narrative
        self.strip_watermarks = strip_watermarks
        self._running = False

    def isRunning(self) -> bool:
        return self._running

    def start(self) -> None:
        self._running = True
        t = threading.Thread(target=self.run, daemon=True)
        t.start()

    def run(self) -> None:
        try:
            res_path = export_partial(
                input_path=self.input_path,
                output_path=self.output_path,
                base_translator=self.base_translator,
                cache=self.cache,
                bilingual=self.bilingual,
                mobi_output_format=self.mobi_output_format,
                chapter_range=self.chapter_range,
                skip_non_narrative=self.skip_non_narrative,
                strip_watermarks=self.strip_watermarks,
            )
            self.export_ok.emit(res_path)
        except Exception as exc:
            self.export_failed.emit(str(exc))
        finally:
            self._running = False


class OllamaPullWorker(QObject):
    progress_update = Signal(str, int)
    pull_finished = Signal(bool, str)

    def __init__(self, base_url: str, model_name: str) -> None:
        super().__init__()
        self.base_url = base_url
        self.model_name = model_name
        self._running = False

    def isRunning(self) -> bool:
        return self._running

    def start(self) -> None:
        self._running = True
        t = threading.Thread(target=self.run, daemon=True)
        t.start()

    def run(self) -> None:
        try:
            last_pct = 0
            for evt in OllamaTranslator.pull_model_stream(self.base_url, self.model_name):
                if evt.get("error"):
                    self.pull_finished.emit(False, str(evt["error"]))
                    return
                status_text = evt.get("status", "Baixando...")
                total = evt.get("total") or 0
                completed = evt.get("completed") or 0
                if total > 0:
                    last_pct = max(0, min(100, int((completed / total) * 100)))
                self.progress_update.emit(status_text, last_pct)
            self.pull_finished.emit(True, f"Modelo {self.model_name} instalado e pronto!")
        except Exception as exc:
            self.pull_finished.emit(False, f"Erro ao baixar {self.model_name}: {exc}")
        finally:
            self._running = False


class CalibreAddWorker(QObject):
    add_finished = Signal(bool, str)

    def __init__(self, book_path: str) -> None:
        super().__init__()
        self.book_path = book_path
        self._running = False

    def isRunning(self) -> bool:
        return self._running

    def start(self) -> None:
        self._running = True
        t = threading.Thread(target=self.run, daemon=True)
        t.start()

    def run(self) -> None:
        try:
            ok, msg = add_book_to_calibre(self.book_path)
            self.add_finished.emit(ok, msg)
        except Exception as exc:
            self.add_finished.emit(False, str(exc))
        finally:
            self._running = False


class FetchModelsWorker(QObject):
    models_ready = Signal(list)
    fetch_error = Signal(str)

    def __init__(self, base_url: str, api_key: str) -> None:
        super().__init__()
        self.base_url = base_url
        self.api_key = api_key
        self._running = False

    def isRunning(self) -> bool:
        return self._running

    def start(self) -> None:
        self._running = True
        t = threading.Thread(target=self.run, daemon=True)
        t.start()

    def run(self) -> None:
        try:
            models = OpenAICompatibleTranslator.list_models(self.base_url, self.api_key)
            self.models_ready.emit(models)
        except Exception as exc:
            self.fetch_error.emit(str(exc))
        finally:
            self._running = False


class BookAnalysisWorker(QObject):
    analysis_ready = Signal(object)
    analysis_error = Signal(str)

    def __init__(self, book_path: str, top_limit: int = 300) -> None:
        super().__init__()
        self.book_path = book_path
        self.top_limit = top_limit
        self._running = False

    def isRunning(self) -> bool:
        return self._running

    def start(self) -> None:
        self._running = True
        t = threading.Thread(target=self.run, daemon=True)
        t.start()

    def run(self) -> None:
        try:
            res = analyze_book(self.book_path, top_limit=self.top_limit)
            self.analysis_ready.emit(res)
        except Exception as exc:
            self.analysis_error.emit(str(exc))
        finally:
            self._running = False


class AIClassifyWorker(QObject):
    classify_ready = Signal(list)
    classify_error = Signal(str)

    def __init__(self, analysis_result: Any, profile: ProviderProfile, top_n: int = 150) -> None:
        super().__init__()
        self.analysis_result = analysis_result
        self.profile = profile
        self.top_n = top_n
        self._running = False

    def isRunning(self) -> bool:
        return self._running

    def start(self) -> None:
        self._running = True
        t = threading.Thread(target=self.run, daemon=True)
        t.start()

    def run(self) -> None:
        try:
            classified = classify_terms_with_llm(self.analysis_result, self.profile, top_n=self.top_n)
            self.classify_ready.emit(classified)
        except Exception as exc:
            self.classify_error.emit(str(exc))
        finally:
            self._running = False


class PreviewWorker(QObject):
    preview_done = Signal(str, str, float, object)
    preview_error = Signal(str)

    def __init__(self, translator: BaseTranslator, snippet: str) -> None:
        super().__init__()
        self.translator = translator
        self.snippet = snippet
        self._running = False

    def isRunning(self) -> bool:
        return self._running

    def start(self) -> None:
        self._running = True
        t = threading.Thread(target=self.run, daemon=True)
        t.start()

    def run(self) -> None:
        try:
            translated, lat_ms, tps = self.translator.translate_preview(self.snippet)
            self.preview_done.emit(self.snippet, translated, lat_ms, tps)
        except Exception as exc:
            self.preview_error.emit(str(exc))
        finally:
            self._running = False


class EstimateWorker(QObject):
    estimate_ready = Signal(dict)
    estimate_error = Signal(str)

    def __init__(
        self,
        input_path: str,
        translator: BaseTranslator,
        chapter_range: Optional[tuple[int, int]] = None,
        skip_non_narrative: bool = False,
    ) -> None:
        super().__init__()
        self.input_path = input_path
        self.translator = translator
        self.chapter_range = chapter_range
        self.skip_non_narrative = skip_non_narrative
        self._running = False

    def isRunning(self) -> bool:
        return self._running

    def start(self) -> None:
        self._running = True
        t = threading.Thread(target=self.run, daemon=True)
        t.start()

    def run(self) -> None:
        try:
            stats = estimate_translation_workload(
                input_path=self.input_path,
                translator=self.translator,
                chapter_range=self.chapter_range,
                skip_non_narrative=self.skip_non_narrative,
            )
            self.estimate_ready.emit(stats)
        except Exception as exc:
            self.estimate_error.emit(str(exc))
        finally:
            self._running = False


def _run_surgical_qa_retranslate(
    settings: dict[str, Any],
    cache: TranslationCache,
    problematic_segments: list[dict[str, Any]],
    cancel_check: Any,
    progress_cb: Any,
    log_cb: Any,
    log_prefix: str = "[QA Cirúrgico]",
) -> BaseTranslator:
    """Execute surgical QA retranslation (Pass 1 batched + Pass 2 individual 1-by-1 for LLMs)."""
    keys_to_delete = [p["cache_key"] for p in problematic_segments if p.get("cache_key")]
    if keys_to_delete:
        cache.delete_many(keys_to_delete, preserve_manual=True)

    qa_settings = dict(settings)
    qa_settings["use_context"] = False
    translator = _build_translator_from_settings(qa_settings, cache)

    seen_srcs: set[str] = set()
    unique_srcs: list[str] = []
    qa_feedback_map: dict[str, dict[str, Any]] = {}
    for p in problematic_segments:
        src = p.get("src") or ""
        if not src.strip():
            continue
        if src not in seen_srcs:
            seen_srcs.add(src)
            unique_srcs.append(src)
        _lead, core, _trail = _split_outer_whitespace(src)
        raw_issues = [str(iss) for iss in (p.get("issues") or []) if iss]
        prev_dst = (p.get("dst") or "").strip()
        if core not in qa_feedback_map:
            qa_feedback_map[core] = {
                "previous_dst": prev_dst,
                "issues": list(dict.fromkeys(raw_issues)),
            }
        else:
            existing = qa_feedback_map[core]
            existing["issues"] = list(dict.fromkeys(existing["issues"] + raw_issues))
            if not existing["previous_dst"] and prev_dst:
                existing["previous_dst"] = prev_dst

    is_llm = isinstance(
        translator,
        (OpenAICompatibleTranslator, OllamaTranslator, HybridTranslator),
    )
    if is_llm:
        if isinstance(translator, HybridTranslator):
            translator.use_context = False
            translator.reviewer.use_context = False
            translator.reviewer.max_batch_items = min(
                int(getattr(translator.reviewer, "max_batch_items", 16)), 10
            )
            translator.reviewer.max_batch_chars = min(
                int(getattr(translator.reviewer, "max_batch_chars", 2800)), 4000
            )
            translator._qa_feedback_map = qa_feedback_map
            translator.reviewer._qa_feedback_map = qa_feedback_map
        else:
            translator.use_context = False
            translator.max_batch_items = min(
                int(getattr(translator, "max_batch_items", 16)), 10
            )
            translator.max_batch_chars = min(
                int(getattr(translator, "max_batch_chars", 2800)), 4000
            )
            translator._qa_feedback_map = qa_feedback_map

    total = max(1, len(unique_srcs))
    progress_cb(0, total, f"{log_prefix} retraduzindo {len(unique_srcs)} trecho(s)...")

    try:
        if unique_srcs:
            def _on_qa_progress(done: int, tot: int) -> None:
                progress_cb(
                    int(done),
                    max(1, int(tot)),
                    f"{log_prefix} {done}/{tot} trechos...",
                )

            translator.translate_batch(
                unique_srcs,
                cancel_check=cancel_check,
                progress_cb=_on_qa_progress,
            )

        if cancel_check():
            raise TranslationCancelled("Retradução QA cancelada pelo usuário.")

        # Automatic 1-by-1 micro-retry pass (max 1 retry) for stubborn stragglers on LLM engines
        if is_llm and unique_srcs and not cancel_check():
            pass1_keys = [translator.cache_key_for(s) for s in unique_srcs]
            cached_after = cache.get_many([k for k in pass1_keys if k])
            retry_srcs: list[str] = []
            retry_keys: list[str] = []
            retry_feedback: dict[str, dict[str, Any]] = {}
            for src, key in zip(unique_srcs, pass1_keys):
                cached_dst = cached_after.get(key, "") if key else ""
                rem_issues = check_segment(src, cached_dst, glossary=translator.glossary_obj)
                if rem_issues:
                    retry_srcs.append(src)
                    if key:
                        retry_keys.append(key)
                    _lead, core, _trail = _split_outer_whitespace(src)
                    retry_feedback[core] = {
                        "previous_dst": cached_dst.strip(),
                        "issues": rem_issues,
                    }

            if retry_srcs:
                log_cb(
                    f"{log_prefix} Auto-refinamento individual (1 a 1) em {len(retry_srcs)} segmento(s) com pendência residual..."
                )
                if retry_keys:
                    cache.delete_many(retry_keys, preserve_manual=True)
                if isinstance(translator, HybridTranslator):
                    translator.reviewer.max_batch_items = 1
                    translator._qa_feedback_map = retry_feedback
                    translator.reviewer._qa_feedback_map = retry_feedback
                else:
                    translator.max_batch_items = 1
                    translator._qa_feedback_map = retry_feedback

                def _on_retry_progress(done: int, tot: int) -> None:
                    progress_cb(
                        int(done),
                        max(1, int(tot)),
                        f"QA Auto-refinamento (1 a 1): {done}/{tot} trechos...",
                    )

                translator.translate_batch(
                    retry_srcs,
                    cancel_check=cancel_check,
                    progress_cb=_on_retry_progress,
                )
    finally:
        if hasattr(translator, "_qa_feedback_map"):
            translator._qa_feedback_map = None
        if isinstance(translator, HybridTranslator) and hasattr(translator.reviewer, "_qa_feedback_map"):
            translator.reviewer._qa_feedback_map = None

    if cancel_check():
        raise TranslationCancelled("Retradução QA cancelada pelo usuário.")

    return translator


class TranslationWorker(QThread):
    progress_changed = Signal(int, int, str)
    chapter_done = Signal(int)
    glossary_updated = Signal(object)
    log_added = Signal(str)
    finished_ok = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        input_path: str,
        output_path: str,
        settings: dict[str, Any],
        cache: TranslationCache,
    ) -> None:
        super().__init__()
        self.input_path = input_path
        self.output_path = output_path
        self.settings = settings
        self.cache = cache
        self.job_store = JobStore(self.cache.db_path)
        self.cancel_event = threading.Event()
        self._last_log_msg = ""

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def _emit_log(self, msg: str) -> None:
        if msg == self._last_log_msg:
            return
        self._last_log_msg = msg
        ts = time.strftime("%H:%M:%S")
        self.log_added.emit(f"[{ts}] {msg}")

    def run(self) -> None:
        register_log_listener(self._emit_log)
        try:
            book_hash = self.settings.get("book_hash") or ""
            if self.settings.get("auto_glossary", False) and book_hash:
                existing_gloss = load_book_glossary(book_hash)
                if existing_gloss.is_empty():
                    self.progress_changed.emit(0, 100, "Analisando livro e gerando glossário automático...")
                    llm_prof = (
                        self.settings.get("provider_profile")
                        if self.settings["engine"] in ("openai_compat", "hybrid", "local_llm")
                        else None
                    )
                    generated = auto_generate_book_glossary(
                        self.input_path,
                        book_hash,
                        profile=llm_prof,
                        max_terms=60,
                        progress_cb=self._emit_log,
                    )
                    quick_notes = (self.settings.get("quick_glossary") or "").strip()
                    if quick_notes:
                        generated.merge(Glossary.from_text(quick_notes), overwrite=True)
                    self.settings["glossary"] = generated
                    self.glossary_updated.emit(generated)
                else:
                    self._emit_log(
                        f"[Glossário Auto] Reutilizando glossário salvo ({len(existing_gloss.entries)} termos) — cache preservado."
                    )

            self._emit_log(f"Iniciando tradução com motor '{self.settings['engine']}'...")
            translator = _build_translator_from_settings(self.settings, self.cache)
            strip_watermarks = bool(self.settings.get("strip_watermarks", True))
            auto_qa_fix = bool(self.settings.get("auto_qa_fix", False))

            last_logged_cur = -1
            last_logged_ts = 0.0

            def _on_progress(current: int, total: int, message: str) -> None:
                nonlocal last_logged_cur, last_logged_ts
                cur_i = int(current)
                tot_i = max(1, int(total))
                self.progress_changed.emit(cur_i, tot_i, message)
                if message.startswith("Traduzindo: "):
                    now = time.monotonic()
                    step = max(25, tot_i // 15)
                    if (
                        cur_i == 0
                        or cur_i >= tot_i
                        or last_logged_cur < 0
                        or (cur_i - last_logged_cur) >= step
                        or (now - last_logged_ts) >= 4.0
                    ):
                        last_logged_cur = cur_i
                        last_logged_ts = now
                        self._emit_log(message)
                else:
                    self._emit_log(message)

            final_path = translate_book(
                input_path=self.input_path,
                output_path=self.output_path,
                translator=translator,
                bilingual=self.settings["bilingual"],
                mobi_output_format=self.settings["mobi_output_format"],
                progress_callback=_on_progress,
                cancel_check=self.cancel_event.is_set,
                job_store=self.job_store,
                chapter_range=self.settings.get("chapter_range"),
                chapter_done_cb=self.chapter_done.emit,
                skip_non_narrative=bool(self.settings.get("skip_non_narrative", False)),
                strip_watermarks=strip_watermarks,
            )

            if auto_qa_fix and not self.cancel_event.is_set():
                effective_hash = book_hash or compute_file_hash(self.input_path)
                latest_job = self.job_store.get_latest_job(effective_hash)
                if latest_job:
                    done_segs = self.job_store.get_segments_by_status(latest_job["job_id"], ("done",))
                    seg_keys = [s["cache_key"] for s in done_segs if s.get("cache_key")]
                    cached_map = self.cache.get_many(seg_keys) if seg_keys else {}
                    manual_keys = self.cache.get_manual_keys(seg_keys) if seg_keys else set()
                    qa_segments = [
                        (s["cache_key"], s["source_text"], cached_map.get(s["cache_key"]) or "")
                        for s in done_segs
                        if s.get("cache_key") and s.get("cache_key") not in manual_keys
                    ]
                    if qa_segments:
                        qa_res = run_qa_batch(qa_segments, glossary=getattr(translator, "glossary_obj", None))
                        problematic = qa_res.get("problematic", [])
                        if problematic and not self.cancel_event.is_set():
                            self._emit_log(
                                f"[Auto-QA] Corrigindo automaticamente {len(problematic)} segmento(s) antes de finalizar..."
                            )
                            qa_translator = _run_surgical_qa_retranslate(
                                settings=self.settings,
                                cache=self.cache,
                                problematic_segments=problematic,
                                cancel_check=self.cancel_event.is_set,
                                progress_cb=self.progress_changed.emit,
                                log_cb=self._emit_log,
                                log_prefix="[Auto-QA]",
                            )
                            self.progress_changed.emit(
                                100, 100, "Auto-QA: reconstruindo arquivo final corrigido..."
                            )
                            final_path = export_partial(
                                input_path=self.input_path,
                                output_path=self.output_path,
                                base_translator=qa_translator,
                                cache=self.cache,
                                bilingual=bool(self.settings.get("bilingual", False)),
                                mobi_output_format=self.settings.get("mobi_output_format", "mobi"),
                                chapter_range=self.settings.get("chapter_range"),
                                skip_non_narrative=bool(self.settings.get("skip_non_narrative", False)),
                                strip_watermarks=strip_watermarks,
                            )
                        else:
                            self._emit_log("[Auto-QA] Verificação concluída: 0 problemas encontrados.")

            if hasattr(translator, "get_usage_summary"):
                usage = translator.get_usage_summary()
                if usage.get("total_tokens", 0) > 0:
                    self._emit_log(
                        f"[Tokens] Uso da API: {usage['prompt_tokens']:,} entrada + "
                        f"{usage['completion_tokens']:,} saída = {usage['total_tokens']:,} tokens "
                        f"({usage['requests']} reqs)."
                    )

            self._emit_log(f"Concluído! Arquivo salvo em: {final_path}")
            self.finished_ok.emit(final_path)

        except TranslationCancelled:
            self._emit_log("Tradução pausada/cancelada. Todo o progresso já feito foi salvo no cache.")
            self.cancelled.emit()
        except Exception as exc:
            self._emit_log(f"ERRO: {exc}")
            self.failed.emit(str(exc))
        finally:
            unregister_log_listener(self._emit_log)
            self.job_store.close()


class QARetranslateWorker(QThread):
    """Surgical worker that retranslates only QA-flagged segments and rebuilds output from cache."""

    progress_changed = Signal(int, int, str)
    log_added = Signal(str)
    finished_ok = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        input_path: str,
        output_path: str,
        settings: dict[str, Any],
        cache: TranslationCache,
        problematic_segments: list[dict[str, Any]],
    ) -> None:
        super().__init__()
        self.input_path = input_path
        self.output_path = output_path
        self.settings = settings
        self.cache = cache
        self.problematic_segments = problematic_segments
        self.cancel_event = threading.Event()
        self._last_log_msg = ""

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def _emit_log(self, msg: str) -> None:
        if msg == self._last_log_msg:
            return
        self._last_log_msg = msg
        ts = time.strftime("%H:%M:%S")
        self.log_added.emit(f"[{ts}] {msg}")

    def run(self) -> None:
        register_log_listener(self._emit_log)
        try:
            unique_count = len({p.get("src") for p in self.problematic_segments if (p.get("src") or "").strip()})
            self._emit_log(
                f"[QA Cirúrgico] Retraduzindo exclusivamente {unique_count} segmento(s) problemático(s) (restante preservado no cache)..."
            )
            translator = _run_surgical_qa_retranslate(
                settings=self.settings,
                cache=self.cache,
                problematic_segments=self.problematic_segments,
                cancel_check=self.cancel_event.is_set,
                progress_cb=self.progress_changed.emit,
                log_cb=self._emit_log,
                log_prefix="[QA Cirúrgico]",
            )

            total = max(1, unique_count)
            self.progress_changed.emit(total, total, "Reconstruindo livro atualizado a partir do cache...")
            final_path = export_partial(
                input_path=self.input_path,
                output_path=self.output_path,
                base_translator=translator,
                cache=self.cache,
                bilingual=bool(self.settings.get("bilingual", False)),
                mobi_output_format=self.settings.get("mobi_output_format", "mobi"),
                chapter_range=self.settings.get("chapter_range"),
                skip_non_narrative=bool(self.settings.get("skip_non_narrative", False)),
                strip_watermarks=bool(self.settings.get("strip_watermarks", True)),
            )
            self._emit_log(f"[QA Cirúrgico] Concluído! Arquivo atualizado em: {final_path}")
            self.finished_ok.emit(final_path)
        except TranslationCancelled:
            self._emit_log("[QA Cirúrgico] Pausado/cancelado — progresso parcial salvo no cache.")
            self.cancelled.emit()
        except Exception as exc:
            self._emit_log(f"[QA Cirúrgico] ERRO: {exc}")
            self.failed.emit(str(exc))
        finally:
            unregister_log_listener(self._emit_log)
