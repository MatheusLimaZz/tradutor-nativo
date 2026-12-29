"""CLI entrypoint for translating EPUB, PDF, MOBI, and AZW3 books."""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
import sys
from typing import Optional

from book_analyzer import auto_generate_book_glossary
from glossary import Glossary, load_book_glossary
from job_store import JobStore, compute_file_hash
from pipeline import export_partial, translate_book
from providers import get_profile_by_id
from qa import check_segment, run_qa_batch
from translator_engine import (
    HybridTranslator,
    LMStudioTranslator,
    OllamaTranslator,
    OpenAICompatibleTranslator,
    TranslationCache,
    _split_outer_whitespace,
    build_translator,
)


def _parse_chapter_range(raw: Optional[str]) -> Optional[tuple[int, int]]:
    """Parse 'start-end' (1-based inclusive) chapter/page range string."""
    if not raw or not raw.strip():
        return None
    parts = raw.strip().split("-")
    if len(parts) != 2:
        raise ValueError(f"Intervalo inválido '{raw}'. Use o formato INICIO-FIM (ex.: 1-10).")
    start, end = int(parts[0].strip()), int(parts[1].strip())
    if start < 1 or end < start:
        raise ValueError(f"Intervalo inválido '{raw}': início deve ser >= 1 e fim >= início.")
    return (start, end)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tradutor de livros (EPUB, PDF, MOBI, AZW3) preservando layout."
    )
    parser.add_argument("input", help="Caminho do arquivo de entrada (.epub, .pdf, .mobi, .azw3)")
    parser.add_argument("-o", "--output", help="Caminho do arquivo de saída (opcional)")
    parser.add_argument(
        "--engine",
        choices=["ollama", "lmstudio", "google", "openai_compat", "hybrid"],
        default="ollama",
        help="Motor de tradução (padrão: ollama)",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="ID do perfil salvo em providers.json (ex.: gemini_flash, groq, openrouter, ollama_local)",
    )
    parser.add_argument("--model", default=None, help="Nome do modelo (sobrescreve o padrão/perfil)")
    parser.add_argument("--base-url", default=None, help="URL Base OpenAI /v1 (para openai_compat/hybrid)")
    parser.add_argument("--api-key", default="", help="Chave de API (opcional; usa keyring do perfil se omitida)")
    parser.add_argument("--workers", type=int, default=None, help="Número de workers paralelos (openai_compat/hybrid)")
    parser.add_argument(
        "--ollama-url",
        default=OllamaTranslator.DEFAULT_URL,
        help="URL da API do Ollama",
    )
    parser.add_argument(
        "--lmstudio-url",
        default=LMStudioTranslator.DEFAULT_URL,
        help="URL do servidor local do LM Studio",
    )
    parser.add_argument("--source", default="auto", help="Idioma de origem (padrão: auto)")
    parser.add_argument(
        "--target",
        default="Português do Brasil",
        help="Idioma de destino (padrão: Português do Brasil)",
    )
    parser.add_argument(
        "--bilingual",
        action="store_true",
        help="Manter texto original acima do traduzido",
    )
    parser.add_argument("--glossary", default="", help="Glossário ou instruções extras para a IA")
    parser.add_argument(
        "--auto-glossary",
        action="store_true",
        help="Gerar automaticamente glossário pré-tradução se ainda não existir",
    )
    parser.add_argument(
        "--chapter-range",
        default=None,
        help="Intervalo de capítulos/páginas 1-based inclusivo (ex.: 1-10)",
    )
    parser.add_argument(
        "--skip-non-narrative",
        action="store_true",
        help="Pular seções pré/pós-textuais (capa, sumário, copyright)",
    )
    parser.add_argument(
        "--editorial-ptbr",
        action="store_true",
        help="Aplicar pós-processamento editorial PT-BR (travessões, reticências, espaços)",
    )
    parser.add_argument(
        "--no-context",
        action="store_true",
        help="Desativar injeção de contexto dos parágrafos anteriores",
    )
    parser.add_argument(
        "--strip-watermarks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remover automaticamente watermarks de sites de webnovels na escrita do EPUB (padrão: ativado)",
    )
    parser.add_argument(
        "--auto-qa",
        action="store_true",
        help="Executar Auto-QA e correção cirúrgica automática ao final da tradução",
    )
    parser.add_argument(
        "--mobi-format",
        choices=["mobi", "azw3", "epub"],
        default="mobi",
        help="Formato de saída quando a entrada for MOBI/AZW3 (padrão: mobi)",
    )
    return parser


def _run_cli_auto_qa(
    *,
    input_path: str,
    output_path: str,
    book_hash: str,
    job_store: JobStore,
    cache: TranslationCache,
    translator,
    qa_translator,
    bilingual: bool,
    mobi_output_format: str,
    chapter_range: Optional[tuple[int, int]],
    skip_non_narrative: bool,
    strip_watermarks: bool,
) -> Optional[str]:
    latest_job = job_store.get_latest_job(book_hash)
    if not latest_job:
        return None
    done_segs = job_store.get_segments_by_status(latest_job["job_id"], ("done",))
    seg_keys = [s["cache_key"] for s in done_segs if s.get("cache_key")]
    cached_map = cache.get_many(seg_keys) if seg_keys else {}
    qa_segments = [
        (s["cache_key"], s["source_text"], cached_map[s["cache_key"]])
        for s in done_segs
        if s.get("cache_key") in cached_map
    ]
    if not qa_segments:
        return None

    qa_res = run_qa_batch(qa_segments, glossary=getattr(translator, "glossary_obj", None))
    problematic = qa_res.get("problematic", [])
    if not problematic:
        print("[Auto-QA] Verificação concluída: 0 problemas encontrados.", flush=True)
        return None

    print(
        f"[Auto-QA] Corrigindo automaticamente {len(problematic)} segmento(s) antes de finalizar...",
        flush=True,
    )
    keys_to_delete = [p["cache_key"] for p in problematic if p.get("cache_key")]
    if keys_to_delete:
        cache.delete_many(keys_to_delete, preserve_manual=True)

    seen_srcs: set[str] = set()
    unique_srcs: list[str] = []
    qa_feedback_map: dict[str, dict] = {}
    for p in problematic:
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
        qa_translator,
        (OpenAICompatibleTranslator, OllamaTranslator, HybridTranslator),
    )
    if is_llm:
        if isinstance(qa_translator, HybridTranslator):
            qa_translator.use_context = False
            qa_translator.reviewer.use_context = False
            qa_translator.reviewer.max_batch_items = min(
                int(getattr(qa_translator.reviewer, "max_batch_items", 16)), 10
            )
            qa_translator.reviewer.max_batch_chars = min(
                int(getattr(qa_translator.reviewer, "max_batch_chars", 2800)), 4000
            )
            qa_translator._qa_feedback_map = qa_feedback_map
            qa_translator.reviewer._qa_feedback_map = qa_feedback_map
        else:
            qa_translator.use_context = False
            qa_translator.max_batch_items = min(
                int(getattr(qa_translator, "max_batch_items", 16)), 10
            )
            qa_translator.max_batch_chars = min(
                int(getattr(qa_translator, "max_batch_chars", 2800)), 4000
            )
            qa_translator._qa_feedback_map = qa_feedback_map

    try:
        if unique_srcs:
            qa_translator.translate_batch(unique_srcs)

        if is_llm and unique_srcs:
            pass1_keys = [qa_translator.cache_key_for(s) for s in unique_srcs]
            cached_after = cache.get_many([k for k in pass1_keys if k])
            retry_srcs: list[str] = []
            retry_keys: list[str] = []
            retry_feedback: dict[str, dict] = {}
            for src, key in zip(unique_srcs, pass1_keys):
                cached_dst = cached_after.get(key, "") if key else ""
                rem_issues = check_segment(src, cached_dst, glossary=qa_translator.glossary_obj)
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
                print(
                    f"[Auto-QA] Auto-refinamento individual (1 a 1) em {len(retry_srcs)} segmento(s)...",
                    flush=True,
                )
                if retry_keys:
                    cache.delete_many(retry_keys, preserve_manual=True)
                if isinstance(qa_translator, HybridTranslator):
                    qa_translator.reviewer.max_batch_items = 1
                    qa_translator._qa_feedback_map = retry_feedback
                    qa_translator.reviewer._qa_feedback_map = retry_feedback
                else:
                    qa_translator.max_batch_items = 1
                    qa_translator._qa_feedback_map = retry_feedback
                qa_translator.translate_batch(retry_srcs)
    finally:
        if hasattr(qa_translator, "_qa_feedback_map"):
            qa_translator._qa_feedback_map = None
        if isinstance(qa_translator, HybridTranslator) and hasattr(qa_translator.reviewer, "_qa_feedback_map"):
            qa_translator.reviewer._qa_feedback_map = None

    return export_partial(
        input_path=input_path,
        output_path=output_path,
        base_translator=qa_translator,
        cache=cache,
        bilingual=bilingual,
        mobi_output_format=mobi_output_format,
        chapter_range=chapter_range,
        skip_non_narrative=skip_non_narrative,
        strip_watermarks=strip_watermarks,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not os.path.exists(args.input):
        print(f"Erro: arquivo não encontrado: {args.input}", file=sys.stderr)
        return 1

    try:
        chapter_range = _parse_chapter_range(args.chapter_range)
    except ValueError as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2

    stem, ext = os.path.splitext(args.input)
    out_ext = ext.lower()
    if out_ext in (".mobi", ".azw3"):
        out_ext = f".{args.mobi_format}"
    output_path = args.output or f"{stem}_traduzido{out_ext}"

    provider_profile = get_profile_by_id(args.profile) if args.profile else None
    if args.profile and provider_profile is None:
        print(f"Erro: perfil '{args.profile}' não encontrado em providers.json.", file=sys.stderr)
        return 2
    if provider_profile is not None:
        overrides: dict = {}
        if args.model:
            overrides["model"] = args.model
        if args.base_url:
            overrides["base_url"] = args.base_url
        if args.workers is not None:
            overrides["workers"] = max(1, args.workers)
        if overrides:
            provider_profile = replace(provider_profile, **overrides)

    book_hash = compute_file_hash(args.input)
    active_glossary = load_book_glossary(book_hash)
    if args.auto_glossary and active_glossary.is_empty():
        active_glossary = auto_generate_book_glossary(
            args.input,
            book_hash,
            profile=provider_profile if args.engine in ("openai_compat", "hybrid") else None,
            progress_cb=lambda m: print(m, flush=True),
        )
    if args.glossary.strip():
        active_glossary.merge(Glossary.from_text(args.glossary), overwrite=True)

    cache = TranslationCache()
    job_store = JobStore(cache.db_path) if args.auto_qa else None
    try:
        resolved_model = args.model or (
            provider_profile.model
            if provider_profile is not None
            else ("local-model" if args.engine == "lmstudio" else "qwen2.5:7b")
        )
        translator_kwargs = dict(
            engine=args.engine,
            source_lang=args.source,
            target_lang=args.target,
            ollama_url=args.ollama_url,
            ollama_model=resolved_model,
            lmstudio_url=args.lmstudio_url,
            lmstudio_model=resolved_model,
            glossary=active_glossary if not active_glossary.is_empty() else args.glossary,
            cache=cache,
            openai_base_url=args.base_url or "http://localhost:11434/v1",
            openai_api_key=args.api_key or "",
            openai_model=resolved_model,
            openai_workers=max(1, args.workers) if args.workers is not None else 1,
            provider_profile=provider_profile,
            editorial_ptbr=args.editorial_ptbr,
        )
        translator = build_translator(
            **translator_kwargs,
            use_context=not args.no_context,
        )

        def _on_progress(current: int, total: int, msg: str) -> None:
            pct = int((current / max(1, total)) * 100)
            print(f"[{pct:3d}%] {msg}", flush=True)

        result = translate_book(
            input_path=args.input,
            output_path=output_path,
            translator=translator,
            bilingual=args.bilingual,
            mobi_output_format=args.mobi_format,
            progress_callback=_on_progress,
            job_store=job_store,
            chapter_range=chapter_range,
            skip_non_narrative=args.skip_non_narrative,
            strip_watermarks=args.strip_watermarks,
        )
        if args.auto_qa and job_store is not None:
            qa_translator = build_translator(**translator_kwargs, use_context=False)
            rebuilt = _run_cli_auto_qa(
                input_path=args.input,
                output_path=output_path,
                book_hash=book_hash,
                job_store=job_store,
                cache=cache,
                translator=translator,
                qa_translator=qa_translator,
                bilingual=args.bilingual,
                mobi_output_format=args.mobi_format,
                chapter_range=chapter_range,
                skip_non_narrative=args.skip_non_narrative,
                strip_watermarks=args.strip_watermarks,
            )
            if rebuilt:
                result = rebuilt
        if hasattr(translator, "get_usage_summary"):
            usage = translator.get_usage_summary()
            if usage.get("total_tokens", 0) > 0:
                print(
                    f"[Tokens] {usage['prompt_tokens']:,} entrada + {usage['completion_tokens']:,} saída = "
                    f"{usage['total_tokens']:,} tokens ({usage['requests']} reqs)."
                )
        print(f"Concluído! Arquivo salvo em: {result}")
        return 0
    finally:
        if job_store is not None:
            job_store.close()
        cache.close()


if __name__ == "__main__":
    sys.exit(main())
