"""Structure-preserving MOBI / AZW3 translator via Calibre ebook-convert or mobi fallback."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import zipfile
from typing import Any, Callable, Optional

from epub_processor import (
    collect_epub_units_for_estimate,
    extract_epub_preview_snippet,
    list_epub_units,
    translate_epub,
)
from job_store import JobStore, compute_file_hash
from translator_engine import BaseTranslator, TranslationCancelled


CALIBRE_CANDIDATES = [
    r"C:\Program Files\Calibre2\ebook-convert.exe",
    r"C:\Program Files (x86)\Calibre2\ebook-convert.exe",
]

CALIBREDB_CANDIDATES = [
    r"C:\Program Files\Calibre2\calibredb.exe",
    r"C:\Program Files (x86)\Calibre2\calibredb.exe",
]


def _find_calibre_tool(cli_name: str, candidates: list[str]) -> Optional[str]:
    """Locate a Calibre CLI executable via PATH or known installation folders."""
    found = shutil.which(cli_name)
    if found and os.path.exists(found):
        return found
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def find_ebook_convert() -> Optional[str]:
    """Locate Calibre's ebook-convert executable if installed."""
    return _find_calibre_tool("ebook-convert", CALIBRE_CANDIDATES)


def find_calibredb() -> Optional[str]:
    """Locate Calibre's calibredb executable if installed."""
    return _find_calibre_tool("calibredb", CALIBREDB_CANDIDATES)


def add_book_to_calibre(book_path: str) -> tuple[bool, str]:
    """Import a book file into the local Calibre library using calibredb add."""
    import subprocess

    if not book_path or not os.path.exists(book_path):
        return False, "Arquivo não encontrado para enviar ao Calibre."
    calibredb = find_calibredb()
    if not calibredb:
        return False, "Calibre (calibredb.exe) não encontrado no sistema."

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        proc = subprocess.run(
            [calibredb, "add", book_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            creationflags=creationflags,
        )
    except Exception as exc:
        return False, f"Falha ao executar calibredb: {exc}"

    output = (proc.stdout or "").strip() or (proc.stderr or "").strip()
    if proc.returncode == 0:
        return True, output or "Livro adicionado à biblioteca do Calibre."
    return False, output or f"calibredb retornou código {proc.returncode}."


def _run_ebook_convert(ebook_convert_exe: str, src: str, dst: str) -> None:
    proc = subprocess.run(
        [ebook_convert_exe, src, dst],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    if proc.returncode != 0 or not os.path.exists(dst):
        raise RuntimeError(
            f"Falha ao executar ebook-convert ({proc.returncode}): {proc.stdout[-800:]}"
        )


def _package_html_dir_as_epub(extracted_dir: str, epub_path: str) -> None:
    """Fallback packager when Calibre is unavailable and mobi.extract produces HTML/EPUB."""
    # Check if mobi.extract already produced an epub file inside extracted_dir
    for root, _dirs, files in os.walk(extracted_dir):
        for fname in files:
            if fname.lower().endswith(".epub"):
                shutil.copy2(os.path.join(root, fname), epub_path)
                return

    html_files: list[str] = []
    for root, _dirs, files in os.walk(extracted_dir):
        for fname in sorted(files):
            if fname.lower().endswith((".html", ".xhtml", ".htm")):
                html_files.append(os.path.relpath(os.path.join(root, fname), extracted_dir).replace("\\", "/"))

    if not html_files:
        raise RuntimeError("Não foi possível extrair conteúdo HTML/EPUB do arquivo MOBI.")

    # Build minimal valid EPUB wrapping extracted files
    manifest_items = []
    spine_items = []
    for idx, rel in enumerate(html_files):
        item_id = f"item{idx}"
        manifest_items.append(f'<item id="{item_id}" href="{rel}" media-type="application/xhtml+xml"/>')
        spine_items.append(f'<itemref idref="{item_id}"/>')

    opf_xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="BookId">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:title>Book</dc:title><dc:language>en</dc:language>'
        '</metadata>'
        f'<manifest>{"".join(manifest_items)}</manifest>'
        f'<spine>{"".join(spine_items)}</spine>'
        '</package>'
    )
    container_xml = (
        '<?xml version="1.0"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
        '</container>'
    )

    with zipfile.ZipFile(epub_path, "w") as zout:
        zout.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zout.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
        zout.writestr("content.opf", opf_xml, compress_type=zipfile.ZIP_DEFLATED)
        for root, _dirs, files in os.walk(extracted_dir):
            for fname in files:
                full = os.path.join(root, fname)
                rel = os.path.relpath(full, extracted_dir).replace("\\", "/")
                zout.write(full, rel, compress_type=zipfile.ZIP_DEFLATED)


def extract_mobi_to_epub(input_path: str, dest_epub_path: str) -> None:
    """Convert or unpack a MOBI/AZW3 file into an EPUB file at dest_epub_path."""
    ebook_convert = find_ebook_convert()
    if ebook_convert:
        _run_ebook_convert(ebook_convert, input_path, dest_epub_path)
        return

    import mobi  # type: ignore

    extracted_temp_dir, _filepath = mobi.extract(input_path)
    try:
        _package_html_dir_as_epub(extracted_temp_dir, dest_epub_path)
    finally:
        shutil.rmtree(extracted_temp_dir, ignore_errors=True)


def list_mobi_units(input_path: str) -> list[dict[str, Any]]:
    """Inspect MOBI/AZW3 chapter units via temporary EPUB conversion."""
    if not os.path.exists(input_path):
        return []
    temp_dir = tempfile.mkdtemp(prefix="mobi_units_")
    try:
        temp_epub = os.path.join(temp_dir, "inspect.epub")
        extract_mobi_to_epub(input_path, temp_epub)
        return list_epub_units(temp_epub)
    except Exception:
        return []
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def extract_mobi_preview_snippet(input_path: str, min_chars: int = 200) -> str:
    """Extract a representative preview paragraph from a MOBI/AZW3 file."""
    if not os.path.exists(input_path):
        return ""
    temp_dir = tempfile.mkdtemp(prefix="mobi_preview_")
    try:
        temp_epub = os.path.join(temp_dir, "preview.epub")
        extract_mobi_to_epub(input_path, temp_epub)
        return extract_epub_preview_snippet(temp_epub, min_chars=min_chars)
    except Exception:
        return ""
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def collect_mobi_units_for_estimate(input_path: str) -> list[Any]:
    """Collect MOBI/AZW3 units via temporary EPUB conversion for workload estimation."""
    if not os.path.exists(input_path):
        return []
    temp_dir = tempfile.mkdtemp(prefix="mobi_est_")
    try:
        temp_epub = os.path.join(temp_dir, "estimate.epub")
        extract_mobi_to_epub(input_path, temp_epub)
        return collect_epub_units_for_estimate(temp_epub)
    except Exception:
        return []
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def translate_mobi(
    input_path: str,
    output_path: str,
    translator: BaseTranslator,
    bilingual: bool = False,
    output_format: str = "mobi",
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    job_store: Optional[JobStore] = None,
    chapter_range: Optional[tuple[int, int]] = None,
    chapter_done_cb: Optional[Callable[[int], None]] = None,
    skip_non_narrative: bool = False,
) -> str:
    """Translate a MOBI/AZW3 file by converting via EPUB and optionally back to MOBI/AZW3."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    ebook_convert = find_ebook_convert()
    orig_book_hash = compute_file_hash(input_path) if os.path.exists(input_path) else None
    temp_dir = tempfile.mkdtemp(prefix="mobi_trans_")

    try:
        if cancel_check and cancel_check():
            raise TranslationCancelled("Tradução cancelada pelo usuário.")

        temp_in_epub = os.path.join(temp_dir, "input.epub")
        temp_out_epub = os.path.join(temp_dir, "output.epub")

        if progress_callback:
            progress_callback(0, 100, "Convertendo MOBI/AZW3 para estrutura EPUB...")

        extract_mobi_to_epub(input_path, temp_in_epub)

        def _epub_progress(step: float, total: float, msg: str) -> None:
            if progress_callback:
                scaled = 10 + int((step / max(1.0, float(total))) * 80)
                progress_callback(scaled, 100, msg)

        translate_epub(
            temp_in_epub,
            temp_out_epub,
            translator=translator,
            bilingual=bilingual,
            progress_callback=_epub_progress,
            cancel_check=cancel_check,
            job_store=job_store,
            chapter_range=chapter_range,
            chapter_done_cb=chapter_done_cb,
            skip_non_narrative=skip_non_narrative,
            book_hash_override=orig_book_hash,
            original_input_path=input_path,
        )

        if cancel_check and cancel_check():
            raise TranslationCancelled("Tradução cancelada pelo usuário.")

        desired_ext = (output_format or "mobi").lower().lstrip(".")
        if desired_ext in ("mobi", "azw3") and ebook_convert:
            if progress_callback:
                progress_callback(92, 100, f"Convertendo resultado para .{desired_ext} via Calibre...")
            final_path = os.path.splitext(output_path)[0] + f".{desired_ext}"
            _run_ebook_convert(ebook_convert, temp_out_epub, final_path)
            if progress_callback:
                progress_callback(100, 100, "Conversão concluída!")
            return final_path

        # Fallback or user requested .epub output
        final_epub_path = os.path.splitext(output_path)[0] + ".epub"
        shutil.copy2(temp_out_epub, final_epub_path)
        if progress_callback:
            progress_callback(100, 100, "EPUB traduzido gerado!")
        return final_epub_path
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
