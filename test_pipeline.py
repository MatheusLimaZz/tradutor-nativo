"""Comprehensive verification suite for book_translator."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import pymupdf as fitz
from bs4 import BeautifulSoup

import native_app
from app_paths import migrate_legacy_data
from book_analyzer import analyze_book
from chapter_runner import Unit, run_units
from epub_processor import protect_inline_tags, restore_inline_tags, translate_epub
from glossary import Glossary, GlossaryEntry, load_book_glossary, save_book_glossary
from job_store import JobStore
from mobi_processor import find_ebook_convert, translate_mobi
from pdf_processor import translate_pdf
from pipeline import export_partial, extract_preview_snippet, translate_book
from providers import ProviderProfile
from qa import check_segment, run_qa_batch
from translator_engine import (
    BaseTranslator,
    CacheOnlyTranslator,
    GoogleBatchTranslator,
    HybridTranslator,
    LMStudioTranslator,
    OllamaTranslator,
    OpenAICompatibleTranslator,
    TranslationCache,
    build_translator,
)


class MockTranslator(BaseTranslator):
    """Deterministic translator preserving <tN> / <brN/> inline tags for structure verification."""

    engine_name = "mock"

    def _translate_uncached(
        self,
        items,
        cancel_check=None,
        batch_progress_cb=None,
        on_batch_translated=None,
    ):
        out = []
        for idx, item in enumerate(items):
            if cancel_check and cancel_check():
                raise RuntimeError("cancelled")
            # Simple deterministic translation keeping <tN>...</tN> intact
            translated = item.replace("Hello", "Olá").replace("world", "mundo").replace("Chapter", "Capítulo")
            if translated == item:
                translated = f"[PT-BR] {item}"
            out.append(translated)
            if batch_progress_cb:
                batch_progress_cb(idx + 1, len(items))
        if on_batch_translated:
            on_batch_translated(items, out)
        return out


def create_sample_epub(path: str) -> None:
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
        '</container>'
    )
    opf_xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="BookId">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:title>Sample Book</dc:title>'
        '<dc:creator>Test Author</dc:creator>'
        '<dc:language>en</dc:language>'
        '</metadata>'
        '<manifest>'
        '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
        '<item id="css" href="styles.css" media-type="text/css"/>'
        '<item id="ch1" href="chap1.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="ch2" href="chap2.xhtml" media-type="application/xhtml+xml"/>'
        '</manifest>'
        '<spine toc="ncx"><itemref idref="ch1"/><itemref idref="ch2"/></spine>'
        '</package>'
    )
    ncx_xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
        '<navMap>'
        '<navPoint id="np1" playOrder="1"><navLabel><text>Chapter 1</text></navLabel><content src="chap1.xhtml"/></navPoint>'
        '<navPoint id="np2" playOrder="2"><navLabel><text>Chapter 2</text></navLabel><content src="chap2.xhtml"/></navPoint>'
        '</navMap>'
        '</ncx>'
    )
    css = "body { font-family: serif; } .hl { color: #b91c1c; }"
    ch1 = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en">'
        '<head><title>Chapter 1</title><link rel="stylesheet" href="styles.css" type="text/css"/></head>'
        '<body>'
        '<h1>Chapter 1: Awakening</h1>'
        '<p class="lead">Hello <em class="hl">world</em>, this is <strong>important</strong> text.</p>'
        '<p>12345</p>'
        '</body></html>'
    )
    ch2 = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en">'
        '<head><title>Chapter 2</title><link rel="stylesheet" href="styles.css" type="text/css"/></head>'
        '<body>'
        '<h1>Chapter 2: Journey</h1>'
        '<blockquote>A wise quote <span class="hl">preserved</span> across lines.</blockquote>'
        '</body></html>'
    )

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/content.opf", opf_xml, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/toc.ncx", ncx_xml, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/styles.css", css, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/chap1.xhtml", ch1, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/chap2.xhtml", ch2, compress_type=zipfile.ZIP_DEFLATED)


def create_sample_pdf(path: str) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    # Draw colored vector shapes (must remain intact after translation)
    page.draw_rect(fitz.Rect(45, 130, 545, 220), color=(0.1, 0.3, 0.7), fill=(0.92, 0.96, 1.0), width=1.5)
    page.draw_circle(fitz.Point(500, 340), 35, color=(0.8, 0.2, 0.2), fill=(0.98, 0.9, 0.9))

    page.insert_text(fitz.Point(50, 75), "Chapter 1: Title In PDF", fontsize=20, color=(0.1, 0.1, 0.1))
    page.insert_textbox(
        fitz.Rect(55, 140, 535, 210),
        "Hello world! This paragraph sits inside a shaded blue box and should stay readable.",
        fontsize=12,
        color=(0.0, 0.15, 0.4),
    )
    page.insert_textbox(
        fitz.Rect(50, 250, 420, 320),
        "Soft hyphenated words like inter-\nnational should be joined cleanly before translation.",
        fontsize=11,
        color=(0, 0, 0),
    )
    doc.save(path)
    doc.close()


class BookTranslatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="bt_test_")
        self.cache = TranslationCache(os.path.join(self.tmpdir, "test_cache.db"))
        self.translator = MockTranslator(target_lang="Português do Brasil", cache=self.cache)

    def tearDown(self) -> None:
        self.cache._conn.close()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_epub_translation_and_bilingual(self) -> None:
        in_epub = os.path.join(self.tmpdir, "sample.epub")
        out_epub = os.path.join(self.tmpdir, "sample_pt.epub")
        out_bi = os.path.join(self.tmpdir, "sample_bi.epub")
        create_sample_epub(in_epub)

        translate_epub(in_epub, out_epub, self.translator, bilingual=False)
        self.assertTrue(os.path.exists(out_epub))

        with zipfile.ZipFile(out_epub, "r") as zf:
            names = zf.namelist()
            self.assertEqual(names[0], "mimetype")
            info = zf.getinfo("mimetype")
            self.assertEqual(info.compress_type, zipfile.ZIP_STORED)
            self.assertIn("OEBPS/styles.css", names)

            ch1_soup = BeautifulSoup(zf.read("OEBPS/chap1.xhtml").decode("utf-8"), "xml")
            p_lead = ch1_soup.find("p", class_="lead")
            self.assertIsNotNone(p_lead)
            em_tag = p_lead.find("em", class_="hl")
            strong_tag = p_lead.find("strong")
            self.assertIsNotNone(em_tag)
            self.assertIsNotNone(strong_tag)
            self.assertIn("Olá", p_lead.get_text())
            self.assertIn("mundo", em_tag.get_text())

            ncx_soup = BeautifulSoup(zf.read("OEBPS/toc.ncx").decode("utf-8"), "xml")
            nav_texts = [t.get_text() for t in ncx_soup.find_all("text")]
            self.assertTrue(any("Capítulo 1" in t for t in nav_texts))

            opf_soup = BeautifulSoup(zf.read("OEBPS/content.opf").decode("utf-8"), "xml")
            self.assertEqual(opf_soup.find("dc:language").get_text(), "pt-BR")

        # Verify cache populated
        self.assertGreater(self.cache.count(), 0)

        # Verify bilingual mode
        translate_epub(in_epub, out_bi, self.translator, bilingual=True)
        with zipfile.ZipFile(out_bi, "r") as zf:
            ch1_bi = BeautifulSoup(zf.read("OEBPS/chap1.xhtml").decode("utf-8"), "xml")
            self.assertIsNotNone(ch1_bi.find("div", class_="orig-text"))

    def test_restore_inline_tags_preserves_dropped_outer_anchor(self) -> None:
        soup = BeautifulSoup('<li><a href="ch001.xhtml">Chapter 1: Forged</a></li>', "xml")
        li = soup.find("li")
        serialized, tag_map = protect_inline_tags(li)
        self.assertEqual(serialized, "<t0>Chapter 1: Forged</t0>")
        # Simulate translator stripping outer <t0>...</t0>
        nodes = restore_inline_tags(li, "Capítulo 1: Forjado", tag_map, soup)
        li.clear()
        for n in nodes:
            li.append(n)
        a_tag = li.find("a")
        self.assertIsNotNone(a_tag)
        self.assertEqual(a_tag.get("href"), "ch001.xhtml")
        self.assertEqual(a_tag.get_text(), "Capítulo 1: Forjado")

    def test_pdf_translation_preserves_graphics_and_accents(self) -> None:
        in_pdf = os.path.join(self.tmpdir, "sample.pdf")
        out_pdf = os.path.join(self.tmpdir, "sample_pt.pdf")
        create_sample_pdf(in_pdf)

        cb_messages = []
        def _cb(cur, tot, msg):
            cb_messages.append(msg)

        translate_pdf(in_pdf, out_pdf, self.translator, bilingual=False, progress_callback=_cb)
        self.assertTrue(os.path.exists(out_pdf))
        self.assertIn("Salvando arquivo PDF final...", cb_messages)

        doc = fitz.open(out_pdf)
        page = doc[0]
        extracted = page.get_text("text")
        drawings = page.get_drawings()
        doc.close()

        self.assertIn("Capítulo 1", extracted)
        self.assertIn("Olá mundo", extracted)
        self.assertIn("international", extracted)
        self.assertGreaterEqual(len(drawings), 2, "Vector drawings should remain intact after redaction")

    def test_mobi_translation_via_calibre(self) -> None:
        ebook_convert = find_ebook_convert()
        if not ebook_convert:
            self.skipTest("Calibre ebook-convert not installed")

        in_epub = os.path.join(self.tmpdir, "src.epub")
        in_mobi = os.path.join(self.tmpdir, "src.mobi")
        out_mobi = os.path.join(self.tmpdir, "out.mobi")
        create_sample_epub(in_epub)

        subprocess.run([ebook_convert, in_epub, in_mobi], check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        result_path = translate_mobi(in_mobi, out_mobi, self.translator, output_format="mobi")
        self.assertTrue(os.path.exists(result_path))
        self.assertTrue(result_path.endswith(".mobi"))
        self.assertGreater(os.path.getsize(result_path), 1000)

    def test_ollama_batch_parsing_and_fallback(self) -> None:
        ollama = OllamaTranslator(model="qwen2.5:7b", cache=self.cache)
        calls = []

        def fake_chat(system_prompt, user_prompt):
            calls.append(user_prompt)
            if '<seg id="0">' in user_prompt:
                # Deliberately omit seg 1 to exercise single-segment automatic fallback
                return '<seg id="0">Primeira frase <t0>negrito</t0>.</seg>'
            return "Segunda frase recuperada."

        with patch.object(ollama, "_call_chat", side_effect=fake_chat):
            res = ollama.translate_batch(["First sentence <t0>bold</t0>.", "Second sentence."])

        self.assertEqual(res[0], "Primeira frase <t0>negrito</t0>.")
        self.assertEqual(res[1], "Segunda frase recuperada.")
        self.assertEqual(len(calls), 2)

    def test_lmstudio_chat_payload_and_status(self) -> None:
        lms = LMStudioTranslator(model="qwen2.5-7b-instruct", base_url="http://localhost:1234", cache=self.cache)
        captured = {}

        class FakeResp:
            def raise_for_status(self):
                return None

            def json(self):
                return {"choices": [{"message": {"content": '<seg id="0">Olá LM Studio.</seg>'}}]}

        def fake_post(url, json=None, timeout=None):
            captured["url"] = url
            captured["json"] = json
            return FakeResp()

        with patch("translator_engine.requests.post", side_effect=fake_post):
            out = lms.translate_batch(["Hello LM Studio."])

        self.assertEqual(captured["url"], "http://localhost:1234/v1/chat/completions")
        self.assertEqual(captured["json"]["model"], "qwen2.5-7b-instruct")
        self.assertEqual(out, ["Olá LM Studio."])

    def test_build_translator_all_engines_accept_editorial_ptbr(self) -> None:
        """Verify build_translator successfully instantiates all engines with editorial_ptbr=True without unexpected keyword argument."""
        engines = ["google", "ollama", "lmstudio", "openai_compat", "hybrid"]
        for eng in engines:
            t = build_translator(
                engine=eng,
                source_lang="en",
                target_lang="pt",
                cache=self.cache,
                editorial_ptbr=True,
            )
            self.assertTrue(t.editorial_ptbr)

    def test_google_skips_caching_untranslated_fallback(self) -> None:
        gt = GoogleBatchTranslator(source_lang="en", target_lang="pt", cache=self.cache)
        long_text = "This long English sentence was not translated because of rate limit."
        with patch.object(gt, "_request_google", return_value=long_text):
            out = gt.translate_batch([long_text])
        self.assertEqual(out, [long_text])
        self.assertEqual(self.cache.count(), 0)

    def test_native_settings_persistence_and_pipeline(self) -> None:
        custom_out = os.path.join(self.tmpdir, "meus_livros_traduzidos")
        custom_settings = os.path.join(self.tmpdir, "settings.json")
        in_epub = os.path.join(self.tmpdir, "native_book.epub")
        create_sample_epub(in_epub)

        with patch.object(native_app, "SETTINGS_PATH", custom_settings):
            native_app.save_settings({"output_dir": custom_out})
            loaded = native_app.load_settings()
            self.assertEqual(loaded["output_dir"], custom_out)

            out_path = native_app.resolve_clean_output_path(custom_out, "native_book", ".epub")
            self.assertEqual(
                os.path.abspath(out_path),
                os.path.join(os.path.abspath(custom_out), "native_book_traduzido.epub"),
            )

            result = translate_book(
                input_path=in_epub,
                output_path=out_path,
                translator=self.translator,
                bilingual=False,
            )
            self.assertTrue(os.path.exists(result))
            self.assertGreater(os.path.getsize(result), 500)

    def test_epub_spine_order(self) -> None:
        """Verify that EPUB chapters are translated in OPF spine order rather than alphabetical."""
        in_epub = os.path.join(self.tmpdir, "spine_test.epub")
        out_epub = os.path.join(self.tmpdir, "spine_test_out.epub")

        # Create EPUB where spine puts chap2 before chap1
        container_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
            '</container>'
        )
        opf_xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="BookId">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Spine Test</dc:title></metadata>'
            '<manifest>'
            '<item id="ch1" href="chap1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="ch2" href="chap2.xhtml" media-type="application/xhtml+xml"/>'
            '</manifest>'
            '<spine><itemref idref="ch2"/><itemref idref="ch1"/></spine>'
            '</package>'
        )
        ch1 = '<html><body><h1>First Alphabetical But Second In Spine</h1></body></html>'
        ch2 = '<html><body><h1>Second Alphabetical But First In Spine</h1></body></html>'

        with zipfile.ZipFile(in_epub, "w") as zf:
            zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
            zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/content.opf", opf_xml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/chap1.xhtml", ch1, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/chap2.xhtml", ch2, compress_type=zipfile.ZIP_DEFLATED)

        order_seen: list[str] = []
        class OrderRecordingTranslator(MockTranslator):
            def translate_batch(self, texts, cancel_check=None, progress_cb=None):
                order_seen.extend(texts)
                return super().translate_batch(texts, cancel_check=cancel_check, progress_cb=progress_cb)

        rec_translator = OrderRecordingTranslator(cache=self.cache)
        translate_epub(in_epub, out_epub, rec_translator)

        idx_ch2 = next(i for i, t in enumerate(order_seen) if "Second Alphabetical But First In Spine" in t)
        idx_ch1 = next(i for i, t in enumerate(order_seen) if "First Alphabetical But Second In Spine" in t)
        self.assertLess(idx_ch2, idx_ch1, "Chapter 2 should be processed before Chapter 1 according to spine")

    def test_glossary_backward_compatibility_empty(self) -> None:
        """When glossary is empty, cache key must match the legacy hashlib calculation exactly."""
        tr = MockTranslator(cache=self.cache)
        core_text = "Hello world of cultivators!"
        computed_key = tr._cache_key(core_text)

        # Legacy manual formula: engine|model|src|tgt|glossary.strip()|text
        import hashlib
        legacy_payload = f"mock|default|auto|Português do Brasil||{core_text}"
        expected_key = hashlib.sha256(legacy_payload.encode("utf-8")).hexdigest()
        self.assertEqual(computed_key, expected_key)

    def test_glossary_term_isolation(self) -> None:
        """Modifying term B in the glossary must not change the cache key of segments containing only term A."""
        tr1 = MockTranslator(glossary="Dragon = Dragão\nPhoenix = Fênix", cache=self.cache)
        dragon_text = "The ancient Dragon soared into the clouds."
        key1 = tr1._cache_key(dragon_text)

        # Now change Phoenix -> Pássaro de Fogo
        tr2 = MockTranslator(glossary="Dragon = Dragão\nPhoenix = Pássaro de Fogo", cache=self.cache)
        key2 = tr2._cache_key(dragon_text)
        self.assertEqual(key1, key2, "Altering unrelated term Phoenix must not invalidate Dragon segment cache key")

        # Modifying Dragon itself DOES change the key
        tr3 = MockTranslator(glossary="Dragon = Dragão Dourado\nPhoenix = Fênix", cache=self.cache)
        key3 = tr3._cache_key(dragon_text)
        self.assertNotEqual(key1, key3, "Altering the matching term Dragon MUST change the cache key")

    def test_glossary_legacy_fallback_migration(self) -> None:
        """A segment cached under the legacy whole-glossary key format should be migrated on lookup."""
        glossary_str = "Sword = Espada\nShield = Escudo"
        tr = MockTranslator(glossary=glossary_str, cache=self.cache)
        core_text = "He forged a legendary Sword."

        legacy_key = tr._legacy_cache_key(core_text)
        new_key = tr._cache_key(core_text)
        self.assertNotEqual(legacy_key, new_key)

        # Pre-populate cache ONLY under legacy key
        self.cache.set(legacy_key, core_text, "Ele forjou uma Espada lendária.")
        self.assertIsNone(self.cache.get(new_key))

        # translate_batch should find it via fallback and migrate it
        res = tr.translate_batch([f"  {core_text}  "])
        self.assertEqual(res, ["  Ele forjou uma Espada lendária.  "])
        self.assertEqual(self.cache.get(new_key), "Ele forjou uma Espada lendária.")

    def test_glossary_prompt_filtering(self) -> None:
        """OllamaTranslator system prompt should only include glossary entries present in the batch."""
        ot = OllamaTranslator(
            model="test-model",
            glossary="Daoist = Taoísta\nPill = Pílula\nCauldron = Caldeirão",
            cache=self.cache,
        )
        prompt = ot._build_system_prompt(single=False, batch_texts=["He consumed the divine Pill."])
        self.assertIn("Pill", prompt)
        self.assertNotIn("Daoist", prompt)
        self.assertNotIn("Cauldron", prompt)

    def test_job_store_and_chapter_callbacks(self) -> None:
        """EPUB with 3 chapters: callbacks called in order and job_chapters marked done."""
        in_epub = os.path.join(self.tmpdir, "job_test.epub")
        out_epub = os.path.join(self.tmpdir, "job_test_out.epub")

        container_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
            '</container>'
        )
        opf_xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="BookId">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Job Test</dc:title></metadata>'
            '<manifest>'
            '<item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c2" href="c2.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c3" href="c3.xhtml" media-type="application/xhtml+xml"/>'
            '</manifest>'
            '<spine><itemref idref="c1"/><itemref idref="c2"/><itemref idref="c3"/></spine>'
            '</package>'
        )
        c1 = '<html><body><h1>Chapter One</h1><p>Text in chapter 1.</p></body></html>'
        c2 = '<html><body><h1>Chapter Two</h1><p>Text in chapter 2.</p></body></html>'
        c3 = '<html><body><h1>Chapter Three</h1><p>Text in chapter 3.</p></body></html>'

        with zipfile.ZipFile(in_epub, "w") as zf:
            zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
            zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/content.opf", opf_xml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/c1.xhtml", c1, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/c2.xhtml", c2, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/c3.xhtml", c3, compress_type=zipfile.ZIP_DEFLATED)

        done_order: list[int] = []
        job_store = JobStore(os.path.join(self.tmpdir, "job_test.db"))

        translate_epub(
            in_epub,
            out_epub,
            self.translator,
            job_store=job_store,
            chapter_done_cb=done_order.append,
        )

        self.assertEqual(done_order, [0, 1, 2])
        from job_store import compute_file_hash
        bhash = compute_file_hash(in_epub)
        job_id = job_store.make_job_id(bhash, self.translator.engine_name, self.translator.model_id, self.translator.source_lang, self.translator.target_lang)
        chapters = job_store.get_chapters(job_id)
        self.assertEqual(len(chapters), 3)
        for ch in chapters:
            self.assertEqual(ch["status"], "done")
            self.assertGreater(ch["total_segments"], 0)
        job_store.close()

    def test_job_cancellation_and_resumption(self) -> None:
        """Cancellation leaves finished chapters done, resuming uses cache."""
        in_epub = os.path.join(self.tmpdir, "cancel_test.epub")
        out_epub = os.path.join(self.tmpdir, "cancel_test_out.epub")

        container_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
            '</container>'
        )
        opf_xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="BookId">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Cancel Test</dc:title></metadata>'
            '<manifest>'
            '<item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c2" href="c2.xhtml" media-type="application/xhtml+xml"/>'
            '</manifest>'
            '<spine><itemref idref="c1"/><itemref idref="c2"/></spine>'
            '</package>'
        )
        c1 = '<html><body><h1>Chapter 1</h1><p>Segment in one.</p></body></html>'
        c2 = '<html><body><h1>Chapter 2</h1><p>Segment in two.</p></body></html>'

        with zipfile.ZipFile(in_epub, "w") as zf:
            zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
            zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/content.opf", opf_xml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/c1.xhtml", c1, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/c2.xhtml", c2, compress_type=zipfile.ZIP_DEFLATED)

        cancelled_flag = [False]
        def cancel_check():
            return cancelled_flag[0]

        def on_ch_done(idx):
            if idx == 0:
                cancelled_flag[0] = True

        from translator_engine import TranslationCancelled
        job_store = JobStore(os.path.join(self.tmpdir, "cancel_job.db"))

        with self.assertRaises(TranslationCancelled):
            translate_epub(
                in_epub,
                out_epub,
                self.translator,
                job_store=job_store,
                chapter_done_cb=on_ch_done,
                cancel_check=cancel_check,
            )

        from job_store import compute_file_hash
        bhash = compute_file_hash(in_epub)
        job_id = job_store.make_job_id(bhash, self.translator.engine_name, self.translator.model_id, self.translator.source_lang, self.translator.target_lang)
        chaps = job_store.get_chapters(job_id)
        self.assertEqual(chaps[0]["status"], "done")
        self.assertIn(chaps[1]["status"], ("queued", "translating"))

        # Second run: chapter 1 is already in cache!
        uncached_calls: list[list[str]] = []
        class CountingTranslator(MockTranslator):
            def _translate_uncached(self, items, **kwargs):
                uncached_calls.append(items)
                return super()._translate_uncached(items, **kwargs)

        tr2 = CountingTranslator(cache=self.cache)
        translate_epub(in_epub, out_epub, tr2, job_store=job_store)
        chaps_after = job_store.get_chapters(job_id)
        self.assertEqual(chaps_after[0]["status"], "done")
        self.assertEqual(chaps_after[1]["status"], "done")
        # Only chapter 2 segments were uncached
        all_uncached_texts = [txt for call in uncached_calls for txt in call]
        self.assertTrue(all("Segment in one" not in t for t in all_uncached_texts))
        job_store.close()

    def test_chapter_runner_grouping(self) -> None:
        """Consecutive units are grouped up to preferred_group_size."""
        from chapter_runner import Unit, run_units

        # 10 units with 10 texts each (100 total)
        units = [
            Unit(index=i, title=f"Chapter {i+1}", kind="chapter", texts=[f"Paragraph {i}.{j}" for j in range(10)])
            for i in range(10)
        ]

        batch_sizes: list[int] = []
        class BatchSizingTranslator(MockTranslator):
            preferred_group_size = 35  # should group 4 units (40 texts), then 4 (40 texts), then 2 (20 texts)
            def translate_batch(self, texts, **kwargs):
                batch_sizes.append(len(texts))
                return super().translate_batch(texts, **kwargs)

        tr = BatchSizingTranslator(cache=self.cache)
        results = run_units(units, tr)
        self.assertEqual(len(results), 10)
        self.assertEqual(sum(batch_sizes), 100)
        self.assertTrue(all(sz >= 20 for sz in batch_sizes))
        # Group size was 35, so first batch had 40 items (4 units), second had 40 (4 units), third had 20 (2 units)
        self.assertEqual(batch_sizes, [40, 40, 20])

    def test_chapter_range_partial_translation(self) -> None:
        """Translating range 2-3 of a 4-chapter EPUB must leave chapters 1 & 4 in original language."""
        in_epub = os.path.join(self.tmpdir, "range_test.epub")
        out_path = native_app.resolve_clean_output_path(
            self.tmpdir, "range_test", ".epub", chapter_range=(2, 3)
        )
        self.assertIn("_cap2-3.epub", out_path)

        container_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
            '</container>'
        )
        opf_xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="BookId">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Range Test</dc:title></metadata>'
            '<manifest>'
            '<item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c2" href="c2.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c3" href="c3.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c4" href="c4.xhtml" media-type="application/xhtml+xml"/>'
            '</manifest>'
            '<spine><itemref idref="c1"/><itemref idref="c2"/><itemref idref="c3"/><itemref idref="c4"/></spine>'
            '</package>'
        )
        c1 = '<html><body><h1>Chapter 1</h1><p>Hello in chapter one.</p></body></html>'
        c2 = '<html><body><h1>Chapter 2</h1><p>Hello in chapter two.</p></body></html>'
        c3 = '<html><body><h1>Chapter 3</h1><p>Hello in chapter three.</p></body></html>'
        c4 = '<html><body><h1>Chapter 4</h1><p>Hello in chapter four.</p></body></html>'

        with zipfile.ZipFile(in_epub, "w") as zf:
            zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
            zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/content.opf", opf_xml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/c1.xhtml", c1, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/c2.xhtml", c2, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/c3.xhtml", c3, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/c4.xhtml", c4, compress_type=zipfile.ZIP_DEFLATED)

        # Test list_book_units
        from pipeline import list_book_units
        detected_units = list_book_units(in_epub)
        self.assertEqual(len(detected_units), 4)

        translate_book(
            input_path=in_epub,
            output_path=out_path,
            translator=self.translator,
            chapter_range=(2, 3),
        )

        with zipfile.ZipFile(out_path, "r") as zout:
            c1_out = zout.read("OEBPS/c1.xhtml").decode("utf-8")
            c2_out = zout.read("OEBPS/c2.xhtml").decode("utf-8")
            c3_out = zout.read("OEBPS/c3.xhtml").decode("utf-8")
            c4_out = zout.read("OEBPS/c4.xhtml").decode("utf-8")

        # Chapter 1 & 4 must NOT be translated ("Hello" remains, not "Olá")
        self.assertIn("Hello in chapter one.", c1_out)
        self.assertNotIn("Olá in chapter one.", c1_out)

        self.assertIn("Olá in chapter two.", c2_out)
        self.assertIn("Olá in chapter three.", c3_out)

        self.assertIn("Hello in chapter four.", c4_out)
        self.assertNotIn("Olá in chapter four.", c4_out)

    def test_openai_compatible_translator_and_profiles(self) -> None:
        """OpenAICompatibleTranslator correctly formats payload, headers, retries 429, and preserves order with workers."""
        from translator_engine import OpenAICompatibleTranslator
        from providers import ProviderProfile

        profile = ProviderProfile(
            id="groq-test",
            name="Groq Test",
            base_url="https://api.groq.com/openai/v1",
            model="llama-3.3-70b-versatile",
            temperature=0.1,
            workers=4,
            cache_namespace="groq",
        )
        profile.set_api_key("gsk_test_key_123")

        tr = OpenAICompatibleTranslator(
            base_url=profile.base_url,
            api_key=profile.get_api_key(),
            model=profile.model,
            temperature=profile.temperature,
            workers=profile.workers,
            cache_namespace=profile.cache_namespace,
            cache=self.cache,
        )

        captured_requests = []
        retry_counts = [0]

        class FakeResponse:
            def __init__(self, status_code, data, headers=None):
                self.status_code = status_code
                self._data = data
                self.headers = headers or {}

            def raise_for_status(self):
                if self.status_code >= 400:
                    import requests
                    err = requests.HTTPError(f"HTTP {self.status_code}")
                    err.response = self
                    raise err

            def json(self):
                return self._data

        def fake_post(url, headers=None, json=None, timeout=None):
            captured_requests.append({"url": url, "headers": headers, "json": json})
            # Simulate 1 rate-limit retry on first call
            if retry_counts[0] == 0:
                retry_counts[0] += 1
                return FakeResponse(429, {}, headers={"Retry-After": "0.01"})

            # Parse requested seg ids
            content = json["messages"][1]["content"]
            import re
            matches = re.findall(r'<seg\s+id=[\"\']?(\d+)[\"\']?>([\s\S]*?)</seg>', content)
            resp_segs = "".join(f'<seg id="{m[0]}">Traduzido {m[1]}</seg>' for m in matches)
            return FakeResponse(200, {
                "choices": [{"message": {"content": resp_segs}}],
                "usage": {"completion_tokens": 42},
            })

        with patch("translator_engine.requests.post", side_effect=fake_post), patch("time.sleep"):
            items = [f"Item number {i}" for i in range(20)]
            translated = tr.translate_batch(items)

        self.assertEqual(len(translated), 20)
        for i in range(20):
            self.assertEqual(translated[i], f"Traduzido Item number {i}")

        # Check payload and headers of requests
        self.assertGreater(len(captured_requests), 0)
        first_req = captured_requests[0]
        self.assertEqual(first_req["url"], "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(first_req["headers"]["Authorization"], "Bearer gsk_test_key_123")
        self.assertEqual(first_req["json"]["model"], "llama-3.3-70b-versatile")
        self.assertEqual(first_req["json"]["temperature"], 0.1)

    def test_translate_preview_does_not_cache(self) -> None:
        """translate_preview returns translation, latency, and tps without writing to cache."""
        from translator_engine import OpenAICompatibleTranslator

        tr = OpenAICompatibleTranslator(
            base_url="http://localhost:11434/v1",
            model="test-preview-model",
            cache=self.cache,
        )

        class FakeResponse:
            status_code = 200
            def raise_for_status(self): pass
            def json(self):
                return {
                    "choices": [{"message": {"content": "Parágrafo traduzido para teste."}}],
                    "usage": {"completion_tokens": 15},
                }

        initial_count = self.cache.count()
        with patch("translator_engine.requests.post", return_value=FakeResponse()):
            res, latency_ms, tps = tr.translate_preview("Paragraph to preview.")

        self.assertEqual(res, "Parágrafo traduzido para teste.")
        self.assertGreaterEqual(latency_ms, 0.0)
        self.assertEqual(self.cache.count(), initial_count, "Preview must NOT write to cache")

    def test_editorial_postprocess(self) -> None:
        """Verify Brazilian editorial post-processing rules and safety constraints."""
        from postprocess import (
            apply_editorial_postprocess,
            normalize_ellipsis,
            normalize_spaces,
            quotes_to_em_dash,
        )

        # 1. Ellipsis
        self.assertEqual(normalize_ellipsis("E então... acabou."), "E então… acabou.")
        self.assertEqual(normalize_ellipsis("E então..... acabou."), "E então..... acabou.")

        # 2. Spaces
        self.assertEqual(normalize_spaces("Palavra  com   muitos    espaços ."), "Palavra com muitos espaços.")
        self.assertEqual(normalize_spaces("Texto ( com espaço ) e vírgula , aqui ."), "Texto (com espaço) e vírgula, aqui.")

        # 3. Dialogue dashes
        # Valid cases:
        self.assertEqual(quotes_to_em_dash('“Fala.”'), "— Fala.")
        self.assertEqual(quotes_to_em_dash('“Fala,” disse ele.'), "— Fala — disse ele.")
        self.assertEqual(quotes_to_em_dash('“Fala,” disse ele. “Mais fala.”'), "— Fala — disse ele. — Mais fala.")
        self.assertEqual(quotes_to_em_dash('“Fala?” perguntou ela.'), "— Fala? — perguntou ela.")
        self.assertEqual(
            quotes_to_em_dash('“Boa noite, Madam Magician”, disse Lumian. “Tenho algo a discutir.”'),
            "— Boa noite, Madam Magician — disse Lumian. — Tenho algo a discutir.",
        )
        self.assertEqual(
            quotes_to_em_dash('“Caso contrário?”, Franca respondeu com um sorriso.'),
            "— Caso contrário? — Franca respondeu com um sorriso.",
        )
        self.assertEqual(
            quotes_to_em_dash('“Eu pensei que era Bartender,” Lumian provocou.'),
            "— Eu pensei que era Bartender — Lumian provocou.",
        )
        self.assertEqual(
            quotes_to_em_dash('“Isso deriva daquele em que eles acreditam”, a voz de Lumian parecia emergir.'),
            "— Isso deriva daquele em que eles acreditam — a voz de Lumian parecia emergir.",
        )

        # Negative cases (should not alter):
        # Paragraph does not start with quote
        self.assertEqual(quotes_to_em_dash('Ele disse: “não”.'), 'Ele disse: “não”.')
        # Odd number of quotes
        self.assertEqual(quotes_to_em_dash('“Fala sem fechar.'), '“Fala sem fechar.')
        # Inline tags inside quotes
        self.assertEqual(quotes_to_em_dash('“Fala com <t0>tag</t0> aqui.”'), '“Fala com <t0>tag</t0> aqui.”')

        # Full pipeline
        raw = '  “Espere...   não vá !” disse ele .  '
        expected = '  — Espere… não vá! — disse ele.  '
        self.assertEqual(apply_editorial_postprocess(raw, enable_dialogue_dash=True), expected)

    def test_google_protected_tokens_and_glossary(self) -> None:
        """GoogleBatchTranslator protects keep tokens, restores them, falls back on loss, and substitutes translate terms."""
        glossary = Glossary.parse_text(
            "Li Ximing = (manter)\n"
            "Golden Tang Gate = Portão Tang Dourado\n"
        )
        gt = GoogleBatchTranslator(source_lang="en", target_lang="pt", glossary=glossary, cache=self.cache)

        # 1. Success case: token survives
        seen_payloads = []
        def fake_google_success(payload):
            seen_payloads.append(payload)
            # Simulated translation preserving ⟦ZQX0⟧ and keeping Golden Tang Gate untranslated
            return payload.replace("walked silently.", "caminhou em silêncio.")

        with patch.object(gt, "_request_google", side_effect=fake_google_success):
            out = gt.translate_batch(["Li Ximing visited the Golden Tang Gate."])

        # Token ⟦ZQX0⟧ should have been sent instead of Li Ximing
        self.assertTrue(any("⟦ZQX0⟧" in p for p in seen_payloads))
        # Result should restore Li Ximing and substitute Golden Tang Gate -> Portão Tang Dourado
        self.assertEqual(out[0], "Li Ximing visited the Portão Tang Dourado.")

        # 2. Fallback case: token is lost/dropped by Google
        def fake_google_drops_token(payload):
            if "⟦ZQX0⟧" in payload:
                # Deliberately drop token
                return "caminhou em silêncio."
            # Fallback retranslation without token
            return "Li Ximing caminhou em silêncio sem token."

        with patch.object(gt, "_request_google", side_effect=fake_google_drops_token):
            out_fallback = gt.translate_batch(["Li Ximing walked silently."])

        self.assertEqual(out_fallback[0], "Li Ximing caminhou em silêncio sem token.")

    def test_google_adaptive_backoff_429(self) -> None:
        """Three consecutive 429 errors reduce worker count to 1 and trigger backoff delay."""
        gt = GoogleBatchTranslator(source_lang="en", target_lang="pt", cache=self.cache)
        GoogleBatchTranslator._consecutive_429 = 0

        self.assertEqual(gt._current_workers(), 4)

        sleep_calls = []
        with patch("time.sleep", side_effect=sleep_calls.append):
            gt._record_429()
            gt._record_429()
            self.assertEqual(gt._current_workers(), 4)
            gt._record_429()  # 3rd 429
            self.assertEqual(gt._current_workers(), 1)
            self.assertTrue(any(s >= 10.0 for s in sleep_calls))

        # Reset
        GoogleBatchTranslator._consecutive_429 = 0

    def test_book_analyzer_statistical(self) -> None:
        """Statistical analyzer extracts capitalized entities mid-sentence and filters stopwords."""
        epub_path = os.path.join(self.tmpdir, "test_analyzer.epub")
        # Build synthetic epub
        with zipfile.ZipFile(epub_path, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            z.writestr(
                "META-INF/container.xml",
                """<?xml version="1.0"?>
                <container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
                  <rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles>
                </container>""",
            )
            z.writestr(
                "content.opf",
                """<?xml version="1.0" encoding="utf-8"?>
                <package xmlns="http://www.idpf.org/2007/opf" version="2.0">
                  <manifest>
                    <item id="c1" href="chap1.html" media-type="application/xhtml+xml"/>
                  </manifest>
                  <spine><itemref idref="c1"/></spine>
                </package>""",
            )
            html = """<html><body>
            <p>The ancient sect was located in the mountains. He met Li Ximing near the stream.</p>
            <p>Later, Li Ximing brandished the Sword of Heaven. She watched from afar.</p>
            <p>It was rumored that Li Ximing possessed great courage and a <em>Golden Bell</em>.</p>
            </body></html>"""
            z.writestr("chap1.html", html)

        res = analyze_book(epub_path, top_limit=50)
        terms = [t.term for t in res.top_terms]
        self.assertIn("Li Ximing", terms)
        # Verify stopwords like "The", "He", "She", "It" are filtered
        self.assertNotIn("The", terms)
        self.assertNotIn("He", terms)
        self.assertNotIn("She", terms)

    def test_qa_validation(self) -> None:
        """Verify QA heuristics identify translation defects accurately."""
        # 1. Empty translation
        issues_empty = check_segment("Non-empty source", "")
        self.assertTrue(any("vazia" in i.lower() for i in issues_empty))

        # 2. Identical text
        issues_id = check_segment("This is a fairly long sentence in English.", "This is a fairly long sentence in English.")
        self.assertTrue(any("idêntico" in i.lower() for i in issues_id))

        # 3. Mismatched tags
        issues_tags = check_segment("Hello <t0>world</t0>", "Olá mundo")
        self.assertTrue(any("tags" in i.lower() for i in issues_tags))

        # 4. Glued punctuation
        issues_punct = check_segment("First sentence. Second sentence.", "Primeira frase.Segunda frase.")
        self.assertTrue(any("colada" in i.lower() for i in issues_punct))

        # 5. Length ratio anomaly
        issues_ratio = check_segment(
            "This is a relatively substantial sentence designed to test whether the output is abnormally shortened.",
            "Sim.",
        )
        self.assertTrue(any("curta" in i.lower() for i in issues_ratio))

        # 6. Glossary keep term missing
        g = Glossary([GlossaryEntry(source="Li Ximing", target="Li Ximing", strategy="keep")])
        issues_gloss = check_segment("Li Ximing entered the hall.", "O guerreiro entrou no salão.", glossary=g)
        self.assertTrue(any("protegido" in i.lower() for i in issues_gloss))

        # 7. Compliant segment
        issues_clean = check_segment("Li Ximing entered the hall.", "Li Ximing entrou no salão.", glossary=g)
        self.assertEqual(len(issues_clean), 0)

        # 8. Batch aggregation
        batch_data = [
            ("k1", "Hello <t0>world</t0>", "Olá mundo"),
            ("k2", "Normal text here.", "Texto normal aqui."),
        ]
        report = run_qa_batch(batch_data)
        self.assertEqual(report["total_checked"], 2)
        self.assertEqual(report["total_problematic"], 1)

    def test_hybrid_translator_success_and_fallback(self) -> None:
        """HybridTranslator uses Google draft and refines via LLM, falling back gracefully on failure."""
        profile = ProviderProfile(
            id="rev-test",
            name="Reviewer",
            base_url="http://mock-rev/v1",
            model="rev-model",
            workers=1,
            temperature=0.2,
            cache_namespace="rev",
        )
        ht = HybridTranslator(
            reviewer_profile=profile,
            cache=self.cache,
        )
        self.assertEqual(ht.model_id, "google+rev-model")

        # Case 1: Successful revision
        with patch.object(ht.google, "translate_batch", return_value=["Li Ximing foi para a floresta."]):
            with patch.object(
                ht.reviewer,
                "_call_chat",
                return_value='<seg id="0">Li Ximing adentrou a floresta com calma.</seg>',
            ):
                out = ht.translate_batch(["Li Ximing went into the forest."])
        self.assertEqual(out[0], "Li Ximing adentrou a floresta com calma.")

        # Case 2: Reviewer failure / invalid tags -> graceful fallback to Google draft
        with patch.object(ht.google, "translate_batch", return_value=["Rascunho do Google mantido."]):
            with patch.object(ht.reviewer, "_call_chat", side_effect=Exception("API Error")):
                out_fb = ht.translate_batch(["Google draft preserved."])
        self.assertEqual(out_fb[0], "Rascunho do Google mantido.")

    def test_preceding_context_injection(self) -> None:
        """Preceding context from earlier segments is injected into OpenAI-compatible prompt."""
        translator = OpenAICompatibleTranslator(
            base_url="http://localhost:11434/v1",
            model="test-llm",
            cache=self.cache,
        )
        translator._current_ordered_texts = ["First line.", "Second line.", "Third line."]
        translator._current_results = ["Primeira linha.", "Segunda linha.", None]
        translator._current_core_to_first_idx = {"Third line.": 2}

        seen_payloads = []

        class MockResponse:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "choices": [
                        {"message": {"content": '<seg id="0">Terceira linha.</seg>'}}
                    ]
                }

        def fake_post(url, json=None, headers=None, timeout=None):
            seen_payloads.append(json)
            return MockResponse()

        with patch("requests.post", side_effect=fake_post):
            res = translator._translate_group(["Third line."])

        self.assertEqual(res[0], "Terceira linha.")
        self.assertTrue(len(seen_payloads) > 0)
        user_content = seen_payloads[0]["messages"][1]["content"]
        self.assertIn("Contexto anterior", user_content)
        self.assertIn("First line.", user_content)
        self.assertIn("Segunda linha.", user_content)

    def test_cache_only_translator_and_partial_export(self) -> None:
        """CacheOnlyTranslator generates partial EPUB with cached chapters translated and rest untouched."""
        in_epub = os.path.join(self.tmpdir, "sample_4ch.epub")
        out_partial = os.path.join(self.tmpdir, "sample_partial.epub")

        # 4-chapter EPUB
        with zipfile.ZipFile(in_epub, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            z.writestr(
                "META-INF/container.xml",
                """<?xml version="1.0"?>
                <container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
                  <rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles>
                </container>""",
            )
            z.writestr(
                "content.opf",
                """<?xml version="1.0" encoding="utf-8"?>
                <package xmlns="http://www.idpf.org/2007/opf" version="2.0">
                  <manifest>
                    <item id="c1" href="chap1.html" media-type="application/xhtml+xml"/>
                    <item id="c2" href="chap2.html" media-type="application/xhtml+xml"/>
                    <item id="c3" href="chap3.html" media-type="application/xhtml+xml"/>
                    <item id="c4" href="chap4.html" media-type="application/xhtml+xml"/>
                  </manifest>
                  <spine>
                    <itemref idref="c1"/><itemref idref="c2"/><itemref idref="c3"/><itemref idref="c4"/>
                  </spine>
                </package>""",
            )
            z.writestr("chap1.html", "<html><body><p>Hello world from chapter one.</p></body></html>")
            z.writestr("chap2.html", "<html><body><p>Hello world from chapter two.</p></body></html>")
            z.writestr("chap3.html", "<html><body><p>Hello world from chapter three.</p></body></html>")
            z.writestr("chap4.html", "<html><body><p>Hello world from chapter four.</p></body></html>")

        # Pre-cache only chapters 1 and 2
        k1 = self.translator._cache_key("Hello world from chapter one.")
        k2 = self.translator._cache_key("Hello world from chapter two.")
        self.cache.set(k1, "Hello world from chapter one.", "Olá mundo do capítulo um.")
        self.cache.set(k2, "Hello world from chapter two.", "Olá mundo do capítulo dois.")

        # Export partial
        export_partial(
            input_path=in_epub,
            output_path=out_partial,
            base_translator=self.translator,
            cache=self.cache,
        )

        with zipfile.ZipFile(out_partial, "r") as z_out:
            c1_out = z_out.read("chap1.html").decode("utf-8")
            c2_out = z_out.read("chap2.html").decode("utf-8")
            c3_out = z_out.read("chap3.html").decode("utf-8")
            c4_out = z_out.read("chap4.html").decode("utf-8")

        self.assertIn("Olá mundo do capítulo um.", c1_out)
        self.assertIn("Olá mundo do capítulo dois.", c2_out)
        # Chapters 3 and 4 were not cached, so they remain in English untouched
        self.assertIn("Hello world from chapter three.", c3_out)
        self.assertIn("Hello world from chapter four.", c4_out)

    def test_manual_translation_cache_protection(self) -> None:
        """Manual translation edits (manual=1) are strictly preserved against automatic set_many overwrites."""
        key = "test_key_manual"
        src = "The hero stood tall."
        manual_edit = "O herói permaneceu altivo (edição manual)."
        auto_overwrite = "O herói ficou de pé (automático)."

        # 1. Set manual edit
        self.cache.set(key, src, manual_edit, manual=1)
        self.assertEqual(self.cache.get(key), manual_edit)

        # 2. Automated batch tries to overwrite
        self.cache.set_many([(key, src, auto_overwrite)])
        self.assertEqual(self.cache.get(key), manual_edit)  # Must still be manual edit!

        # 3. New manual edit can overwrite existing manual edit
        new_manual = "O herói permaneceu de pé com bravura."
        self.cache.set(key, src, new_manual, manual=1)
        self.assertEqual(self.cache.get(key), new_manual)

    def test_compact_format_and_streaming(self) -> None:
        """Compact format [[N]] parses correctly, bisects on missing markers, and supports SSE streaming."""
        tr = OpenAICompatibleTranslator(
            base_url="http://localhost:11434/v1",
            model="compact-model",
            compact_format=True,
            cache=self.cache,
        )

        # 1. Successful compact parsing
        class MockCompactResponse:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "choices": [
                        {
                            "message": {
                                "content": "[[0]] Linha zero traduzida.\n[[1]] Linha um traduzida."
                            }
                        }
                    ]
                }

        with patch("requests.post", return_value=MockCompactResponse()):
            res = tr._translate_group(["Line zero.", "Line one."])
        self.assertEqual(res, ["Linha zero traduzida.", "Linha um traduzida."])

        # 2. SSE streaming incremental callback
        sse_lines = [
            b'data: {"choices": [{"delta": {"content": "[[0]] Segmento zero"}}]}',
            b'data: {"choices": [{"delta": {"content": "\\n[[1]] Segmento um"}}]}',
            b'data: {"choices": [{"delta": {"content": " finalizado\\n"}}]}',
            b'data: [DONE]',
        ]

        class MockSSEResponse:
            status_code = 200

            def raise_for_status(self):
                pass

            def iter_lines(self):
                return iter(sse_lines)

        emitted_segments = {}

        def _on_seg(idx, text):
            emitted_segments[idx] = text

        with patch("requests.post", return_value=MockSSEResponse()):
            tr._call_chat_stream("sys", "user", on_segment=_on_seg)

        self.assertIn(0, emitted_segments)
        self.assertEqual(emitted_segments[0], "Segmento zero")
        self.assertIn(1, emitted_segments)
        self.assertIn("Segmento um", emitted_segments[1])

    def test_book_glossary_persistence(self) -> None:
        """Verify load_book_glossary and save_book_glossary persist and retrieve cleanly without NameError."""
        book_hash = "test_hash_12345"
        g = Glossary(entries=[GlossaryEntry(source="Hero", target="Herói", category="person")])
        save_book_glossary(book_hash, g)

        loaded = load_book_glossary(book_hash)
        self.assertEqual(len(loaded.entries), 1)
        self.assertEqual(loaded.entries[0].source, "Hero")
        self.assertEqual(loaded.entries[0].target, "Herói")

        # Cleanup
        from glossary import get_book_glossary_path
        p = get_book_glossary_path(book_hash)
        if os.path.exists(p):
            os.remove(p)

    def test_native_app_start_translation_flow(self) -> None:
        """Verify native_app MainWindow initializes and triggers translation completely offline/isolated."""
        from PySide6.QtWidgets import QApplication
        from native_app import MainWindow

        _app = QApplication.instance() or QApplication([])
        iso_settings = os.path.join(self.tmpdir, "ui_settings.json")
        iso_out = os.path.join(self.tmpdir, "ui_outputs")
        iso_gloss_dir = os.path.join(self.tmpdir, "ui_glossaries")
        iso_db = os.path.join(self.tmpdir, "ui_cache.db")

        sample_epub = os.path.join(self.tmpdir, "ui_flow_test.epub")
        create_sample_epub(sample_epub)

        with (
            patch.object(native_app, "SETTINGS_PATH", iso_settings),
            patch.object(native_app, "DEFAULT_OUTPUT_DIR", iso_out),
            patch.object(native_app, "TranslationCache", lambda: TranslationCache(iso_db)),
            patch.object(native_app.StatusWorker, "start", lambda _s: None),
            patch.object(native_app.TranslationWorker, "start", lambda _s: None),
            patch("app_paths.get_glossaries_dir", return_value=iso_gloss_dir),
        ):
            os.makedirs(iso_gloss_dir, exist_ok=True)
            win = MainWindow()
            try:
                win._set_input_file(sample_epub)
                idx_local = win.engine_combo.findData("local_llm")
                self.assertGreaterEqual(idx_local, 0)
                win.engine_combo.setCurrentIndex(idx_local)
                self.assertEqual(win.provider_combo.count() >= 1, True)

                idx = win.engine_combo.findData("google")
                win.engine_combo.setCurrentIndex(idx)
                win._start_translation()
                self.assertIsNotNone(win.trans_worker)
                self.assertEqual(win.trans_worker.settings["engine"], "google")
                self.assertTrue(win.trans_worker.output_path.startswith(os.path.abspath(iso_out)))
            finally:
                win.ui_update_timer.stop()
                win.reader_refresh_timer.stop()
                win.close()

    def test_app_paths_migration(self) -> None:
        """Legacy files migrate once into target_dir without overwriting existing data or pairing stale WAL."""
        legacy = os.path.join(self.tmpdir, "legacy")
        target = os.path.join(self.tmpdir, "target")
        os.makedirs(os.path.join(legacy, "glossaries"), exist_ok=True)
        os.makedirs(target, exist_ok=True)

        with open(os.path.join(legacy, "cache.db"), "wb") as f:
            f.write(b"LEGACY_DB")
        with open(os.path.join(legacy, "cache.db-wal"), "wb") as f:
            f.write(b"LEGACY_WAL")
        with open(os.path.join(legacy, "providers.json"), "w", encoding="utf-8") as f:
            f.write('[{"id": "gemini_flash"}]')
        with open(os.path.join(legacy, "settings.json"), "w", encoding="utf-8") as f:
            f.write('{"output_dir": "D:/Books"}')
        with open(os.path.join(legacy, "glossaries", "abc.json"), "w", encoding="utf-8") as f:
            f.write("{}")

        # Pre-existing target providers.json must NOT be overwritten
        with open(os.path.join(target, "providers.json"), "w", encoding="utf-8") as f:
            f.write('[{"id": "existing"}]')

        migrated = migrate_legacy_data(legacy, target)
        self.assertIn("cache.db", migrated)
        self.assertIn("cache.db-wal", migrated)
        self.assertIn("settings.json", migrated)
        self.assertIn("glossaries", migrated)
        self.assertNotIn("providers.json", migrated)
        with open(os.path.join(target, "providers.json"), encoding="utf-8") as f:
            self.assertIn("existing", f.read())

        # Re-running migration after target cache.db exists must do nothing
        migrated2 = migrate_legacy_data(legacy, target)
        self.assertEqual(migrated2, [])

    def test_openai_preferred_group_size_and_workers(self) -> None:
        """OpenAICompatibleTranslator groups short chapters up to max_batch_items * workers and runs workers in parallel."""
        tr = OpenAICompatibleTranslator(
            base_url="https://api.example.com/v1",
            api_key="k",
            model="fast-model",
            workers=2,
            max_batch_items=5,
            max_batch_chars=10000,
            compact_format=True,
            cache=self.cache,
        )
        self.assertEqual(tr.preferred_group_size, 10)

        units = [Unit(index=i, title=f"P{i}", kind="page", texts=[f"Sentence {i}."]) for i in range(10)]
        batch_call_sizes = []
        http_calls = []

        orig_tb = tr.translate_batch

        def spy_tb(texts, **kwargs):
            batch_call_sizes.append(len(texts))
            return orig_tb(texts, **kwargs)

        def fake_post(url, headers=None, json=None, timeout=None, **_kw):
            content = json["messages"][1]["content"]
            import re as _re
            ids = _re.findall(r"\[\[(\d+)\]\][ \t]*([^\n\r]*)", content)
            http_calls.append(len(ids))
            out_text = "\n".join(f"[[{idx}]] Trad {txt}" for idx, txt in ids)

            class _Resp:
                status_code = 200
                def raise_for_status(self): pass
                def json(self):
                    return {"choices": [{"message": {"content": out_text}}]}

            return _Resp()

        with patch.object(tr, "translate_batch", side_effect=spy_tb):
            with patch("requests.post", side_effect=fake_post):
                out = run_units(units, tr)

        self.assertEqual(batch_call_sizes, [10])
        self.assertEqual(sorted(http_calls), [5, 5])
        self.assertEqual([u[0] for u in out], [f"Trad Sentence {i}." for i in range(10)])

    def test_openai_429_retry_delay_and_no_silent_passthrough(self) -> None:
        """Exhausting 429 retries raises RuntimeError cleanly (reading JSON retryDelay) instead of returning English."""
        tr = OpenAICompatibleTranslator(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key="test",
            model="gemini-3.5-flash-lite",
            workers=1,
            max_batch_items=5,
            cache=self.cache,
        )
        call_count = [0]

        class _Resp429:
            status_code = 429
            headers = {}
            text = '{"error": {"details": [{"retryDelay": "2.5s"}]}}'

            def raise_for_status(self):
                import requests as _rq
                raise _rq.HTTPError("429")

        sleep_calls = []

        def fake_post(*args, **kwargs):
            call_count[0] += 1
            return _Resp429()

        with (
            patch("requests.post", side_effect=fake_post),
            patch("time.sleep", side_effect=lambda s: sleep_calls.append(s)),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                tr.translate_batch(["Sentence one.", "Sentence two.", "Sentence three."])

        self.assertIn("429", str(ctx.exception))
        # Fails directly without exploding into 3x _translate_single calls per paragraph
        self.assertEqual(call_count[0], 7)  # 1 initial + 6 retries
        self.assertTrue(all(abs(s - 2.5) < 0.01 for s in sleep_calls))

    def test_openai_reasoning_effort_and_400_fallback(self) -> None:
        """Sends reasoning_effort='none' when set and cleanly strips it forever after HTTP 400."""
        import translator_engine

        translator_engine._UNSUPPORTED_REASONING_MODELS.discard(("https://api.example.com/v1", "gemini-2.5-flash"))
        tr = OpenAICompatibleTranslator(
            base_url="https://api.example.com/v1",
            model="gemini-2.5-flash",
            reasoning_effort="none",
            compact_format=True,
            cache=self.cache,
        )
        seen_payloads = []

        def fake_post(url, headers=None, json=None, timeout=None, **_kw):
            seen_payloads.append(dict(json))
            if len(seen_payloads) == 1:
                class _R400:
                    status_code = 400
                    text = "Unknown field reasoning_effort"
                    def raise_for_status(self): pass
                return _R400()

            content = json["messages"][1]["content"]
            import re as _re
            ids = _re.findall(r"\[\[(\d+)\]\][ \t]*([^\n\r]*)", content)
            out_text = "\n".join(f"[[{i}]] OK {t}" for i, t in ids)

            class _R200:
                status_code = 200
                def raise_for_status(self): pass
                def json(self):
                    return {"choices": [{"message": {"content": out_text}}]}
            return _R200()

        with patch("requests.post", side_effect=fake_post):
            res1 = tr.translate_batch(["First line."])
            res2 = tr.translate_batch(["Second line."])

        self.assertEqual(res1, ["OK First line."])
        self.assertEqual(res2, ["OK Second line."])
        self.assertEqual(seen_payloads[0].get("reasoning_effort"), "none")
        self.assertNotIn("reasoning_effort", seen_payloads[1])
        self.assertNotIn("reasoning_effort", seen_payloads[2])

    def test_ollama_dynamic_num_ctx_and_think_false(self) -> None:
        """OllamaTranslator scales num_ctx below 4096 for small batches and disables thinking on qwen3 models."""
        ol = OllamaTranslator(model="qwen3:4b", compact_format=True, cache=self.cache)
        seen_payloads = []

        def fake_post(url, json=None, timeout=None):
            seen_payloads.append(dict(json))
            if len(seen_payloads) == 1:
                class _R400:
                    status_code = 400
                    def raise_for_status(self): pass
                return _R400()

            class _R200:
                status_code = 200
                def raise_for_status(self): pass
                def json(self):
                    return {
                        "eval_count": 20,
                        "eval_duration": 500_000_000,
                        "message": {"content": "[[0]] Olá mundo."},
                    }
            return _R200()

        with patch("translator_engine.requests.post", side_effect=fake_post):
            out = ol.translate_batch(["Hello world."])

        self.assertEqual(out, ["Olá mundo."])
        self.assertEqual(seen_payloads[0].get("think"), False)
        self.assertNotIn("think", seen_payloads[1])
        ctx = seen_payloads[0]["options"]["num_ctx"]
        self.assertGreaterEqual(ctx, 1536)
        self.assertLess(ctx, 4096)
        self.assertEqual(ctx % 512, 0)

    def test_hybrid_parallel_glossary_and_fallback_not_cached(self) -> None:
        """HybridTranslator injects glossary, runs sub-batches in parallel, and never caches fallback drafts."""
        profile = ProviderProfile(
            id="rev-par",
            name="Rev",
            base_url="http://mock-rev/v1",
            model="rev-model",
            workers=2,
            max_batch_items=2,
            max_batch_chars=2000,
            cache_namespace="rev",
        )
        gloss = Glossary(entries=[GlossaryEntry(source="Golden Bell", target="Golden Bell", strategy="keep")])
        ht = HybridTranslator(reviewer_profile=profile, glossary=gloss, cache=self.cache)
        seen_system_prompts = []

        def fake_call_chat(sys_p, user_p, cancel_check=None):
            seen_system_prompts.append(sys_p)
            import re as _re
            segs = _re.findall(r'<seg id="(\d+)">([\s\S]*?)</seg>', user_p)
            if any("FAIL_SUBBATCH" in body for _, body in segs):
                raise Exception("Transient timeout on subbatch 2")
            return "".join(f'<seg id="{idx}">Revisado {idx}</seg>' for idx, _ in segs)

        inputs = ["Golden Bell 1", "Golden Bell 2", "FAIL_SUBBATCH 3", "FAIL_SUBBATCH 4"]
        drafts = ["Rascunho 1", "Rascunho 2", "Rascunho 3", "Rascunho 4"]

        with (
            patch.object(ht.google, "translate_batch", return_value=drafts),
            patch.object(ht.reviewer, "_call_chat", side_effect=fake_call_chat),
        ):
            out = ht.translate_batch(inputs)

        self.assertEqual(out, ["Revisado 0", "Revisado 1", "Rascunho 3", "Rascunho 4"])
        self.assertTrue(any("Golden Bell" in sp for sp in seen_system_prompts))
        self.assertIsNotNone(self.cache.get(ht.cache_key_for("Golden Bell 1")))
        self.assertIsNone(self.cache.get(ht.cache_key_for("FAIL_SUBBATCH 3")))

    def test_delete_many_preserves_manual(self) -> None:
        """QA delete_many(preserve_manual=True) deletes automated rows but preserves manual=1 rows."""
        self.cache.set("k_man", "src1", "manual translation", manual=1)
        self.cache.set("k_auto", "src2", "auto translation", manual=0)
        self.cache.delete_many(["k_man", "k_auto"], preserve_manual=True)
        self.assertEqual(self.cache.get("k_man"), "manual translation")
        self.assertIsNone(self.cache.get("k_auto"))

    def test_extract_preview_snippet_and_job_store_batch(self) -> None:
        """extract_preview_snippet grabs fast snippet on EPUB/PDF; init_units_batch writes atomically."""
        in_epub = os.path.join(self.tmpdir, "prev.epub")
        create_sample_epub(in_epub)
        snip_epub = extract_preview_snippet(in_epub, min_chars=20)
        self.assertGreaterEqual(len(snip_epub), 20)

        in_pdf = os.path.join(self.tmpdir, "prev.pdf")
        create_sample_pdf(in_pdf)
        snip_pdf = extract_preview_snippet(in_pdf, min_chars=15)
        self.assertGreaterEqual(len(snip_pdf), 15)

        js = JobStore(self.cache.db_path)
        jid = js.create_or_resume_job("bh", in_epub, "out.epub", "mock", "m", "en", "pt", 2)
        js.init_units_batch(
            jid,
            [
                (0, "Cap 1", "chapter", ["A", "B"], ["kA", "kB"]),
                (1, "Cap 2", "chapter", ["C"], ["kC"]),
            ],
        )
        js.set_chapter_status(jid, 0, "done", 2)
        # Re-initializing must preserve done status for chapter 0
        js.init_units_batch(
            jid,
            [
                (0, "Cap 1", "chapter", ["A", "B"], ["kA", "kB"]),
                (1, "Cap 2", "chapter", ["C"], ["kC"]),
            ],
        )
        chaps = js.get_chapters(jid)
        self.assertEqual([c["status"] for c in chaps], ["done", "queued"])
        self.assertEqual(len(js.get_all_segments(jid)), 3)

    def test_sliding_context_receives_live_translations(self) -> None:
        """Subsequent batches see real prior translations in sliding context instead of '(ainda não traduzido)'."""
        tr = OpenAICompatibleTranslator(
            base_url="http://localhost:11434/v1",
            model="ctx-model",
            workers=1,
            max_batch_items=1,
            use_context=True,
            cache=self.cache,
        )
        captured_user_prompts = []

        def fake_post(url, headers=None, json=None, timeout=None, **_kw):
            u_prompt = json["messages"][1]["content"]
            captured_user_prompts.append(u_prompt)
            import re as _re
            m = _re.search(r'<seg id="0">([\s\S]*?)</seg>', u_prompt)
            txt = m.group(1) if m else ""

            class _Resp:
                status_code = 200
                def raise_for_status(self): pass
                def json(self):
                    return {"choices": [{"message": {"content": f'<seg id="0">PT({txt})</seg>'}}]}
            return _Resp()

        with patch("requests.post", side_effect=fake_post):
            out = tr.translate_batch(["Alpha line.", "Beta line.", "Gamma line."])

        self.assertEqual(out, ["PT(Alpha line.)", "PT(Beta line.)", "PT(Gamma line.)"])
        self.assertEqual(len(captured_user_prompts), 3)
        self.assertIn("PT(Alpha line.)", captured_user_prompts[1])
        self.assertIn("PT(Alpha line.)", captured_user_prompts[2])
        self.assertIn("PT(Beta line.)", captured_user_prompts[2])
        self.assertNotIn("(ainda não traduzido)", captured_user_prompts[2])

    def test_multiline_compact_and_partial_recovery(self) -> None:
        """_parse_compact_response handles multiline values and partial recovery re-translates only missing indices."""
        from translator_engine import _parse_compact_response

        raw = "[[0]]\nPrimeira linha\ncontinua\n[[1]] Segunda\n[[2]] Terceira"
        parsed = _parse_compact_response(raw, 3)
        self.assertEqual(parsed, {0: "Primeira linha\ncontinua", 1: "Segunda", 2: "Terceira"})

        tr = OpenAICompatibleTranslator(
            base_url="https://api.partial-test.example/v1",
            model="fast",
            compact_format=True,
            max_batch_items=10,
            cache=self.cache,
        )
        seen_prompts = []

        def fake_post(url, headers=None, json=None, timeout=None, **_kw):
            u = json["messages"][1]["content"]
            seen_prompts.append(u)
            if len(seen_prompts) == 1:
                # Miss index 3 out of 4
                content = "[[0]] Zero\n[[1]] Um\n[[2]] Dois"
            else:
                # Expect single recovery for Segment three only!
                content = "Três"

            class _Resp:
                status_code = 200
                def raise_for_status(self): pass
                def json(self):
                    return {"choices": [{"message": {"content": content}}]}
            return _Resp()

        with patch("requests.post", side_effect=fake_post):
            out = tr.translate_batch(["Zero.", "One.", "Two.", "Three."])

        self.assertEqual(out, ["Zero", "Um", "Dois", "Três"])
        self.assertEqual(len(seen_prompts), 2)
        self.assertEqual(seen_prompts[1].strip(), "Three.")

    def test_reasoning_effort_unsupported_cached_globally(self) -> None:
        """After one instance hits HTTP 400 on reasoning_effort, a new instance omits it on first call."""
        import translator_engine

        key = ("https://api.global-reason.example/v1", "test-lite")
        translator_engine._UNSUPPORTED_REASONING_MODELS.discard(key)

        sent_payloads = []

        def fake_post(url, headers=None, json=None, timeout=None, **_kw):
            sent_payloads.append(dict(json))
            if len(sent_payloads) == 1:
                class _R400:
                    status_code = 400
                    text = "reasoning_effort invalid"
                    def raise_for_status(self): pass
                return _R400()
            import re as _re
            ids = _re.findall(r"\[\[(\d+)\]\][ \t]*([^\n\r]*)", json["messages"][1]["content"])
            out_txt = "\n".join(f"[[{i}]] OK {t}" for i, t in ids)

            class _R200:
                status_code = 200
                def raise_for_status(self): pass
                def json(self):
                    return {"choices": [{"message": {"content": out_txt}}]}
            return _R200()

        tr1 = OpenAICompatibleTranslator(
            base_url=key[0], model=key[1], reasoning_effort="none", compact_format=True, cache=self.cache
        )
        tr2 = OpenAICompatibleTranslator(
            base_url=key[0], model=key[1], reasoning_effort="none", compact_format=True, cache=self.cache
        )
        with patch("requests.post", side_effect=fake_post):
            self.assertEqual(tr1.translate_batch(["One line."]), ["OK One line."])
            self.assertEqual(tr2.translate_batch(["Another line."]), ["OK Another line."])

        self.assertIn("reasoning_effort", sent_payloads[0])
        self.assertNotIn("reasoning_effort", sent_payloads[1])
        self.assertNotIn("reasoning_effort", sent_payloads[2])

    def test_should_cache_short_proper_names(self) -> None:
        """Short identical proper names/onomatopoeia cache while long untranslated sentences do not."""
        from translator_engine import _should_cache

        self.assertTrue(_should_cache("“Helian Wumeng.”", "“Helian Wumeng.”"))
        self.assertTrue(_should_cache("“Clang… clang… clang…”", "“Clang… clang… clang…”"))
        self.assertFalse(
            _should_cache(
                "This long English sentence was not translated because of rate limit.",
                "This long English sentence was not translated because of rate limit.",
            )
        )

    def test_job_store_get_segments_by_status_excludes_skipped(self) -> None:
        """JobStore.get_segments_by_status returns only segments whose chapter has matching status."""
        js = JobStore(self.cache.db_path)
        jid = js.create_or_resume_job("bhash_qa", "in.epub", "out.epub", "mock", "m", "en", "pt", 3)
        js.init_units_batch(
            jid,
            [
                (0, "[Capa]", "chapter", ["Cover"], ["kc"], "cover"),
                (1, "Cap. 1", "chapter", ["P1", "P2"], ["k1", "k2"], "chapter"),
                (2, "Cap. 2", "chapter", ["P3"], ["k3"], "chapter"),
            ],
        )
        js.set_chapter_status(jid, 0, "skipped", 0)
        js.set_chapter_status(jid, 1, "done", 2)
        js.set_chapter_status(jid, 2, "skipped", 0)

        chaps = js.get_chapters(jid)
        self.assertEqual(chaps[0]["section_type"], "cover")
        done_segs = js.get_segments_by_status(jid, ("done",))
        self.assertEqual([s["cache_key"] for s in done_segs], ["k1", "k2"])

    def test_section_classifier_and_skip_non_narrative(self) -> None:
        """Semantic classifier labels front/back matter and skip_non_narrative preserves them untouched."""
        from epub_processor import list_epub_units, translate_epub

        in_epub = os.path.join(self.tmpdir, "semantic_test.epub")
        out_epub = os.path.join(self.tmpdir, "semantic_test_out.epub")
        container_xml = (
            '<?xml version="1.0"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
            '</container>'
        )
        opf_xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/opf" version="3.0" unique-identifier="BookId">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Semantic</dc:title></metadata>'
            '<manifest>'
            '<item id="cov" href="cover.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="tp" href="title_page.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="copy" href="copyright.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
            '<item id="pro" href="prologue.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c12" href="ch012.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c4" href="ch004.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="app" href="appendix.xhtml" media-type="application/xhtml+xml"/>'
            '</manifest>'
            '<spine>'
            '<itemref idref="cov"/><itemref idref="tp"/><itemref idref="copy"/><itemref idref="nav"/>'
            '<itemref idref="pro"/><itemref idref="c12"/><itemref idref="c4"/><itemref idref="app"/>'
            '</spine>'
            '<guide><reference type="cover" href="cover.xhtml"/></guide>'
            '</package>'
        )
        files = {
            "OEBPS/cover.xhtml": '<html><body><p>Cover Title</p></body></html>',
            "OEBPS/title_page.xhtml": '<html><body><h1>Book Title</h1></body></html>',
            "OEBPS/copyright.xhtml": '<html><body><p>Copyright © 2026 All rights reserved.</p></body></html>',
            "OEBPS/nav.xhtml": '<html><body><nav epub:type="toc"><a href="ch012.xhtml">Ch 12</a></nav></body></html>',
            "OEBPS/prologue.xhtml": '<html><body><h1>Prologue: Origins</h1><p>Long ago.</p></body></html>',
            "OEBPS/ch012.xhtml": '<html><body><h1>Chapter 12: Under Cover</h1><p>Secret mission.</p></body></html>',
            "OEBPS/ch004.xhtml": '<html><body><h1>Chapter IV: The Trial</h1><p>Trial begins.</p></body></html>',
            "OEBPS/appendix.xhtml": '<html><body><h1>Appendix: Timeline</h1><p>Year 100.</p></body></html>',
        }
        with zipfile.ZipFile(in_epub, "w") as zf:
            zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
            zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/content.opf", opf_xml, compress_type=zipfile.ZIP_DEFLATED)
            for name, content in files.items():
                zf.writestr(name, content, compress_type=zipfile.ZIP_DEFLATED)

        units = list_epub_units(in_epub)
        self.assertEqual(
            [u["section_type"] for u in units],
            ["cover", "titlepage", "copyright", "toc", "prologue", "chapter", "chapter", "appendix"],
        )
        self.assertEqual([u["is_narrative"] for u in units], [False, False, False, False, True, True, True, False])
        self.assertEqual(units[5]["chapter_number"], "12")
        self.assertEqual(units[6]["chapter_number"], "IV")
        self.assertEqual(units[5]["display_label"], "Cap. 12 — Under Cover")

        translate_epub(in_epub, out_epub, self.translator, skip_non_narrative=True)
        with zipfile.ZipFile(out_epub, "r") as zout:
            cov_out = zout.read("OEBPS/cover.xhtml").decode("utf-8")
            copy_out = zout.read("OEBPS/copyright.xhtml").decode("utf-8")
            ch12_out = zout.read("OEBPS/ch012.xhtml").decode("utf-8")
            pro_out = zout.read("OEBPS/prologue.xhtml").decode("utf-8")
            app_out = zout.read("OEBPS/appendix.xhtml").decode("utf-8")

        self.assertIn("Cover Title", cov_out)
        self.assertNotIn("[PT-BR]", cov_out)
        self.assertIn("All rights reserved", copy_out)
        self.assertIn("Year 100", app_out)
        self.assertIn("[PT-BR]", pro_out)
        self.assertIn("[PT-BR]", ch12_out)

    def test_unified_local_provider_routing(self) -> None:
        """Unified local_llm engine routes Ollama profiles to OllamaTranslator and LM Studio to OpenAICompatibleTranslator."""
        ol_prof = ProviderProfile(
            id="ollama_local",
            name="Ollama",
            base_url="http://localhost:11434/v1",
            model="gemma3:4b",
            cache_namespace="ollama",
            workers=1,
            max_batch_chars=3200,
            max_batch_items=20,
            compact_format=True,
        )
        lm_prof = ProviderProfile(
            id="lmstudio_local",
            name="LM Studio",
            base_url="http://localhost:1234/v1",
            model="local-model",
            cache_namespace="lmstudio",
            workers=1,
            max_batch_chars=3200,
            max_batch_items=20,
            compact_format=True,
        )

        tr_ol = build_translator(engine="local_llm", provider_profile=ol_prof, cache=self.cache)
        self.assertIsInstance(tr_ol, OllamaTranslator)
        self.assertEqual(tr_ol.base_url, "http://localhost:11434")
        self.assertEqual(tr_ol.max_batch_items, 20)
        self.assertTrue(tr_ol.compact_format)

        tr_lm = build_translator(engine="local_llm", provider_profile=lm_prof, cache=self.cache)
        self.assertIsInstance(tr_lm, OpenAICompatibleTranslator)
        self.assertEqual(tr_lm.engine_name, "lmstudio")
        self.assertEqual(tr_lm.max_batch_items, 20)

    def test_epub_repairs_missing_head_body_and_empty_ncx(self) -> None:
        """Malformed chapters lacking <head>/<body> and empty toc.ncx <navMap/> are repaired in full and partial runs."""
        from lxml import etree as _etree

        in_epub = os.path.join(self.tmpdir, "malformed_webnovel.epub")
        out_full = os.path.join(self.tmpdir, "repaired_full.epub")
        out_part = os.path.join(self.tmpdir, "repaired_part.epub")

        container_xml = (
            '<?xml version="1.0"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
            '</container>'
        )
        opf_xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/opf" version="3.0" unique-identifier="BookId">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Malformed</dc:title><dc:language>en</dc:language></metadata>'
            '<manifest>'
            '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
            '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
            '<item id="c1" href="Chapter-001.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c2" href="Chapter-002.xhtml" media-type="application/xhtml+xml"/>'
            '</manifest>'
            '<spine toc="ncx"><itemref idref="c1"/><itemref idref="c2"/></spine>'
            '</package>'
        )
        nav_xhtml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            '<head><title>TOC</title></head>'
            '<body><nav epub:type="toc"><ol>'
            '<li><a href="Chapter-001.xhtml">Prologue</a></li>'
            '<li><a href="Chapter-002.xhtml">Chapter 1: Dawn</a></li>'
            '</ol></nav></body></html>'
        )
        empty_ncx = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
            '<head><meta name="dtb:uid" content="id"/></head>'
            '<docTitle><text>Malformed</text></docTitle>'
            '<navMap/></ncx>'
        )
        # Missing <head>, <body>, and unclosed </html> — mirrors Anna's Archive webnovel dumps
        bad_c1 = (
            '<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
            '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en">\n'
            '<title>Prologue</title>\n<meta charset="utf-8" />\n'
            '<h2>Prologue</h2>\n<p>First chapter paragraph.</p>\n'
        )
        bad_c2 = (
            '<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
            '<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en">\n'
            '<title>Chapter 1: Dawn</title>\n<meta charset="utf-8" />\n'
            '<h2>Chapter 1: Dawn</h2>\n<p>Second chapter paragraph.</p>\n'
        )

        with zipfile.ZipFile(in_epub, "w") as zf:
            zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
            zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/content.opf", opf_xml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/nav.xhtml", nav_xhtml, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/toc.ncx", empty_ncx, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/Chapter-001.xhtml", bad_c1, compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr("OEBPS/Chapter-002.xhtml", bad_c2, compress_type=zipfile.ZIP_DEFLATED)

        translate_book(in_epub, out_full, self.translator)
        translate_book(in_epub, out_part, self.translator, chapter_range=(2, 2))

        ns_x = {"x": "http://www.w3.org/1999/xhtml"}
        ns_n = {"n": "http://www.daisy.org/z3986/2005/ncx/"}
        for path in (out_full, out_part):
            with zipfile.ZipFile(path, "r") as zf:
                for ch_name in ("OEBPS/Chapter-001.xhtml", "OEBPS/Chapter-002.xhtml"):
                    root = _etree.fromstring(zf.read(ch_name))
                    head = root.find("x:head", ns_x)
                    body = root.find("x:body", ns_x)
                    self.assertIsNotNone(head, f"{ch_name} missing <head> in {path}")
                    self.assertIsNotNone(body, f"{ch_name} missing <body> in {path}")
                    self.assertIsNotNone(head.find("x:title", ns_x))
                    self.assertIsNotNone(body.find("x:p", ns_x))
                ncx_root = _etree.fromstring(zf.read("OEBPS/toc.ncx"))
                points = ncx_root.findall(".//n:navPoint", ns_n)
                self.assertEqual(len(points), 2)

        with zipfile.ZipFile(out_part, "r") as zf:
            c1_txt = zf.read("OEBPS/Chapter-001.xhtml").decode("utf-8")
            c2_txt = zf.read("OEBPS/Chapter-002.xhtml").decode("utf-8")
            self.assertIn("First chapter paragraph.", c1_txt)
            self.assertIn("[PT-BR] Second chapter paragraph.", c2_txt)

    def test_openai_503_retries_with_backoff_and_no_bisection(self) -> None:
        """HTTP 503 retries 5x with backoff, closes responses, and raises RuntimeError without batch bisection."""
        tr = OpenAICompatibleTranslator(
            base_url="https://api.503test.example/v1",
            api_key="k",
            model="gemini-3.5-flash-lite",
            workers=1,
            max_batch_items=10,
            compact_format=True,
            cache=self.cache,
        )
        call_count = [0]
        closed_count = [0]
        sleep_calls = []

        class _Resp503:
            status_code = 503
            headers = {}
            text = "Service Unavailable"

            def close(self):
                closed_count[0] += 1

            def raise_for_status(self):
                import requests as _rq
                raise _rq.HTTPError("503 Server Error")

        def fake_post(*_args, **_kwargs):
            call_count[0] += 1
            return _Resp503()

        with (
            patch("requests.post", side_effect=fake_post),
            patch("time.sleep", side_effect=lambda s: sleep_calls.append(s)),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                tr.translate_batch(["One.", "Two.", "Three.", "Four."])

        self.assertIn("503", str(ctx.exception))
        self.assertEqual(call_count[0], 6)  # 1 initial + 5 retries, no bisection!
        self.assertEqual(closed_count[0], 6)
        self.assertEqual(sleep_calls, [5.0, 10.0, 20.0, 40.0, 45.0])

    def test_sanitize_output_stem_and_already_translated_detection(self) -> None:
        """Sanitize noisy archive suffixes cleanly and flag already-translated input files."""
        import native_app

        self.assertEqual(native_app.sanitize_output_stem("native_book"), "native_book")
        noisy = (
            "A Regressor's Tale of Cultivation -- Tremendous -- 2026 -- "
            "3e83e15b047b6ab12df0eb041c9baeab -- Anna’s Archive_traduzido"
        )
        cleaned = native_app.sanitize_output_stem(noisy)
        self.assertLessEqual(len(cleaned), 80)
        self.assertNotIn("Anna", cleaned)
        self.assertNotIn("3e83e15b", cleaned)
        self.assertNotIn("_traduzido", cleaned)
        self.assertTrue(cleaned.startswith("A Regressor's Tale of Cultivation"))

        self.assertTrue(native_app.is_likely_already_translated("livro_traduzido.epub")[0])
        self.assertTrue(native_app.is_likely_already_translated("livro_parcial.epub")[0])
        self.assertFalse(native_app.is_likely_already_translated("clean_novel.epub")[0])

    def test_no_wheel_event_filter_blocks_combo_scroll(self) -> None:
        """Wheel scrolling on closed QComboBox or QSpinBox is ignored without changing values."""
        import native_app
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent
        from PySide6.QtWidgets import QApplication, QComboBox, QSpinBox, QWidget

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _app = QApplication.instance() or QApplication([])
        host = QWidget()
        combo = QComboBox(host)
        combo.addItems(["Primeiro", "Segundo", "Terceiro"])
        spin = QSpinBox(host)
        spin.setRange(1, 10)
        spin.setValue(3)
        native_app.install_no_wheel_filters(host)

        wheel_evt = QWheelEvent(
            QPointF(5, 5),
            QPointF(5, 5),
            QPoint(0, -120),
            QPoint(0, -120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(combo, wheel_evt)
        self.assertEqual(combo.currentIndex(), 0)

        spin_evt = QWheelEvent(
            QPointF(5, 5),
            QPointF(5, 5),
            QPoint(0, 120),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(spin, spin_evt)
        self.assertEqual(spin.value(), 3)

    def test_brand_assets_and_icon_valid(self) -> None:
        """Logo PNG and multi-resolution Windows ICO load cleanly via get_asset_path."""
        from app_paths import get_asset_path
        from PySide6.QtGui import QIcon, QPixmap
        from PySide6.QtWidgets import QApplication

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _app = QApplication.instance() or QApplication([])

        logo_path = get_asset_path("logo.png")
        ico_path = get_asset_path("app_icon.ico")
        self.assertTrue(os.path.exists(logo_path), f"Missing {logo_path}")
        self.assertTrue(os.path.exists(ico_path), f"Missing {ico_path}")
        self.assertGreater(os.path.getsize(ico_path), 4000)

        pix = QPixmap(logo_path)
        self.assertFalse(pix.isNull())
        icon = QIcon(ico_path)
        self.assertFalse(icon.isNull())
        sizes = {(sz.width(), sz.height()) for sz in icon.availableSizes()}
        self.assertIn((16, 16), sizes)
        self.assertIn((256, 256), sizes)

    def test_calibre_add_book_helper(self) -> None:
        """add_book_to_calibre invokes calibredb add with the book path and handles missing files."""
        from unittest.mock import MagicMock
        import mobi_processor

        ok_missing, msg_missing = mobi_processor.add_book_to_calibre(
            os.path.join(self.tmpdir, "nao_existe.epub")
        )
        self.assertFalse(ok_missing)
        self.assertIn("encontrado", msg_missing)

        dummy_book = os.path.join(self.tmpdir, "book.epub")
        with open(dummy_book, "wb") as f:
            f.write(b"PK\x03\x04dummy")

        fake_proc = MagicMock(returncode=0, stdout="Added book ids: 42", stderr="")
        with (
            patch("mobi_processor.find_calibredb", return_value=r"C:\Program Files\Calibre2\calibredb.exe"),
            patch("subprocess.run", return_value=fake_proc) as run_mock,
        ):
            ok, msg = mobi_processor.add_book_to_calibre(dummy_book)

        self.assertTrue(ok)
        self.assertIn("42", msg)
        run_mock.assert_called_once()
        cmd_arg = run_mock.call_args.args[0]
        self.assertEqual(cmd_arg, [r"C:\Program Files\Calibre2\calibredb.exe", "add", dummy_book])

    def test_book_analyzer_filters_generic_words_and_watermarks(self) -> None:
        """Statistical analyzer rejects generic common words and pirate-site watermarks while keeping proper nouns."""
        epub_path = os.path.join(self.tmpdir, "analyzer_filter.epub")
        with zipfile.ZipFile(epub_path, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            z.writestr(
                "META-INF/container.xml",
                '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                '<rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
            )
            z.writestr(
                "content.opf",
                '<?xml version="1.0" encoding="utf-8"?><package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
                '<manifest><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest>'
                '<spine><itemref idref="c1"/></spine></package>',
            )
            html = """<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Ch1</title></head><body>
            <p>Meanwhile Lumian met Madam Black near the Hall. Then Lumian saw Mr Hand holding a Bag of Death.</p>
            <p>Again Lumian and Li Ximing trained the <em>Golden Bell</em> skill in Trier.</p>
            <p>Follow current novels on <em>freewebnovel.com</em> and <em>novelfull</em> today.</p>
            </body></html>"""
            z.writestr("ch1.xhtml", html)

        res = analyze_book(epub_path, top_limit=100)
        terms = {t.term for t in res.top_terms}
        self.assertIn("Lumian", terms)
        self.assertIn("Li Ximing", terms)
        self.assertIn("Golden Bell", terms)
        for noisy in ("Black", "Madam", "Mr", "Hand", "Bag", "Death", "Hall", "freewebnovel.com", "novelfull"):
            self.assertNotIn(noisy, terms)

    def test_auto_generate_book_glossary_statistical_and_llm_fallback(self) -> None:
        """auto_generate_book_glossary saves a clean glossary offline and falls back if LLM classification fails."""
        from types import SimpleNamespace
        from book_analyzer import auto_generate_book_glossary
        from glossary import load_book_glossary

        epub_path = os.path.join(self.tmpdir, "auto_gloss.epub")
        with zipfile.ZipFile(epub_path, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            z.writestr(
                "META-INF/container.xml",
                '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                '<rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
            )
            z.writestr(
                "content.opf",
                '<?xml version="1.0" encoding="utf-8"?><package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
                '<manifest><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest>'
                '<spine><itemref idref="c1"/></spine></package>',
            )
            paras = "".join(
                "<p>Later Franca spoke with Lumian in Trier about Beyonder sequences.</p>" for _ in range(4)
            )
            z.writestr(
                "ch1.xhtml",
                f'<html xmlns="http://www.w3.org/1999/xhtml"><head><title>C1</title></head><body>{paras}</body></html>',
            )

        iso_gloss_dir = os.path.join(self.tmpdir, "auto_gloss_dir")
        os.makedirs(iso_gloss_dir, exist_ok=True)
        fake_profile = SimpleNamespace(
            base_url="https://api.invalid.example/v1",
            model="test-model",
            get_api_key=lambda: "k",
        )
        with (
            patch("app_paths.get_glossaries_dir", return_value=iso_gloss_dir),
            patch("book_analyzer.classify_terms_with_llm", side_effect=RuntimeError("offline")),
        ):
            g = auto_generate_book_glossary(epub_path, "hash123", profile=fake_profile, max_terms=20)
            loaded = load_book_glossary("hash123")

        self.assertGreaterEqual(len(g.entries), 2)
        self.assertEqual(len(loaded.entries), len(g.entries))
        self.assertTrue(any(e.source == "Lumian" for e in g.entries))
        self.assertTrue(all(e.strategy == "keep" for e in g.entries))

        parsed_alias = Glossary.from_text("Trier = (manter)\nBeyonder = Transcendente")
        self.assertEqual(len(parsed_alias.entries), 2)

    def test_qa_ignores_onomatopoeia_and_watermarks(self) -> None:
        """QA ignores repeated onomatopoeia and pirate watermarks while still flagging untranslated prose."""
        self.assertEqual(check_segment("Bang! Bang! Bang!", "Bang! Bang! Bang!"), [])
        self.assertEqual(check_segment("Clang! Clang! Clang!", "Clang! Clang! Clang!"), [])
        self.assertEqual(
            check_segment(
                "Foll𝑜w current novℯls on ƒrēewebnoѵёl.cσm.",
                "Foll𝑜w current novℯls on ƒrēewebnoѵёl.cσm.",
            ),
            [],
        )
        real_issues = check_segment(
            "He walked quietly across the stone bridge under the silver moonlight.",
            "He walked quietly across the stone bridge under the silver moonlight.",
        )
        self.assertTrue(any("idêntico" in iss.lower() for iss in real_issues))

    def test_surgical_qa_retranslate_only_translates_problematic_segments(self) -> None:
        """QARetranslateWorker translates only flagged segments and rebuilds the EPUB without touching clean cache rows."""
        import native_app
        from epub_processor import translate_epub

        src_epub = os.path.join(self.tmpdir, "surgical_src.epub")
        out_epub = os.path.join(self.tmpdir, "surgical_out.epub")
        create_sample_epub(src_epub)

        base_tr = MockTranslator(cache=self.cache, target_lang="Português do Brasil")
        translate_epub(src_epub, out_epub, base_tr)

        translated_calls: list[list[str]] = []

        class CountingTranslator(MockTranslator):
            def _translate_uncached(self, items, cancel_check=None, batch_progress_cb=None, on_batch_translated=None):
                translated_calls.append(list(items))
                return [f"[CORRIGIDO] {t}" for t in items]

        # Flag exactly 1 segment as problematic (with empty/corrupted translation in cache)
        target_src = "Chapter 2: Journey"
        bad_key = base_tr.cache_key_for(target_src)
        problematic = [{"cache_key": bad_key, "src": target_src, "dst": "", "issues": ["Tradução vazia."]}]

        settings = {
            "engine": "google",
            "source_lang": "auto",
            "target_lang": "Português do Brasil",
            "bilingual": False,
            "mobi_output_format": "epub",
            "glossary": Glossary(),
            "chapter_range": None,
            "skip_non_narrative": False,
            "editorial_ptbr": False,
            "use_context": False,
        }

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        with patch("native_app.build_translator", lambda **kw: CountingTranslator(cache=self.cache, target_lang="Português do Brasil")):
            worker = native_app.QARetranslateWorker(
                input_path=src_epub,
                output_path=out_epub,
                settings=settings,
                cache=self.cache,
                problematic_segments=problematic,
            )
            worker.run()

        self.assertEqual(len(translated_calls), 1)
        self.assertEqual(translated_calls[0], [target_src])
        self.assertEqual(self.cache.get_many([bad_key]).get(bad_key), f"[CORRIGIDO] {target_src}")

        with zipfile.ZipFile(out_epub, "r") as zf:
            ch2 = zf.read("OEBPS/chap2.xhtml").decode("utf-8")
            ch1 = zf.read("OEBPS/chap1.xhtml").decode("utf-8")
        self.assertIn(f"[CORRIGIDO] {target_src}", ch2)
        self.assertIn("Olá", ch1)
        self.assertIn("mundo", ch1)

    def test_glossary_compiled_cache_invalidation(self) -> None:
        """Glossary compiles regex patterns once and automatically invalidates when entries change."""
        g = Glossary(entries=[GlossaryEntry(source="Golden Core", target="Núcleo Dourado", strategy="translate")])
        first = g.relevant_for("He reached the Golden Core realm.")
        self.assertEqual([e.source for e in first], ["Golden Core"])
        cached_ref = g._compiled_entries
        second = g.relevant_for("Another Golden Core mention.")
        self.assertEqual([e.source for e in second], ["Golden Core"])
        self.assertIs(g._compiled_entries, cached_ref)

        g.entries.append(GlossaryEntry(source="Silver Sword", target="Espada Prateada", strategy="translate"))
        third = g.relevant_for("A Silver Sword flashed near the Golden Core.")
        self.assertIsNot(g._compiled_entries, cached_ref)
        self.assertEqual({e.source for e in third}, {"Golden Core", "Silver Sword"})

    def test_book_analyzer_extracts_epub_emphasis_terms(self) -> None:
        """analyze_book extracts <em>/<i> terms directly from EPUB DOM with emphasis hint and filters noisy italics."""
        epub_path = os.path.join(self.tmpdir, "emphasis_test.epub")
        with zipfile.ZipFile(epub_path, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            z.writestr(
                "META-INF/container.xml",
                '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                '<rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>',
            )
            z.writestr(
                "content.opf",
                '<?xml version="1.0" encoding="utf-8"?><package xmlns="http://www.idpf.org/opf" version="2.0">'
                '<manifest><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest>'
                '<spine><itemref idref="c1"/></spine></package>',
            )
            html = (
                '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>C1</title></head><body>'
                '<p>He whispered <em>crimson lotus</em> twice and read <i>freewebnovel.com</i>.</p>'
                '</body></html>'
            )
            z.writestr("ch1.xhtml", html)

        res = analyze_book(epub_path, top_limit=50)
        by_term = {t.term: t for t in res.top_terms}
        self.assertIn("crimson lotus", by_term)
        self.assertEqual(by_term["crimson lotus"].category_hint, "emphasis")
        self.assertNotIn("freewebnovel.com", by_term)

    def test_epub_safe_extract_zip_rejects_zip_slip(self) -> None:
        """_safe_extract_zip rejects archives containing ../ path traversal entries."""
        from epub_processor import _safe_extract_zip

        bad_zip = os.path.join(self.tmpdir, "zipslip.epub")
        with zipfile.ZipFile(bad_zip, "w") as z:
            z.writestr("../escaped.txt", "malicious")

        dest = os.path.join(self.tmpdir, "extract_target")
        os.makedirs(dest, exist_ok=True)
        with zipfile.ZipFile(bad_zip, "r") as z:
            with self.assertRaises(ValueError):
                _safe_extract_zip(z, dest)

    def test_mobi_preserves_original_book_hash_and_lists_units(self) -> None:
        """translate_mobi records original MOBI book_hash in JobStore and pipeline.list_book_units supports .mobi."""
        from job_store import JobStore, compute_file_hash
        from pipeline import list_book_units
        import mobi_processor

        fake_mobi = os.path.join(self.tmpdir, "novel.mobi")
        with open(fake_mobi, "wb") as f:
            f.write(b"FAKE-MOBI-BINARY-HEADER-1234567890")
        expected_hash = compute_file_hash(fake_mobi)

        sample_epub = os.path.join(self.tmpdir, "converted_src.epub")
        create_sample_epub(sample_epub)

        def _fake_extract(_src: str, dest: str) -> None:
            shutil.copy2(sample_epub, dest)

        js = JobStore(self.cache.db_path)
        try:
            out_epub = os.path.join(self.tmpdir, "novel_out.epub")
            with (
                patch.object(mobi_processor, "extract_mobi_to_epub", side_effect=_fake_extract),
                patch.object(mobi_processor, "find_ebook_convert", return_value=None),
            ):
                units = list_book_units(fake_mobi)
                self.assertGreaterEqual(len(units), 2)

                tr = MockTranslator(cache=self.cache, target_lang="Português do Brasil")
                mobi_processor.translate_mobi(
                    input_path=fake_mobi,
                    output_path=out_epub,
                    translator=tr,
                    output_format="epub",
                    job_store=js,
                )

            job = js.get_latest_job(expected_hash)
            self.assertIsNotNone(job)
            self.assertEqual(job["input_path"], fake_mobi)
            self.assertEqual(job["status"], "done")
        finally:
            js.close()

    def test_hybrid_context_injection_and_openai_usage_stats(self) -> None:
        """HybridTranslator injects preceding context when use_context=True and tracks API token usage."""
        import re
        from providers import ProviderProfile
        from translator_engine import GoogleBatchTranslator, HybridTranslator

        prof = ProviderProfile(
            id="test_rev",
            name="Test Reviewer",
            base_url="https://api.example.com/v1",
            model="test-model",
            cache_namespace="openai:test",
            workers=1,
            max_batch_chars=120,
            max_batch_items=1,
        )
        ht = HybridTranslator(reviewer_profile=prof, cache=self.cache, use_context=True)

        seen_prompts: list[str] = []

        class _FakeResp:
            status_code = 200
            headers = {}
            text = ""

            def __init__(self, out_txt: str):
                self._out = out_txt

            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "choices": [{"message": {"content": self._out}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                }

        def _fake_post(_url, **kwargs):
            user_prompt = kwargs["json"]["messages"][1]["content"]
            seen_prompts.append(user_prompt)
            m = re.search(r'<seg id="0"><src>[\s\S]*?</src><draft>([\s\S]*?)</draft></seg>', user_prompt)
            draft = m.group(1) if m else "ok"
            return _FakeResp(f'<seg id="0">REV:{draft}</seg>')

        with (
            patch.object(GoogleBatchTranslator, "_request_google", lambda _self, p: f"G({p})"),
            patch("requests.post", side_effect=_fake_post),
        ):
            out = ht.translate_batch(["First paragraph here.", "Second paragraph here."])

        self.assertEqual(len(out), 2)
        self.assertGreaterEqual(len(seen_prompts), 2)
        self.assertIn("[Contexto anterior imediato", seen_prompts[1])
        self.assertIn("First paragraph here.", seen_prompts[1])

        usage = ht.get_usage_summary()
        self.assertEqual(usage["prompt_tokens"], 200)
        self.assertEqual(usage["completion_tokens"], 100)
        self.assertEqual(usage["total_tokens"], 300)
        self.assertEqual(usage["requests"], 2)

    def test_qa_detects_missing_closing_tag_and_untranslated_glossary_term(self) -> None:
        """qa.check_segment catches unbalanced </tN> closing tags and untranslated strategy='translate' glossary terms."""
        issues_close = check_segment("Hello <t0>world</t0>!", "Olá <t0>mundo!")
        self.assertTrue(any("Tags de formatação divergentes" in i for i in issues_close))

        g = Glossary(entries=[GlossaryEntry(source="Golden Core", target="Núcleo Dourado", strategy="translate")])
        issues_gloss = check_segment(
            "He condensed the Golden Core.",
            "Ele condensou o Golden Core.",
            glossary=g,
        )
        self.assertTrue(any("Termo do glossário não traduzido" in i for i in issues_gloss))

        clean_gloss = check_segment(
            "He condensed the Golden Core.",
            "Ele condensou o Núcleo Dourado.",
            glossary=g,
        )
        self.assertEqual(clean_gloss, [])

    def test_format_reader_html_escapes_html_and_renders_placeholders(self) -> None:
        """format_reader_html escapes unsafe HTML while rendering <brN/> and stripping <tN> wrappers."""
        import native_app

        rendered = native_app.format_reader_html("<script>alert(1)</script> <t0>Olá</t0><br0/>Mundo")
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)
        self.assertIn("Olá<br/>Mundo", rendered)
        self.assertNotIn("<t0>", rendered)

        untrans = native_app.format_reader_html("Raw <tag>", is_untranslated=True)
        self.assertIn("#64748b", untrans)
        self.assertIn("&lt;tag&gt;", untrans)

    def test_log_event_rotates_when_exceeding_max_bytes(self) -> None:
        """_log_event rotates the log file to .1 when file size reaches MAX_LOG_BYTES."""
        import translator_engine

        log_path = os.path.join(self.tmpdir, "rot_test.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("x" * 200)

        with (
            patch.object(translator_engine, "DEFAULT_LOG_PATH", log_path),
            patch.object(translator_engine, "MAX_LOG_BYTES", 100),
        ):
            translator_engine._log_event("after rotation")

        self.assertTrue(os.path.exists(f"{log_path}.1"))
        with open(log_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("after rotation", content)
        self.assertNotIn("x" * 200, content)

    def test_cli_arg_parser_and_chapter_range(self) -> None:
        """cli.py parses new engines, profiles, and chapter ranges accurately."""
        import cli

        self.assertEqual(cli._parse_chapter_range("2-15"), (2, 15))
        self.assertIsNone(cli._parse_chapter_range(None))
        with self.assertRaises(ValueError):
            cli._parse_chapter_range("10-5")

        parser = cli.build_arg_parser()
        ns = parser.parse_args([
            "book.epub",
            "--engine", "openai_compat",
            "--profile", "gemini_flash",
            "--chapter-range", "1-5",
            "--skip-non-narrative",
            "--editorial-ptbr",
            "--auto-glossary",
            "--no-context",
        ])
        self.assertEqual(ns.engine, "openai_compat")
        self.assertEqual(ns.profile, "gemini_flash")
        self.assertEqual(ns.chapter_range, "1-5")
        self.assertTrue(ns.skip_non_narrative)
        self.assertTrue(ns.editorial_ptbr)
        self.assertTrue(ns.auto_glossary)
        self.assertTrue(ns.no_context)

    def test_google_translate_glossary_protection_and_ptbr_gender_agreement(self) -> None:
        """GoogleBatchTranslator protects translate terms via ⟦ZQY⟧ and fixes PT-BR masculine/feminine articles."""
        g = Glossary(entries=[
            GlossaryEntry(source="Golden Sect", target="Seita Dourada", strategy="translate", gender="f"),
            GlossaryEntry(source="Iron Gate", target="Portão de Ferro", strategy="translate", gender="m"),
        ])
        gt = GoogleBatchTranslator(source_lang="en", target_lang="pt-BR", glossary=g, cache=self.cache)

        seen_payloads: list[str] = []

        def fake_google(payload: str) -> str:
            seen_payloads.append(payload)
            return (
                payload
                .replace("entered the", "entrou no")
                .replace("From the", "Do")
                .replace("through the", "pela")
            )

        with patch.object(gt, "_request_google", side_effect=fake_google):
            out = gt.translate_batch([
                "He entered the Golden Sect.",
                "From the Golden Sect he passed through the Iron Gate.",
            ])

        self.assertTrue(any("⟦ZQY0⟧" in p for p in seen_payloads))
        self.assertEqual(out[0], "He entrou na Seita Dourada.")
        self.assertEqual(out[1], "Da Seita Dourada he passed pelo Portão de Ferro.")

    def test_job_store_list_recent_jobs(self) -> None:
        """JobStore.list_recent_jobs returns jobs ordered by recency with done_chapters counts."""
        from job_store import JobStore

        js = JobStore(self.cache.db_path)
        try:
            j1 = js.create_or_resume_job("h1", "/books/vol1.epub", "/out/v1.epub", "google", "g", "en", "pt", 2)
            js.init_unit(j1, 0, "Cap 1", "chapter", ["A"], ["k1"])
            js.init_unit(j1, 1, "Cap 2", "chapter", ["B"], ["k2"])
            js.set_chapter_status(j1, 0, "done", 1)

            j2 = js.create_or_resume_job("h2", "/books/vol2.epub", "/out/v2.epub", "openai", "m", "en", "pt", 1)
            js.init_unit(j2, 0, "Cap 1", "chapter", ["C"], ["k3"])
            js.set_chapter_status(j2, 0, "done", 1)
            js.set_job_status(j2, "done")

            recent = js.list_recent_jobs(limit=10)
            self.assertEqual(len(recent), 2)
            by_hash = {r["book_hash"]: r for r in recent}
            self.assertEqual(by_hash["h1"]["done_chapters"], 1)
            self.assertEqual(by_hash["h1"]["total_chapters"], 2)
            self.assertEqual(by_hash["h2"]["done_chapters"], 1)
            self.assertEqual(by_hash["h2"]["status"], "done")
        finally:
            js.close()

    def test_estimate_translation_workload_cached_vs_uncached(self) -> None:
        """estimate_translation_workload distinguishes cached vs uncached segments and estimates tokens/requests."""
        from pipeline import estimate_translation_workload

        epub_path = os.path.join(self.tmpdir, "est_sample.epub")
        create_sample_epub(epub_path)
        tr = MockTranslator(cache=self.cache, target_lang="Português do Brasil")

        est_before = estimate_translation_workload(epub_path, tr)
        self.assertGreater(est_before["total_segments"], 0)
        self.assertEqual(est_before["cached_segments"], 0)
        self.assertEqual(est_before["uncached_segments"], est_before["total_segments"])
        self.assertGreater(est_before["est_input_tokens"], 0)
        self.assertGreater(est_before["est_requests"], 0)

        out_epub = os.path.join(self.tmpdir, "est_out.epub")
        translate_epub(epub_path, out_epub, tr)

        est_after = estimate_translation_workload(epub_path, tr)
        self.assertEqual(est_after["uncached_segments"], 0)
        self.assertEqual(est_after["cached_segments"], est_after["total_segments"])
        self.assertEqual(est_after["est_input_tokens"], 0)
        self.assertEqual(est_after["est_requests"], 0)

    def test_providers_include_gemini_flash_lite_and_modular_packages(self) -> None:
        """Default profiles include gemini_flash_lite and modular engine/ui packages re-export cleanly."""
        from providers import DEFAULT_PROFILES
        from engine.cache import TranslationCache as EngineCache
        from engine.prompts import fix_glued_punctuation as engine_fix
        from ui.theme import DARK_STYLESHEET, format_reader_html as ui_fmt
        from ui.workers import EstimateWorker, TranslationWorker as UIWorker
        from ui.dialogs import QAInspectionDialog
        import native_app
        import translator_engine

        ids = {p.id for p in DEFAULT_PROFILES}
        self.assertIn("gemini_flash_lite", ids)
        self.assertIs(translator_engine.TranslationCache, EngineCache)
        self.assertIs(translator_engine.fix_glued_punctuation, engine_fix)
        self.assertIs(native_app.TranslationWorker, UIWorker)
        self.assertIs(native_app.EstimateWorker, EstimateWorker)
        self.assertIs(native_app.QAInspectionDialog, QAInspectionDialog)
        self.assertIs(native_app.format_reader_html, ui_fmt)
        self.assertTrue(len(DARK_STYLESHEET) > 200)

    def test_native_app_responsive_layout_no_horizontal_overflow(self) -> None:
        """MainWindow fits cleanly inside a 720px-wide window even with 180-char filenames in combos."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QGroupBox
        import native_app

        app = QApplication.instance() or QApplication([])
        iso_settings = os.path.join(self.tmpdir, "resp_settings.json")
        iso_out = os.path.join(self.tmpdir, "resp_out")
        iso_db = os.path.join(self.tmpdir, "resp_cache.db")

        with (
            patch.object(native_app, "SETTINGS_PATH", iso_settings),
            patch.object(native_app, "DEFAULT_OUTPUT_DIR", iso_out),
            patch.object(native_app, "TranslationCache", lambda: TranslationCache(iso_db)),
            patch.object(native_app.StatusWorker, "start", lambda _s: None),
        ):
            win = native_app.MainWindow()
            try:
                long_title = (
                    "Circle of Inevitability - Volume 5 Demoness -- Cuttlefish That Loves Diving "
                    "-- Lord of Mysteries, 5 -- 4da3410ba0ccbb2091234567890abcdef -- Anna's Archive.epub"
                )
                win.recent_books_combo.clear()
                win.recent_books_combo.addItem(long_title, long_title)
                win.combo_range_start.addItem("Cap. 1 — " + ("Título Muito Longo " * 6), 1)
                win.combo_range_end.addItem("Cap. 120 — " + ("Outro Título Extenso " * 6), 120)

                win.resize(720, 760)
                win.show()
                app.processEvents()
                app.processEvents()

                scroll = win.main_scroll
                self.assertLessEqual(
                    scroll.widget().minimumSizeHint().width(),
                    720,
                    f"scrollContent minWidth overflowed 720px: {scroll.widget().minimumSizeHint().width()}",
                )
                self.assertEqual(
                    scroll.horizontalScrollBar().maximum(),
                    0,
                    f"Unexpected horizontal scrollbar overflow: {scroll.horizontalScrollBar().maximum()}",
                )
                self.assertLessEqual(win.recent_books_combo.width(), win.width())
                self.assertLessEqual(win.btn_add_queue.geometry().right(), scroll.viewport().width())

                # Also verify with Cloud/Provider row visible (openai_compat)
                cloud_idx = win.engine_combo.findData("openai_compat")
                self.assertGreaterEqual(cloud_idx, 0)
                win.engine_combo.setCurrentIndex(cloud_idx)
                app.processEvents()
                app.processEvents()
                self.assertLessEqual(
                    scroll.widget().minimumSizeHint().width(),
                    720,
                    f"scrollContent minWidth overflowed 720px in cloud mode: {scroll.widget().minimumSizeHint().width()}",
                )
                self.assertEqual(
                    scroll.horizontalScrollBar().maximum(),
                    0,
                    f"Unexpected horizontal scrollbar overflow in cloud mode: {scroll.horizontalScrollBar().maximum()}",
                )

                # Verify GroupBox titles escape '&' as '&&'
                for gb in win.findChildren(QGroupBox):
                    title = gb.title()
                    if "&" in title:
                        self.assertIn("&&", title, f"Unescaped '&' mnemonic in QGroupBox title: {title!r}")
            finally:
                win.close()

    def test_google_keep_term_not_clobbered_by_translate_subword_and_case_safe(self) -> None:
        """Keep terms like 'Hidden Blade' are never overwritten by translate sub-words ('Hidden'/'Blade'), and lowercase common nouns stay intact."""
        g = Glossary(entries=[
            GlossaryEntry(source="Hidden Blade", target="Hidden Blade", strategy="keep"),
            GlossaryEntry(source="Hidden", target="Oculto", strategy="translate"),
            GlossaryEntry(source="Blade", target="Lâmina", strategy="translate"),
            GlossaryEntry(source="Mirror", target="Espelho", strategy="translate"),
            GlossaryEntry(source="Madame", target="Madame", strategy="translate"),
        ])
        gt = GoogleBatchTranslator(source_lang="en", target_lang="pt-BR", glossary=g, cache=self.cache)

        def fake_google(payload: str) -> str:
            return (
                payload
                .replace("met", "encontrou")
                .replace("near the mirror.Later", "perto do espelho.Depois")
            )

        with patch.object(gt, "_request_google", side_effect=fake_google):
            out = gt.translate_batch(["Hidden Blade met Madame near the mirror.Later she left."])

        self.assertIn("Hidden Blade", out[0])
        self.assertNotIn("Oculto Lâmina", out[0])
        self.assertIn("perto do espelho. Depois", out[0])
        # Verify cached entry also has glued punctuation fixed
        cached_val = self.cache.get(gt.cache_key_for("Hidden Blade met Madame near the mirror.Later she left."))
        self.assertIsNotNone(cached_val)
        self.assertIn("espelho. Depois", cached_val)

    def test_qa_ignores_homoglyph_pirate_watermarks(self) -> None:
        """QA ignores pirate-site watermarks obfuscated with Cyrillic/IPA homoglyphs."""
        for wm in (
            "… ƒгeewёbnovel.com",
            "… ƒгeeweɓn૦vel.com",
            "… fɾeeweɓnѳveɭ.com",
            "freewebnovel.cσ๓",
        ):
            self.assertEqual(check_segment(wm, wm), [], f"Should ignore homoglyph watermark: {wm!r}")

    def test_clean_glossary_entries_removes_noise_and_keep_conflicts(self) -> None:
        """clean_glossary_entries drops generic words and keep-subword conflicts while normalizing source==target to keep."""
        from book_analyzer import clean_glossary_entries

        entries = [
            GlossaryEntry(source="Hidden Blade", target="Hidden Blade", strategy="keep"),
            GlossaryEntry(source="Hidden", target="Oculto", strategy="translate"),
            GlossaryEntry(source="Mirror", target="Espelho", strategy="translate"),
            GlossaryEntry(source="Madam", target="Madame", strategy="translate"),
            GlossaryEntry(source="Beyonders", target="Beyonders", strategy="translate"),
            GlossaryEntry(source="Lumian", target="Lumian", strategy="keep"),
        ]
        cleaned, removed, normalized = clean_glossary_entries(entries)
        sources = {e.source for e in cleaned}
        self.assertEqual(removed, 3)
        self.assertEqual(normalized, 1)
        self.assertEqual(sources, {"Hidden Blade", "Beyonders", "Lumian"})
        beyonders = next(e for e in cleaned if e.source == "Beyonders")
        self.assertEqual(beyonders.strategy, "keep")

    def test_should_cache_and_qa_allow_foreign_addresses_and_homoglyph_watermarks(self) -> None:
        """Foreign proper-noun addresses and homoglyph watermarks are cached and ignored by QA, while untranslated English is rejected."""
        from translator_engine import _should_cache

        for legit in (
            "Quartier de la Republic, Rue Richelieu.",
            "Voisin Sanson! freewebnovel.cσ๓",
            "Avenue du Marché, Trier.",
        ):
            self.assertTrue(_should_cache(legit, legit), f"Should cache legitimate identical text: {legit!r}")
            self.assertEqual(check_segment(legit, legit), [], f"QA should ignore legitimate identical text: {legit!r}")

        for untranslated in (
            "This long English sentence was not translated because of rate limit.",
            "Chapter One: The Dark Tower",
            "First Alphabetical But Second In Spine",
        ):
            self.assertFalse(_should_cache(untranslated, untranslated), f"Must NOT cache untranslated text: {untranslated!r}")
            issues = check_segment(untranslated, untranslated)
            self.assertTrue(any("idêntico" in iss.lower() for iss in issues), f"QA must flag untranslated text: {untranslated!r}")

    def test_qa_case_aware_keep_and_longest_span_suppression(self) -> None:
        """Capitalized keep terms ignore lowercase common nouns, and longer glossary terms suppress sub-word conflicts/duplicates."""
        g = Glossary(entries=[
            GlossaryEntry(source="Howl", target="Howl", strategy="keep"),
            GlossaryEntry(source="Hidden Blade", target="Hidden Blade", strategy="keep"),
            GlossaryEntry(source="Hidden", target="Oculto", strategy="translate"),
            GlossaryEntry(source="Blade", target="Lâmina", strategy="translate"),
            GlossaryEntry(source="Resurrection Island", target="Ilha da Ressurreição", strategy="translate"),
            GlossaryEntry(source="Resurrection", target="Ressurreição", strategy="translate"),
            GlossaryEntry(source="Island", target="Ilha", strategy="translate"),
        ])

        # Lowercase 'howl' translated to 'uivo' must NOT trigger keep term 'Howl'
        self.assertEqual(
            check_segment("Just then, a wretched howl echoed in the dark.", "Nesse momento, um uivo miserável ecoou no escuro.", glossary=g),
            [],
        )
        # Capitalized 'Howl' missing from translation MUST trigger keep term 'Howl'
        howl_issues = check_segment("Howl entered the hall quietly.", "Uivo entrou no salão em silêncio.", glossary=g)
        self.assertTrue(any("Howl" in i for i in howl_issues))

        # Keep term 'Hidden Blade' suppresses sub-words 'Hidden' and 'Blade'
        self.assertEqual(
            check_segment("Hidden Blade waited in the shadows.", "Hidden Blade esperou nas sombras.", glossary=g),
            [],
        )

        # 'Resurrection Island' left untranslated emits a single issue (not 3 duplicated with Resurrection/Island)
        island_issues = check_segment(
            "The visitor from Resurrection Island disappeared.",
            "O visitante de Resurrection Island desapareceu.",
            glossary=g,
        )
        self.assertEqual(len(island_issues), 1)
        self.assertIn("Resurrection Island", island_issues[0])

    def test_qa_retranslate_worker_injects_feedback_disables_context_and_micro_retries(self) -> None:
        """QARetranslateWorker disables context, caps batch size, injects QA errors into system prompt, fixes glued punctuation, and auto-retries stubborn segments 1-by-1."""
        import native_app
        from epub_processor import translate_epub

        src_epub = os.path.join(self.tmpdir, "qa_llm_src.epub")
        out_epub = os.path.join(self.tmpdir, "qa_llm_out.epub")
        create_sample_epub(src_epub)

        g = Glossary(entries=[
            GlossaryEntry(source="Awakening", target="Despertar", strategy="translate"),
            GlossaryEntry(source="Journey", target="Jornada", strategy="translate"),
        ])
        profile = ProviderProfile(
            id="qa_cloud_test",
            name="QA Cloud Test",
            base_url="https://api.example.com/v1",
            model="test-flash",
            cache_namespace="openai:qa-test",
            workers=1,
            max_batch_chars=12000,
            max_batch_items=50,
            compact_format=True,
        )

        # Populate initial cache via Mock-like response
        base_tr = OpenAICompatibleTranslator(
            base_url=profile.base_url,
            model=profile.model,
            cache_namespace=profile.cache_namespace,
            max_batch_items=50,
            max_batch_chars=12000,
            compact_format=True,
            glossary=g,
            cache=self.cache,
            use_context=True,
        )

        seg1 = "Chapter 1: Awakening"
        seg2 = "Chapter 2: Journey"
        k1 = base_tr.cache_key_for(seg1)
        k2 = base_tr.cache_key_for(seg2)
        self.cache.set(k1, seg1, "Capítulo 1: Awakening")
        self.cache.set(k2, seg2, "Capítulo 2: Journey")

        captured_calls: list[dict] = []

        class FakeResp:
            status_code = 200
            headers: dict = {}

            def __init__(self, content: str) -> None:
                self._content = content

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {
                    "choices": [{"message": {"content": self._content}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                }

        def fake_post(url, headers=None, json=None, timeout=None, stream=False):
            sys_prompt = json["messages"][0]["content"]
            usr_prompt = json["messages"][1]["content"]
            captured_calls.append({"sys": sys_prompt, "usr": usr_prompt})
            # Pass 1 (batched compact): fix seg1 (with glued punctuation to test auto-fix), deliberately keep seg2 untranslated to trigger Pass 2
            if "[[0]]" in usr_prompt:
                return FakeResp("[[0]] Capítulo 1: Despertar.Fim\n[[1]] Capítulo 2: Journey")
            # Pass 2 (1-by-1 single retry): fix seg2 properly
            return FakeResp("Capítulo 2: Jornada")

        problematic = [
            {
                "cache_key": k1,
                "src": seg1,
                "dst": "Capítulo 1: Awakening",
                "issues": ["Termo do glossário não traduzido: 'Awakening' (esperado: 'Despertar')."],
            },
            {
                "cache_key": k2,
                "src": seg2,
                "dst": "Capítulo 2: Journey",
                "issues": ["Termo do glossário não traduzido: 'Journey' (esperado: 'Jornada')."],
            },
        ]
        settings = {
            "engine": "openai_compat",
            "provider_profile": profile,
            "source_lang": "auto",
            "target_lang": "Português do Brasil",
            "bilingual": False,
            "mobi_output_format": "epub",
            "glossary": g,
            "chapter_range": None,
            "skip_non_narrative": False,
            "editorial_ptbr": False,
            "use_context": True,
        }

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        with patch("translator_engine.requests.post", side_effect=fake_post):
            worker = native_app.QARetranslateWorker(
                input_path=src_epub,
                output_path=out_epub,
                settings=settings,
                cache=self.cache,
                problematic_segments=problematic,
            )
            worker.run()

        # Pass 1 (batched) + Pass 2 (1-by-1 micro-retry for seg2 only) = 2 API calls
        self.assertEqual(len(captured_calls), 2)
        # Pass 1 must include QA correction instructions and NO prior-context header
        self.assertIn("[QA CORRECTION MODE", captured_calls[0]["sys"])
        self.assertIn("Awakening", captured_calls[0]["sys"])
        self.assertIn("Journey", captured_calls[0]["sys"])
        self.assertNotIn("[Contexto anterior imediato", captured_calls[0]["usr"])
        # Pass 2 must be single-segment with previous rejected translation and exact issue
        self.assertIn("[QA CORRECTION MODE", captured_calls[1]["sys"])
        self.assertIn("Previous rejected translation", captured_calls[1]["sys"])
        self.assertIn("Capítulo 2: Journey", captured_calls[1]["sys"])
        self.assertEqual(captured_calls[1]["usr"], seg2)

        # Verify cache results: glued punctuation fixed on seg1, seg2 fixed in Pass 2
        self.assertEqual(self.cache.get(k1), "Capítulo 1: Despertar. Fim")
        self.assertEqual(self.cache.get(k2), "Capítulo 2: Jornada")
        self.assertEqual(check_segment(seg1, self.cache.get(k1) or "", glossary=g), [])
        self.assertEqual(check_segment(seg2, self.cache.get(k2) or "", glossary=g), [])

    def test_strip_pirate_watermarks_variants_and_epub_integration(self) -> None:
        """strip_pirate_watermarks removes normal, homoglyph, and mixed watermarks while keeping valid EPUB XML and normal prose."""
        from epub_processor import strip_pirate_watermarks

        # Pure watermark paragraphs -> empty string
        self.assertEqual(strip_pirate_watermarks("freewebnovel.com"), "")
        self.assertEqual(strip_pirate_watermarks("… ƒгeeweɓn૦vel.com"), "")
        self.assertEqual(strip_pirate_watermarks("freewebnovel.cσ๓"), "")
        self.assertEqual(strip_pirate_watermarks("Foll𝑜w current novℯls on freewebnovel.com."), "")
        self.assertEqual(strip_pirate_watermarks("Read latest chapters at novelfull.com for more."), "")
        self.assertEqual(strip_pirate_watermarks("Directly support the authors on WebNovel!"), "")
        self.assertEqual(strip_pirate_watermarks("Apoie os autores da WebNovel!"), "")

        # Mixed paragraph: literary sentence preserved, trailing watermark removed
        mixed = "Lumian abriu a porta devagar. Foll𝑜w current novℯls on freewebnovel.cσ๓"
        cleaned_mixed = strip_pirate_watermarks(mixed)
        self.assertEqual(cleaned_mixed, "Lumian abriu a porta devagar.")

        # Generic prose mentioning 'webnovel' without site promo must NOT be stripped
        normal_prose = "Ele costumava ler uma webnovel antes de dormir."
        self.assertEqual(strip_pirate_watermarks(normal_prose), normal_prose)

        # End-to-end EPUB with pure watermark <p> and mixed <p>
        in_epub = os.path.join(self.tmpdir, "wm_src.epub")
        out_clean = os.path.join(self.tmpdir, "wm_clean.epub")
        out_keep = os.path.join(self.tmpdir, "wm_keep.epub")
        create_sample_epub(in_epub)

        # Inject watermark paragraphs into chap1.xhtml
        with zipfile.ZipFile(in_epub, "r") as zin:
            items = {n: zin.read(n) for n in zin.namelist()}
        ch1_txt = items["OEBPS/chap1.xhtml"].decode("utf-8").replace(
            "</body>",
            "<p>… ƒгeeweɓn૦vel.com</p>"
            "<p>Hello world. Read latest chapters at novelfull.com</p>"
            "</body>",
        )
        items["OEBPS/chap1.xhtml"] = ch1_txt.encode("utf-8")
        with zipfile.ZipFile(in_epub, "w") as zout:
            for n, data in items.items():
                ctype = zipfile.ZIP_STORED if n == "mimetype" else zipfile.ZIP_DEFLATED
                zout.writestr(n, data, compress_type=ctype)

        translate_epub(in_epub, out_clean, self.translator, strip_watermarks=True)
        with zipfile.ZipFile(out_clean, "r") as zf:
            ch1_xml = zf.read("OEBPS/chap1.xhtml").decode("utf-8")
            soup = BeautifulSoup(ch1_xml, "xml")
            full_text = soup.get_text(" ", strip=True)
            self.assertNotIn("ƒгeeweɓn૦vel", full_text)
            self.assertNotIn("novelfull", full_text.lower())
            self.assertIn("Olá mundo.", full_text)

        translate_epub(in_epub, out_keep, self.translator, strip_watermarks=False)
        with zipfile.ZipFile(out_keep, "r") as zf:
            full_keep = BeautifulSoup(zf.read("OEBPS/chap1.xhtml").decode("utf-8"), "xml").get_text(" ", strip=True)
            self.assertIn("novelfull", full_keep.lower())

    def test_auto_generate_book_glossary_runs_clean_glossary_entries(self) -> None:
        """auto_generate_book_glossary cleans noise and keep/translate conflicts on both LLM and statistical fallback paths."""
        from book_analyzer import AnalysisResult, TermOccurrence, auto_generate_book_glossary

        in_epub = os.path.join(self.tmpdir, "gloss_auto.epub")
        create_sample_epub(in_epub)

        fake_analysis = AnalysisResult(
            book_hash="fakehash",
            total_segments=50,
            top_terms=[
                TermOccurrence(term="Hidden Blade", frequency=12, contexts=["Hidden Blade arrived."]),
                TermOccurrence(term="Hidden", frequency=8, contexts=["Hidden behind trees."]),
                TermOccurrence(term="Mirror", frequency=9, contexts=["Look in the Mirror."]),
                TermOccurrence(term="Beyonders", frequency=15, contexts=["Beyonders gathered."]),
                TermOccurrence(term="Lumian", frequency=20, contexts=["Lumian spoke."]),
            ],
        )
        fake_llm_entries = [
            GlossaryEntry(source="Hidden Blade", target="Hidden Blade", strategy="keep"),
            GlossaryEntry(source="Hidden", target="Oculto", strategy="translate"),
            GlossaryEntry(source="Mirror", target="Espelho", strategy="translate"),
            GlossaryEntry(source="Beyonders", target="Beyonders", strategy="translate"),
            GlossaryEntry(source="Lumian", target="Lumian", strategy="keep"),
        ]
        dummy_profile = ProviderProfile(
            id="dummy_gloss",
            name="Dummy",
            base_url="https://api.example.com/v1",
            model="m1",
            cache_namespace="openai:dummy",
        )

        # Path 1: LLM classification cleaned before saving
        with patch("book_analyzer.analyze_book", return_value=fake_analysis), \
             patch("book_analyzer.classify_terms_with_llm", return_value=fake_llm_entries), \
             patch("book_analyzer.save_book_glossary"):
            g_llm = auto_generate_book_glossary(in_epub, book_hash="", profile=dummy_profile)
        llm_sources = {e.source for e in g_llm.entries}
        self.assertEqual(llm_sources, {"Hidden Blade", "Beyonders", "Lumian"})
        self.assertEqual(next(e for e in g_llm.entries if e.source == "Beyonders").strategy, "keep")

        # Path 2: Statistical fallback (no profile) also cleaned
        with patch("book_analyzer.analyze_book", return_value=fake_analysis), \
             patch("book_analyzer.save_book_glossary"):
            g_stat = auto_generate_book_glossary(in_epub, book_hash="", profile=None)
        stat_sources = {e.source for e in g_stat.entries}
        self.assertNotIn("Mirror", stat_sources)
        self.assertIn("Lumian", stat_sources)

    def test_translation_worker_auto_qa_fix_corrects_and_rebuilds(self) -> None:
        """TranslationWorker with auto_qa_fix=True detects QA issues, logs [Auto-QA], fixes them surgically, and rebuilds final EPUB."""
        src_epub = os.path.join(self.tmpdir, "autoqa_src.epub")
        out_epub = os.path.join(self.tmpdir, "autoqa_out.epub")
        create_sample_epub(src_epub)

        g = Glossary(entries=[
            GlossaryEntry(source="Awakening", target="Despertar", strategy="translate"),
        ])
        profile = ProviderProfile(
            id="autoqa_cloud",
            name="AutoQA Cloud",
            base_url="https://api.example.com/v1",
            model="test-flash",
            cache_namespace="openai:autoqa-test",
            workers=1,
            max_batch_chars=7000,
            max_batch_items=25,
            compact_format=True,
        )

        class FakeResp:
            status_code = 200
            headers: dict = {}

            def __init__(self, content: str) -> None:
                self._content = content

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {
                    "choices": [{"message": {"content": self._content}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                }

        def fake_post(url, headers=None, json=None, timeout=None, stream=False):
            sys_prompt = json["messages"][0]["content"]
            usr_prompt = json["messages"][1]["content"]
            if "[QA CORRECTION MODE" in sys_prompt:
                # Surgical Auto-QA pass fixes Awakening -> Despertar
                lines = []
                for line in usr_prompt.splitlines():
                    if line.startswith("[["):
                        lines.append(line.replace("Chapter 1: Awakening", "Capítulo 1: Despertar"))
                return FakeResp("\n".join(lines) if lines else "Capítulo 1: Despertar")
            # Initial pass deliberately leaves 'Awakening' untranslated
            out_lines = []
            for line in usr_prompt.splitlines():
                if line.startswith("[["):
                    out_lines.append(
                        line.replace("Hello", "Olá")
                        .replace("world", "mundo")
                        .replace("Chapter", "Capítulo")
                        .replace("Journey", "Jornada")
                        .replace("A wise quote", "Uma citação sábia")
                        .replace("preserved", "preservada")
                        .replace("across lines.", "entre linhas.")
                        .replace("this is", "este é")
                        .replace("important", "importante")
                        .replace("text.", "texto.")
                    )
            return FakeResp("\n".join(out_lines))

        settings = {
            "engine": "openai_compat",
            "provider_profile": profile,
            "source_lang": "auto",
            "target_lang": "Português do Brasil",
            "bilingual": False,
            "mobi_output_format": "epub",
            "glossary": g,
            "quick_glossary": "",
            "auto_glossary": False,
            "chapter_range": None,
            "skip_non_narrative": False,
            "editorial_ptbr": False,
            "use_context": False,
            "strip_watermarks": True,
            "auto_qa_fix": True,
        }

        logs: list[str] = []
        finished_paths: list[str] = []
        tmp_jobs_db = os.path.join(self.tmpdir, "jobs.db")

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        with patch("translator_engine.requests.post", side_effect=fake_post), \
             patch("ui.workers.JobStore", side_effect=lambda *a, **kw: JobStore(tmp_jobs_db)):
            worker = native_app.TranslationWorker(src_epub, out_epub, settings, self.cache)
            worker.log_added.connect(logs.append)
            worker.finished_ok.connect(finished_paths.append)
            worker.run()

        self.assertEqual(len(finished_paths), 1)
        self.assertTrue(any("[Auto-QA] Corrigindo automaticamente" in m for m in logs), f"Logs: {logs}")
        with zipfile.ZipFile(out_epub, "r") as zf:
            ch1_text = BeautifulSoup(zf.read("OEBPS/chap1.xhtml").decode("utf-8"), "xml").get_text(" ", strip=True)
            self.assertIn("Capítulo 1: Despertar", ch1_text)

    def test_cache_no_double_write_and_speed_optimizations(self) -> None:
        """BaseTranslator avoids double set_many writes and recomputing fingerprint_for; JobStore batches status updates; profiles/engines expose tuned defaults."""
        from providers import DEFAULT_PROFILES

        # 1. Verify no duplicate set_many writes when _translate_uncached invokes on_batch_translated
        set_many_calls: list[list[tuple]] = []
        orig_set_many = self.cache.set_many

        def spy_set_many(rows):
            set_many_calls.append(list(rows))
            return orig_set_many(rows)

        g = Glossary(entries=[GlossaryEntry(source="Hello", target="Olá", strategy="translate")])
        tr = MockTranslator(target_lang="Português do Brasil", glossary=g, cache=self.cache)
        fp_calls = 0
        orig_fp = tr.glossary_obj.fingerprint_for

        def spy_fp(text: str) -> str:
            nonlocal fp_calls
            fp_calls += 1
            return orig_fp(text)

        with patch.object(self.cache, "set_many", side_effect=spy_set_many), \
             patch.object(tr.glossary_obj, "fingerprint_for", side_effect=spy_fp):
            out = tr.translate_batch(["Hello world", "Chapter one", "Hello world"])

        self.assertEqual(len(out), 3)
        # Only 1 set_many call (from on_batch_translated), NOT a second duplicate write in remaining_rows
        self.assertEqual(len(set_many_calls), 1)
        self.assertEqual(len(set_many_calls[0]), 2)
        # fingerprint_for computed once per unique core (2 unique cores), not 3x per segment
        self.assertEqual(fp_calls, 2)

        # 2. Verify Glossary.relevant_for_batch single-pass matching
        g_multi = Glossary(entries=[
            GlossaryEntry(source="Lumian", target="Lumian", strategy="keep"),
            GlossaryEntry(source="Trier", target="Trier", strategy="keep"),
            GlossaryEntry(source="UnusedTerm", target="TermoNaoUsado", strategy="translate"),
        ])
        matched = g_multi.relevant_for_batch(["Lumian walked through the fog.", "Trier was quiet."])
        self.assertEqual({e.source for e in matched}, {"Lumian", "Trier"})

        # 3. Verify tuned provider defaults
        by_id = {p.id: p for p in DEFAULT_PROFILES}
        self.assertEqual(by_id["gemini_flash"].workers, 3)
        self.assertEqual(by_id["gemini_flash"].max_batch_items, 25)
        self.assertEqual(by_id["gemini_flash"].max_batch_chars, 7000)
        self.assertEqual(by_id["gemini_flash_lite"].workers, 3)
        self.assertEqual(by_id["groq"].workers, 3)
        self.assertEqual(by_id["openrouter"].workers, 4)

        # 4. Verify preferred_group_size on GoogleBatchTranslator, HybridTranslator, OpenAICompatibleTranslator
        gt = GoogleBatchTranslator(cache=self.cache)
        self.assertGreaterEqual(gt.preferred_group_size, 128)
        oa = OpenAICompatibleTranslator(
            base_url="https://api.example.com/v1",
            model="m1",
            workers=3,
            max_batch_items=25,
            cache=self.cache,
        )
        self.assertEqual(oa.preferred_group_size, 75)
        hyb = HybridTranslator(reviewer_profile=by_id["gemini_flash"], cache=self.cache)
        self.assertGreaterEqual(hyb.preferred_group_size, 64)

        # 5. Verify JobStore.set_chapters_status_batch
        js = JobStore(os.path.join(self.tmpdir, "batch_jobs.db"))
        try:
            jid = js.create_or_resume_job("h1", "book.epub", "out.epub", "google", "default", "en", "pt-BR", 3)
            for idx in range(3):
                js.init_unit(jid, idx, f"Cap {idx + 1}", "epub", ["hello"], [f"k{idx}"])
            js.set_chapters_status_batch(jid, [(0, "skipped", 0), (1, "translating", None), (2, "done", 12)])
            chs = {c["chapter"]: c for c in js.get_chapters(jid)}
            self.assertEqual(chs[0]["status"], "skipped")
            self.assertEqual(chs[1]["status"], "translating")
            self.assertEqual(chs[2]["status"], "done")
            self.assertEqual(chs[2]["done_segments"], 12)
        finally:
            js.close()

    def test_ui_presets_persistence_collapsible_advanced_and_responsiveness_680_720(self) -> None:
        """1-click presets, settings.json persistence, collapsible advanced panel, reader/QA controls, and 0 overflow at 680px & 720px."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.dialogs import QAInspectionDialog

        app = QApplication.instance() or QApplication([])
        settings_file = os.path.join(self.tmpdir, "settings.json")
        fake_cfg: dict = {}

        def fake_load_settings():
            return dict(fake_cfg)

        def fake_save_settings(updates):
            fake_cfg.update(updates)
            return dict(fake_cfg)

        with patch.object(native_app, "load_settings", side_effect=fake_load_settings), \
             patch.object(native_app, "save_settings", side_effect=fake_save_settings), \
             patch.object(native_app.MainWindow, "refresh_status", lambda self: None):
            win = native_app.MainWindow()
            try:
                # Defaults: best-version checkboxes ON, advanced & ollama pull collapsed
                self.assertTrue(win.editorial_chk.isChecked())
                self.assertTrue(win.auto_glossary_chk.isChecked())
                self.assertTrue(win.chk_skip_non_narrative.isChecked())
                self.assertTrue(win.strip_watermarks_chk.isChecked())
                self.assertTrue(win.auto_qa_chk.isChecked())
                self.assertFalse(win.btn_toggle_advanced.isChecked())
                self.assertTrue(win.advanced_panel.isHidden())
                self.assertTrue(win.ollama_pull_panel.isHidden())

                # 1-Click Presets switch engine, update summary, and persist settings
                win.btn_preset_cloud.click()
                app.processEvents()
                self.assertEqual(win.engine_combo.currentData(), "openai_compat")
                self.assertTrue(win.btn_preset_cloud.isChecked())
                self.assertIn("Editorial PT-BR", win.lbl_preset_summary.text())
                self.assertIn("Sem Watermarks", win.lbl_preset_summary.text())
                self.assertIn("Auto-QA", win.lbl_preset_summary.text())
                self.assertEqual(fake_cfg.get("engine"), "openai_compat")
                self.assertTrue(fake_cfg.get("strip_watermarks"))
                self.assertTrue(fake_cfg.get("auto_qa_fix"))

                win.btn_preset_hybrid.click()
                app.processEvents()
                self.assertEqual(win.engine_combo.currentData(), "hybrid")
                self.assertEqual(fake_cfg.get("engine"), "hybrid")

                win.btn_preset_local.click()
                app.processEvents()
                self.assertEqual(win.engine_combo.currentData(), "local_llm")
                self.assertEqual(fake_cfg.get("engine"), "local_llm")

                win.btn_preset_google.click()
                app.processEvents()
                self.assertEqual(win.engine_combo.currentData(), "google")
                self.assertEqual(fake_cfg.get("engine"), "google")

                # Switch back to cloud + uncheck auto_qa_fix to test persistence on reopen
                win.btn_preset_cloud.click()
                win.auto_qa_chk.setChecked(False)
                app.processEvents()
                self.assertEqual(fake_cfg.get("engine"), "openai_compat")
                self.assertFalse(fake_cfg.get("auto_qa_fix"))

                # Responsiveness at 680px and 720px (collapsed and expanded, google & cloud)
                for width in (680, 720):
                    win.resize(width, 760)
                    win.show()
                    for expanded in (False, True):
                        win.btn_toggle_advanced.setChecked(expanded)
                        for eng in ("google", "openai_compat"):
                            idx = win.engine_combo.findData(eng)
                            win.engine_combo.setCurrentIndex(idx)
                            app.processEvents()
                            app.processEvents()
                            self.assertEqual(
                                win.main_scroll.horizontalScrollBar().maximum(),
                                0,
                                f"Horizontal overflow at width={width}, expanded={expanded}, engine={eng}",
                            )

                # Reader font zoom controls
                orig_font = win._reader_font_size
                win.btn_reader_font_inc.click()
                self.assertGreater(win._reader_font_size, orig_font)
                win.btn_reader_font_dec.click()
                self.assertEqual(win._reader_font_size, orig_font)
            finally:
                win.close()

            # Reopen MainWindow and verify persisted engine & checkbox state restored
            win2 = native_app.MainWindow()
            try:
                self.assertEqual(win2.engine_combo.currentData(), "openai_compat")
                self.assertTrue(win2.btn_preset_cloud.isChecked())
                self.assertFalse(win2.auto_qa_chk.isChecked())
            finally:
                win2.close()

        # Verify QAInspectionDialog summary & quick filter
        probs = [
            {"chapter": 1, "cache_key": "k1", "src": "Hello world", "dst": "Hello world", "issues": ["Texto idêntico ao original"]},
            {"chapter": 2, "cache_key": "k2", "src": "Lumian left", "dst": "Lumi saiu", "issues": ["Termo keep ausente: 'Lumian'"]},
        ]
        dlg = QAInspectionDialog(probs, {1: "Cap. 1", 2: "Cap. 2"}, self.cache)
        try:
            self.assertIn("Texto idêntico ao original", dlg.lbl_issue_summary.text())
            self.assertEqual(dlg.lbl_filter_count.text(), "2/2")
            dlg.filter_edit.setText("Lumian")
            app.processEvents()
            self.assertEqual(dlg.lbl_filter_count.text(), "1/2")
            self.assertTrue(dlg.table.isRowHidden(0))
            self.assertFalse(dlg.table.isRowHidden(1))
        finally:
            dlg.close()

    def test_qa_approve_selected_marks_manual_and_get_manual_keys(self) -> None:
        """QAInspectionDialog._approve_selected marks rows manual=1 in cache and TranslationCache.get_manual_keys returns them."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication
        from ui.dialogs import QAInspectionDialog

        app = QApplication.instance() or QApplication([])
        self.cache.set("k_auto", "Src auto", "Dst auto", manual=0)
        self.cache.set("k_man", "Src man", "Dst man", manual=0)
        self.assertEqual(self.cache.get_manual_keys(["k_auto", "k_man"]), set())

        probs = [
            {"chapter": 0, "cache_key": "k_auto", "src": "Src auto", "dst": "Dst auto", "issues": ["Alerta A"]},
            {"chapter": 1, "cache_key": "k_man", "src": "Src man", "dst": "Dst man", "issues": ["Alerta B"]},
        ]
        dlg = QAInspectionDialog(probs, {0: "Cap. 1", 1: "Cap. 2"}, self.cache)
        try:
            # Uncheck first row, approve only second row
            dlg.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
            dlg.btn_approve_selected.click()
            app.processEvents()
            self.assertEqual(dlg.manual_edits_count, 1)
            self.assertEqual(dlg.table.item(1, 0).checkState(), Qt.CheckState.Unchecked)
            self.assertIn("Aprovado manualmente", dlg.table.item(1, 2).text())
            self.assertEqual(self.cache.get_manual_keys(["k_auto", "k_man"]), {"k_man"})
        finally:
            dlg.close()

    def test_openai_429_triggers_adaptive_cooldown(self) -> None:
        """OpenAICompatibleTranslator records 429 cooldown timestamp and recovers cleanly on retry."""
        tr = OpenAICompatibleTranslator(
            base_url="https://api.example.com/v1",
            model="test-flash",
            workers=3,
            cache=self.cache,
        )
        self.assertEqual(tr._last_429_ts, 0.0)
        calls = [0]

        class FakeResp:
            def __init__(self, status_code: int, content: str = "") -> None:
                self.status_code = status_code
                self._content = content
                self.headers = {"Retry-After": "0.01"} if status_code == 429 else {}
                self.text = ""

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {
                    "choices": [{"message": {"content": self._content}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                }

        def fake_post(url, headers=None, json=None, timeout=None, stream=False):
            calls[0] += 1
            if calls[0] == 1:
                return FakeResp(429)
            return FakeResp(200, '<seg id="0">Texto traduzido após 429.</seg>')

        with patch("translator_engine.requests.post", side_effect=fake_post), patch("time.sleep"):
            out = tr.translate_batch(["Text after rate limit."])

        self.assertEqual(out, ["Texto traduzido após 429."])
        self.assertGreater(tr._last_429_ts, 0.0)
        self.assertEqual(calls[0], 2)

    def test_v22_version_badge_and_contextual_mobi_visibility(self) -> None:
        """MainWindow displays v2.2 badge and shows MOBI output selector only for .mobi/.azw3 files."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        import native_app

        app = QApplication.instance() or QApplication([])
        epub_path = os.path.join(self.tmpdir, "ctx_test.epub")
        mobi_path = os.path.join(self.tmpdir, "ctx_test.mobi")
        create_sample_epub(epub_path)
        with open(mobi_path, "wb") as f:
            f.write(b"fake-mobi")

        with patch.object(native_app, "load_settings", return_value={"output_dir": self.tmpdir}), \
             patch.object(native_app, "save_settings", lambda _u: None), \
             patch.object(native_app.MainWindow, "refresh_status", lambda self: None):
            win = native_app.MainWindow()
            try:
                self.assertEqual(win.version_badge.text(), "v2.2")
                self.assertTrue(win.mobi_combo.isHidden())
                win._set_input_file(epub_path)
                self.assertTrue(win.mobi_combo.isHidden())
                win._set_input_file(mobi_path)
                self.assertFalse(win.mobi_combo.isHidden())
            finally:
                win.close()

    def test_llamacpp_local_profile_and_builder(self) -> None:
        """DEFAULT_PROFILES includes llamacpp_local (:8080, workers=2) and build_translator wires it cleanly."""
        from providers import DEFAULT_PROFILES, is_local_profile

        prof = next((p for p in DEFAULT_PROFILES if p.id == "llamacpp_local"), None)
        self.assertIsNotNone(prof)
        self.assertTrue(is_local_profile(prof))
        self.assertEqual(prof.base_url, "http://localhost:8080/v1")
        self.assertEqual(prof.workers, 2)
        self.assertTrue(prof.compact_format)

        tr = build_translator(engine="local_llm", provider_profile=prof, cache=self.cache)
        self.assertIsInstance(tr, OpenAICompatibleTranslator)
        self.assertEqual(tr.workers, 2)
        self.assertEqual(tr.base_url, "http://localhost:8080/v1")
        self.assertTrue(tr.compact_format)

    def test_openai_monotonic_progress_and_shared_429_cooldown(self) -> None:
        """Parallel compact streaming reports strictly monotonic progress and sets shared _cooldown_until on 429."""
        tr = OpenAICompatibleTranslator(
            base_url="https://api.example.com/v1",
            model="test-flash",
            workers=2,
            max_batch_items=2,
            compact_format=True,
            cache=self.cache,
        )
        seen_progress: list[int] = []

        class FakeStreamResp:
            status_code = 200
            headers: dict = {}
            text = ""

            def __init__(self, lines: list[str]) -> None:
                self._lines = lines

            def raise_for_status(self) -> None:
                return None

            def iter_lines(self):
                for ln in self._lines:
                    yield ln.encode("utf-8")

            def close(self) -> None:
                return None

        def fake_post(url, headers=None, json=None, timeout=None, stream=False):
            import json as _json
            lines = [
                'data: ' + _json.dumps({"choices": [{"delta": {"content": "[[0]] Um\n[[1]] Dois"}}]}),
                "data: [DONE]",
            ]
            return FakeStreamResp(lines)

        with patch("translator_engine.requests.post", side_effect=fake_post):
            tr.translate_batch(
                ["One", "Two", "Three", "Four"],
                progress_cb=lambda cur, _tot: seen_progress.append(cur),
            )

        self.assertGreater(len(seen_progress), 0)
        for prev, nxt in zip(seen_progress, seen_progress[1:]):
            self.assertGreaterEqual(nxt, prev, f"Progress moved backwards: {seen_progress}")

    def test_finalize_compact_group_recovers_echoed_english_batch(self) -> None:
        """_finalize_compact_group detects when an LLM echoes a batch untranslated and recovers via split/single."""
        from engine.prompts import _finalize_compact_group

        group = [
            "Inside an empty house, Angouleme waited quietly for Hidden Blade.",
            "After losing contact, he switched emergency communication channels.",
            "Early the previous morning, he wrapped up the Moran Avigny case.",
            "Finally, Franca emerged from the shadows wearing her dark cloak.",
        ]
        # Simulate LLM returning all 4 markers verbatim in English
        echoed_parsed = {i: txt for i, txt in enumerate(group)}
        calls: list[list[str]] = []

        def fake_compact(sub: list[str]) -> list[str]:
            calls.append(list(sub))
            return [f"PT: {s}" for s in sub]

        res = _finalize_compact_group(
            engine_name="openai:test",
            group=group,
            parsed=echoed_parsed,
            translate_compact_fn=fake_compact,
            translate_single_fn=lambda s: f"PT1: {s}",
        )
        self.assertEqual(res, [f"PT: {s}" for s in group])
        self.assertEqual(len(calls), 2, "Should split the echoed batch in half to recover cleanly")

    def test_auto_qa_catches_segments_missing_from_cache(self) -> None:
        """TranslationWorker(auto_qa_fix=True) must detect and fix segments absent from cache.db (Tradução vazia)."""
        import native_app
        from job_store import compute_file_hash

        src_epub = os.path.join(self.tmpdir, "autoqa_missing_src.epub")
        out_epub = os.path.join(self.tmpdir, "autoqa_missing_out.epub")
        create_sample_epub(src_epub)

        qa_retranslate_calls: list[list[str]] = []

        class EchoOnceTranslator(MockTranslator):
            """On first run, skip caching Chapter 2's paragraph so it is absent from cache.db."""
            def _translate_uncached(self, items, cancel_check=None, batch_progress_cb=None, on_batch_translated=None):
                out = []
                for item in items:
                    if "wise quote" in item and not qa_retranslate_calls:
                        # Echo untranslated -> _should_cache returns False -> missing from cache!
                        out.append(item)
                    else:
                        out.append(f"Traduzido: {item}")
                if on_batch_translated:
                    on_batch_translated(items, out)
                return out

        def fake_builder(**kw):
            tr = EchoOnceTranslator(cache=self.cache, target_lang="Português do Brasil")
            if not kw.get("use_context", True):
                # Surgical Auto-QA pass uses use_context=False
                orig_uncached = tr._translate_uncached

                def _spy(items, **kwargs):
                    qa_retranslate_calls.append(list(items))
                    return orig_uncached(items, **kwargs)

                tr._translate_uncached = _spy
            return tr

        settings = {
            "engine": "google",
            "source_lang": "auto",
            "target_lang": "Português do Brasil",
            "bilingual": False,
            "mobi_output_format": "epub",
            "glossary": Glossary(),
            "chapter_range": None,
            "skip_non_narrative": False,
            "editorial_ptbr": False,
            "use_context": True,
            "auto_qa_fix": True,
            "strip_watermarks": True,
            "book_hash": compute_file_hash(src_epub),
        }

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        with patch("native_app.build_translator", side_effect=fake_builder):
            worker = native_app.TranslationWorker(src_epub, out_epub, settings, self.cache)
            worker.run()

        self.assertGreaterEqual(len(qa_retranslate_calls), 1, "Auto-QA must trigger for cache-missing segments")
        flattened = [t for batch in qa_retranslate_calls for t in batch]
        self.assertTrue(any("wise quote" in t for t in flattened))

    def test_restore_inline_tags_strips_orphan_hallucinated_placeholders(self) -> None:
        """restore_inline_tags strips hallucinated <brN/> and unknown <tN> when absent from tag_map."""
        soup = BeautifulSoup("<p>Texto simples</p>", "xml")
        p = soup.find("p")
        nodes = restore_inline_tags(p, "“Não é de se surpreender…<br0/>Jenna compreendeu.<t2>ok</t2>", {}, soup)
        rendered = "".join(str(n) for n in nodes)
        self.assertNotIn("<br0/>", rendered)
        self.assertNotIn("<t2>", rendered)
        self.assertEqual(rendered, "“Não é de se surpreender… Jenna compreendeu.ok")

        soup2 = BeautifulSoup("<p><em>Olá</em> mundo</p>", "xml")
        p2 = soup2.find("p")
        _, tmap = protect_inline_tags(p2)
        nodes2 = restore_inline_tags(p2, "<t0>Olá</t0><br9/>mundo<t9>extra</t9>", tmap, soup2)
        p2.clear()
        for n in nodes2:
            p2.append(n)
        self.assertNotIn("<t9>", str(p2))
        self.assertNotIn("<br9/>", str(p2))
        self.assertEqual(p2.get_text(), "Olá mundoextra")

    def test_classify_terms_with_llm_chunks_for_local_profile(self) -> None:
        """classify_terms_with_llm splits large term lists into small chunks for local servers."""
        import json
        from types import SimpleNamespace
        from book_analyzer import AnalysisResult, TermOccurrence, classify_terms_with_llm

        terms = [
            TermOccurrence(
                term=f"ArcaneEntity{i}",
                frequency=10 - (i % 5),
                category_hint="person",
                contexts=[f"Contexto longo {i} " + ("palavra " * 30), "Segundo contexto extra " * 10],
            )
            for i in range(40)
        ]
        analysis = AnalysisResult(book_hash="localhash", total_segments=200, top_terms=terms)
        local_profile = SimpleNamespace(
            id="llamacpp_local",
            base_url="http://localhost:8080/v1",
            model="gemma-3-4b-it-Q4_K_M.gguf",
            cache_namespace="llamacpp",
            get_api_key=lambda: "",
        )

        seen_prompts: list[str] = []

        def fake_call_chat(self_tr, sys_prompt: str, user_prompt: str) -> str:
            seen_prompts.append(user_prompt)
            items = json.loads(user_prompt)
            out = [
                {
                    "source": it["term"],
                    "category": "person",
                    "strategy": "keep",
                    "target": it["term"],
                    "gender": "",
                }
                for it in items
            ]
            return json.dumps(out)

        with patch("translator_engine.OpenAICompatibleTranslator._call_chat", new=fake_call_chat):
            entries = classify_terms_with_llm(analysis, local_profile, top_n=40)

        self.assertGreaterEqual(len(seen_prompts), 2, "Local profile must chunk 40 verbose terms")
        for p in seen_prompts:
            self.assertLessEqual(len(p), 2600, f"Local glossary chunk too large: {len(p)} chars")
        self.assertEqual(len(entries), 40)


if __name__ == "__main__":
    unittest.main(verbosity=2)
