"""Fast statistical book entity & terminology analyzer (< 2s scan, no AI required)."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import os
import re
from typing import Any, Callable, Optional

from glossary import Glossary, GlossaryEntry, save_book_glossary
from job_store import compute_file_hash
from pipeline import list_book_units

ENGLISH_STOPWORDS = {
    "A", "About", "Above", "After", "Again", "Against", "All", "Am", "An", "And",
    "Any", "Are", "Aren't", "As", "At", "Be", "Because", "Been", "Before", "Being",
    "Below", "Between", "Both", "But", "By", "Can", "Can't", "Cannot", "Could",
    "Couldn't", "Did", "Didn't", "Do", "Does", "Doesn't", "Doing", "Don't", "Down",
    "During", "Each", "Few", "For", "From", "Further", "Had", "Hadn't", "Has",
    "Hasn't", "Have", "Haven't", "Having", "He", "He'd", "He'll", "He's", "Her",
    "Here", "Here's", "Hers", "Herself", "Him", "Himself", "His", "How", "How's",
    "I", "I'd", "I'll", "I'm", "I've", "If", "In", "Into", "Is", "Isn't", "It",
    "It's", "Its", "Itself", "Just", "Let's", "Me", "More", "Most", "Mustn't",
    "My", "Myself", "No", "Nor", "Not", "Now", "Of", "Off", "On", "Once", "Only",
    "Or", "Other", "Ought", "Our", "Ours", "Ourselves", "Out", "Over", "Own",
    "Same", "Shan't", "She", "She'd", "She'll", "She's", "Should", "Shouldn't",
    "So", "Some", "Such", "Than", "That", "That's", "The", "Their", "Theirs",
    "Them", "Themselves", "Then", "There", "There's", "These", "They", "They'd",
    "They'll", "They're", "They've", "This", "Those", "Through", "To", "Too",
    "Under", "Until", "Up", "Very", "Was", "Wasn't", "We", "We'd", "We'll",
    "We're", "We've", "Were", "Weren't", "What", "What's", "When", "When's",
    "Where", "Where's", "Which", "While", "Who", "Who's", "Whom", "Why", "Why's",
    "With", "Won't", "Would", "Wouldn't", "You", "You'd", "You'll", "You're",
    "You've", "Your", "Yours", "Yourself", "Yourselves",
}

GENERIC_COMMON_WORDS = {
    "black", "white", "red", "blue", "green", "yellow", "gold", "golden", "silver",
    "gray", "grey", "brown", "purple", "dark", "light", "bright",
    "hand", "hands", "eye", "eyes", "head", "heart", "blood", "body", "face",
    "voice", "mind", "soul", "spirit", "death", "life", "world", "time", "day",
    "days", "night", "nights", "year", "years", "morning", "evening", "noon",
    "man", "men", "woman", "women", "boy", "girl", "child", "children", "people",
    "lord", "lady", "sir", "mr", "mrs", "ms", "miss", "madam", "madame", "master",
    "king", "queen", "prince", "princess", "emperor", "empress", "duke", "count",
    "god", "gods", "goddess", "father", "mother", "brother", "sister", "son", "daughter",
    "chapter", "volume", "vol", "book", "part", "section", "prologue", "epilogue",
    "bag", "sword", "swords", "blade", "mirror", "door", "room", "house", "hall",
    "city", "town", "village", "street", "road", "path", "way", "place", "side",
    "north", "south", "east", "west", "left", "right", "up", "down",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "yes", "no", "well", "oh", "ah", "eh", "hm", "hmm", "hey", "huh", "okay", "ok",
    "please", "sorry", "thank", "thanks", "hello", "goodbye", "bye", "wait",
    "stop", "look", "listen", "come", "go", "great", "old", "new", "first",
    "second", "third", "last", "next", "true", "false", "high", "low", "big",
    "small", "long", "short", "one", "two", "three", "four", "five", "six",
    "seven", "eight", "nine", "ten", "hundred", "thousand", "million",
}

_WATERMARK_DOMAIN_RE = re.compile(
    r"(freewe[bɓ]novel|novelfull|webnovel|readlightnovel|wuxiaworld|novels?\.(?:com|net|org)|\.(?:com|net|org)\b)",
    re.IGNORECASE,
)


def _has_spoof_unicode(text: str) -> bool:
    return any(0x1D400 <= ord(ch) <= 0x1D7FF for ch in text)


def _is_noisy_term(term: str) -> bool:
    """Return True if a candidate term is generic, numeric, stopword, or scrape watermark."""
    clean = (term or "").strip()
    if not clean or len(clean) < 2 or clean.isnumeric():
        return True
    if clean in ENGLISH_STOPWORDS or clean.lower() in GENERIC_COMMON_WORDS:
        return True
    if _WATERMARK_DOMAIN_RE.search(clean) or _has_spoof_unicode(clean):
        return True
    words = [w.strip("'-") for w in clean.split() if w.strip("'-")]
    if words and all((w in ENGLISH_STOPWORDS or w.lower() in GENERIC_COMMON_WORDS) for w in words):
        return True
    return False

SENTENCE_SPLIT_REGEX = re.compile(r"(?<=[.!?])\s+")
CAP_WORD_REGEX = re.compile(r"\b[A-Z][a-z]+(?:'[a-z]+)?\b")
EMPHASIS_REGEX = re.compile(r"<(?:em|i)[^>]*>(.*?)</(?:em|i)>", re.IGNORECASE)
SINGLE_QUOTE_REGEX = re.compile(r"['‘]([A-Za-z0-9\s]{2,40})['’]")


@dataclass
class TermOccurrence:
    term: str
    frequency: int
    category_hint: str = ""
    contexts: list[str] = field(default_factory=list)


@dataclass
class AnalysisResult:
    book_hash: str
    total_segments: int
    top_terms: list[TermOccurrence]


def _extract_texts_and_emphasis(file_path: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Extract plain block texts and (emphasized_term, context) pairs from EPUB, PDF, or MOBI/AZW3."""
    ext = os.path.splitext(file_path)[1].lower()
    texts: list[str] = []
    emphasis_pairs: list[tuple[str, str]] = []
    if ext == ".epub":
        try:
            import zipfile
            from bs4 import BeautifulSoup

            with zipfile.ZipFile(file_path, "r") as zf:
                for name in zf.namelist():
                    if name.lower().endswith((".xhtml", ".html", ".htm")):
                        data = zf.read(name).decode("utf-8", errors="replace")
                        soup = BeautifulSoup(data, "html.parser")
                        for tag in soup.find_all(
                            ["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote"]
                        ):
                            txt = tag.get_text(" ", strip=True)
                            if not txt:
                                continue
                            texts.append(txt)
                            for em_tag in tag.find_all(["em", "i"]):
                                em_clean = em_tag.get_text(" ", strip=True)
                                if 2 <= len(em_clean) <= 40 and not _is_noisy_term(em_clean):
                                    emphasis_pairs.append((em_clean, txt[:180]))
        except Exception:
            pass
    elif ext == ".pdf":
        try:
            import pymupdf as fitz

            doc = fitz.open(file_path)
            try:
                for page in doc:
                    txt = page.get_text()
                    for line in txt.split("\n\n"):
                        s = line.strip()
                        if s:
                            texts.append(s)
            finally:
                doc.close()
        except Exception:
            pass
    elif ext in (".mobi", ".azw3"):
        import shutil
        import tempfile
        from mobi_processor import extract_mobi_to_epub

        temp_dir = tempfile.mkdtemp(prefix="analyzer_mobi_")
        try:
            temp_epub = os.path.join(temp_dir, "book.epub")
            extract_mobi_to_epub(file_path, temp_epub)
            return _extract_texts_and_emphasis(temp_epub)
        except Exception:
            pass
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
    return texts, emphasis_pairs


def _extract_raw_texts(file_path: str) -> list[str]:
    texts, _emphasis = _extract_texts_and_emphasis(file_path)
    return texts


def analyze_book(
    file_path: str,
    top_limit: int = 300,
    max_contexts: int = 2,
) -> AnalysisResult:
    """Analyze a book to extract high-frequency capitalized entities, names and terms outside sentence beginnings."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")

    book_hash = compute_file_hash(file_path)
    all_texts, emphasis_pairs = _extract_texts_and_emphasis(file_path)

    freq_counter: Counter[str] = Counter()
    term_contexts: dict[str, list[str]] = defaultdict(list)
    category_hints: dict[str, str] = {}

    # 0. Register DOM-extracted emphasized terms (<em>/<i>) from EPUB/MOBI
    for em_clean, ctx in emphasis_pairs:
        if 2 <= len(em_clean) <= 40 and not _is_noisy_term(em_clean):
            freq_counter[em_clean] += 2
            category_hints[em_clean] = "emphasis"
            if len(term_contexts[em_clean]) < max_contexts:
                term_contexts[em_clean].append(ctx)

    for raw_text in all_texts:
        if not raw_text or not raw_text.strip():
            continue

        clean_text = raw_text.strip()

        # 1. Extract emphasized terms if inline HTML tags remain
        for em in EMPHASIS_REGEX.findall(clean_text):
            em_clean = em.strip()
            if 2 <= len(em_clean) <= 40 and not _is_noisy_term(em_clean):
                freq_counter[em_clean] += 2  # Boost emphasized terms
                category_hints[em_clean] = "emphasis"
                if len(term_contexts[em_clean]) < max_contexts:
                    term_contexts[em_clean].append(clean_text[:180])

        # 2. Extract terms inside single quotes '...'
        for q in SINGLE_QUOTE_REGEX.findall(clean_text):
            q_clean = q.strip()
            if 2 <= len(q_clean) <= 40 and not _is_noisy_term(q_clean):
                freq_counter[q_clean] += 1
                if q_clean not in category_hints:
                    category_hints[q_clean] = "quoted"
                if len(term_contexts[q_clean]) < max_contexts:
                    term_contexts[q_clean].append(clean_text[:180])

        # 3. Strip inline tags for sentence/n-gram parsing
        text_without_tags = re.sub(r"<[^>]+>", " ", clean_text)
        sentences = SENTENCE_SPLIT_REGEX.split(text_without_tags)

        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue

            # Tokenize words
            words = re.findall(r"\b[A-Za-z0-9'-]+\b", sent)
            if len(words) < 2:
                continue

            # First word of sentence is ignored for capitalization candidates
            first_word = words[0]

            # Scan words from index 1 onwards
            i = 1
            while i < len(words):
                w = words[i]
                if w[0].isupper() and w not in ENGLISH_STOPWORDS and not w.isnumeric():
                    # Form n-grams of 1 to 4 consecutive capitalized words
                    ngram_words = [w]
                    j = i + 1
                    while j < min(len(words), i + 4) and words[j][0].isupper() and words[j] not in ENGLISH_STOPWORDS:
                        ngram_words.append(words[j])
                        j += 1

                    # Register longest n-gram
                    candidate = " ".join(ngram_words)
                    if not _is_noisy_term(candidate):
                        freq_counter[candidate] += 1
                        if candidate not in category_hints:
                            category_hints[candidate] = "person" if len(ngram_words) >= 2 else "term"
                        if len(term_contexts[candidate]) < max_contexts:
                            term_contexts[candidate].append(sent[:180])

                    # Also register individual multi-word parts if length > 1 and high signal
                    if len(ngram_words) > 1:
                        for single_w in ngram_words:
                            if not _is_noisy_term(single_w):
                                freq_counter[single_w] += 1

                    i = j
                else:
                    i += 1

    # Filter out stopwords, generic words, and scrape watermarks
    cleaned_items: list[tuple[str, int]] = []
    for term, count in freq_counter.items():
        if _is_noisy_term(term):
            continue
        cleaned_items.append((term, count))

    # Sort by frequency descending
    cleaned_items.sort(key=lambda x: x[1], reverse=True)
    top_slice = cleaned_items[:top_limit]

    results: list[TermOccurrence] = []
    for term, count in top_slice:
        hint = category_hints.get(term, "term")
        ctx = term_contexts.get(term, [])
        results.append(TermOccurrence(term=term, frequency=count, category_hint=hint, contexts=ctx))

    return AnalysisResult(
        book_hash=book_hash,
        total_segments=len(all_texts),
        top_terms=results,
    )


def classify_terms_with_llm(
    analysis_result: AnalysisResult,
    profile: Any,
    top_n: int = 150,
) -> list[Any]:
    """Classify top terms using an LLM provider profile."""
    terms_to_classify = analysis_result.top_terms[:top_n]
    if not terms_to_classify:
        return []

    import json
    from glossary import GlossaryEntry
    from providers import is_local_profile
    from translator_engine import OpenAICompatibleTranslator

    try:
        local_mode = bool(is_local_profile(profile))
    except Exception:
        base_u = (getattr(profile, "base_url", "") or "").lower()
        local_mode = ("localhost" in base_u) or ("127.0.0.1" in base_u)

    prompt_data = [
        {
            "term": t.term,
            "category_hint": t.category_hint,
            "contexts": [c[:120] for c in t.contexts[:1]] if local_mode else t.contexts,
        }
        for t in terms_to_classify
    ]

    system_prompt = (
        "You are an expert literary translation assistant specializing in terminology and entity classification. "
        "Analyze the provided list of terms extracted from a book (including contexts) and return a JSON list of objects with the schema:\n"
        "[\n"
        '  {"source": "term name", "category": "person|place|technique|idiom|other", '
        '"strategy": "keep|translate|adapt", "target": "Portuguese translation or same as source if keep", "gender": "m|f|"}\n'
        "]\n"
        "Rules:\n"
        "- SKIP ordinary everyday English words, common honorifics (Mr, Madam, Sir), colors, body parts, or generic nouns.\n"
        "- Only include true proper names, locations, organizations, artifacts, titles/cultivation terms, or domain vocabulary.\n"
        "- Proper names of people/characters should usually have strategy 'keep' (target == source).\n"
        "- Names of locations, magical techniques, martial arts, or organizations should usually have strategy 'translate' with natural PT-BR target.\n"
        "- Return ONLY valid raw JSON array. Do not include markdown code fences or conversational text."
    )

    max_chunk_chars = 2400 if local_mode else 16000
    chunks: list[list[dict[str, Any]]] = []
    cur_chunk: list[dict[str, Any]] = []
    cur_len = 2  # "[]"
    for item in prompt_data:
        item_str = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
        added = len(item_str) + (1 if cur_chunk else 0)
        if cur_chunk and (cur_len + added) > max_chunk_chars:
            chunks.append(cur_chunk)
            cur_chunk = [item]
            cur_len = 2 + len(item_str)
        else:
            cur_chunk.append(item)
            cur_len += added
    if cur_chunk:
        chunks.append(cur_chunk)

    translator = OpenAICompatibleTranslator(
        base_url=profile.base_url,
        api_key=profile.get_api_key(),
        model=profile.model,
        temperature=0.1,
        timeout=180,
    )

    all_entries: list[GlossaryEntry] = []
    seen_sources: set[str] = set()
    succeeded_chunks = 0
    last_exc: Optional[Exception] = None

    for chunk in chunks:
        user_prompt = json.dumps(chunk, ensure_ascii=False, separators=(",", ":"))
        chunk_ok = False
        for attempt in range(2):
            try:
                raw = translator._call_chat(system_prompt, user_prompt)
                clean = raw.strip()
                if clean.startswith("```"):
                    clean = re.sub(r"^```(?:json)?\s*", "", clean)
                    clean = re.sub(r"\s*```$", "", clean)
                parsed = json.loads(clean)
                if isinstance(parsed, list):
                    for item in parsed:
                        if isinstance(item, dict) and "source" in item:
                            src = str(item["source"]).strip()
                            if _is_noisy_term(src):
                                continue
                            tgt = str(item.get("target", src)).strip()
                            strat = str(item.get("strategy", "keep" if tgt == src else "translate")).strip()
                            if strat == "translate" and not tgt:
                                continue
                            cat = str(item.get("category", "")).strip()
                            gen = str(item.get("gender", "")).strip()
                            key = src.lower()
                            if key not in seen_sources:
                                seen_sources.add(key)
                                all_entries.append(
                                    GlossaryEntry(
                                        source=src,
                                        target=tgt,
                                        strategy=strat,
                                        category=cat,
                                        gender=gen,
                                    )
                                )
                    chunk_ok = True
                    succeeded_chunks += 1
                    break
            except Exception as exc:
                last_exc = exc
        if not chunk_ok and succeeded_chunks == 0 and len(chunks) == 1 and last_exc is not None:
            raise last_exc

    if succeeded_chunks == 0 and last_exc is not None:
        raise last_exc
    return all_entries


def auto_generate_book_glossary(
    file_path: str,
    book_hash: str,
    profile: Any = None,
    max_terms: int = 60,
    min_frequency: int = 3,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Glossary:
    """Automatically analyze a book and persist a high-signal glossary before translation starts."""
    if progress_cb:
        progress_cb("[Glossário Auto] Extraindo termos e nomes principais do livro...")

    analysis = analyze_book(file_path, top_limit=max_terms * 2)
    filtered_terms = [t for t in analysis.top_terms if t.frequency >= min_frequency]
    if len(filtered_terms) < 5:
        filtered_terms = [t for t in analysis.top_terms if t.frequency >= 2]
    if not filtered_terms:
        filtered_terms = analysis.top_terms[:max_terms]
    else:
        filtered_terms = filtered_terms[:max_terms]

    if not filtered_terms:
        return Glossary()

    filtered_analysis = AnalysisResult(
        book_hash=analysis.book_hash,
        total_segments=analysis.total_segments,
        top_terms=filtered_terms,
    )

    entries: list[GlossaryEntry] = []
    if profile is not None and getattr(profile, "base_url", "") and getattr(profile, "model", ""):
        try:
            if progress_cb:
                progress_cb(
                    f"[Glossário Auto] Classificando {len(filtered_terms)} termos com IA ({profile.model})..."
                )
            entries = classify_terms_with_llm(filtered_analysis, profile, top_n=max_terms)
        except Exception as exc:
            if progress_cb:
                progress_cb(
                    f"[Glossário Auto] Aviso: classificação IA indisponível ({exc}); usando extração estatística."
                )
            entries = []

    if entries:
        entries, _removed, _normalized = clean_glossary_entries(entries)

    if not entries:
        entries = [
            GlossaryEntry(
                source=t.term,
                target=t.term,
                strategy="keep",
                category="person" if t.category_hint == "person" else "term",
            )
            for t in filtered_terms
        ]
        entries, _removed, _normalized = clean_glossary_entries(entries)

    glossary = Glossary(entries=entries)
    if book_hash and not glossary.is_empty():
        save_book_glossary(book_hash, glossary)
        if progress_cb:
            progress_cb(f"[Glossário Auto] Salvo automaticamente com {len(glossary.entries)} termos de alta frequência.")
    return glossary


def clean_glossary_entries(entries: list[GlossaryEntry]) -> tuple[list[GlossaryEntry], int, int]:
    """Remove generic/noisy terms and single-word translate entries that conflict with multi-word keep terms.

    Returns (cleaned_entries, removed_count, normalized_to_keep_count).
    """
    keep_subwords: set[str] = set()
    for e in entries:
        if e.strategy == "keep":
            parts = [w.strip("'-").lower() for w in e.source.split() if w.strip("'-")]
            if len(parts) >= 2:
                keep_subwords.update(parts)

    cleaned: list[GlossaryEntry] = []
    removed = 0
    normalized = 0
    for e in entries:
        src = (e.source or "").strip()
        if not src or _is_noisy_term(src):
            removed += 1
            continue
        if (
            e.strategy in ("translate", "adapt")
            and " " not in src
            and src.strip("'-").lower() in keep_subwords
        ):
            removed += 1
            continue
        if e.strategy in ("translate", "adapt") and e.target and src.lower() == e.target.strip().lower():
            cleaned.append(
                GlossaryEntry(
                    source=src,
                    target=src,
                    strategy="keep",
                    category=e.category,
                    gender=e.gender,
                    note=e.note,
                )
            )
            normalized += 1
            continue
        cleaned.append(e)

    return cleaned, removed, normalized
