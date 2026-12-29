"""Structure-preserving EPUB translator."""

from __future__ import annotations

import copy
import os
import posixpath
import re
import shutil
import tempfile
import unicodedata
import urllib.parse
import zipfile
from typing import Any, Callable, Optional

from bs4 import BeautifulSoup, NavigableString, Tag

from chapter_runner import Unit, is_unit_included, run_units
from engine.cache import _IGNORABLE_WATERMARK_RE, _normalize_homoglyphs
from job_store import JobStore, compute_file_hash
from section_classifier import (
    classify_epub_section,
    extract_epub_toc_map_from_dir,
    extract_epub_toc_map_from_zip,
    extract_opf_section_hints,
)
from translator_engine import BaseTranslator, TranslationCancelled, _log_event

SKIP_PARENTS = {"script", "style", "code", "pre", "svg", "math", "noscript"}
BLOCK_TAGS = {
    "p",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "blockquote",
    "dt",
    "dd",
    "figcaption",
    "th",
    "td",
    "caption",
    "div",
}
CONTAINER_BLOCK_TAGS = {
    "p",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "blockquote",
    "dt",
    "dd",
    "figcaption",
    "th",
    "td",
    "caption",
    "div",
    "ul",
    "ol",
    "table",
    "section",
    "article",
    "header",
    "footer",
    "aside",
    "figure",
    "nav",
}
INLINE_TAGS = {
    "em",
    "i",
    "b",
    "strong",
    "span",
    "a",
    "sup",
    "sub",
    "u",
    "small",
    "cite",
    "q",
    "mark",
    "abbr",
    "s",
    "del",
    "ins",
    "ruby",
    "rt",
    "rp",
}
VOID_INLINE_TAGS = {"br", "wbr"}

BCP47_MAP = {
    "português do brasil": "pt-BR",
    "português (brasil)": "pt-BR",
    "pt-br": "pt-BR",
    "pt": "pt",
    "portuguese": "pt",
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
    "coreano": "ko",
    "korean": "ko",
    "ko": "ko",
    "russo": "ru",
    "russian": "ru",
    "ru": "ru",
}


def _target_lang_bcp47(target_lang: str) -> str:
    key = (target_lang or "pt-BR").strip().lower()
    return BCP47_MAP.get(key, target_lang.strip() or "pt-BR")


_WM_BRAND_STRICT = r"(?:freewe[bɓ]novel|novelfull|readlightnovel|wuxiaworld)"
_WM_BRAND_ALL = _IGNORABLE_WATERMARK_RE.pattern
_WM_DOMAIN_STRICT = (
    rf"(?:https?://)?(?:www\.)?(?:[a-z0-9-]+\.)*{_WM_BRAND_STRICT}"
    r"(?:\s*\.\s*[a-z]{2,6})?(?:/[^\s<>)\]]*)?"
)
_WM_DOMAIN_ANY_SITE = (
    rf"(?:https?://)?(?:www\.)?(?:[a-z0-9-]+\.)*{_WM_BRAND_ALL}"
    r"\s*\.\s*[a-z]{2,6}(?:/[^\s<>)\]]*)?"
)
_WM_GENERIC_DOMAIN = (
    r"(?:https?://)?(?:www\.)?[a-z0-9-]{2,}(?:\.[a-z0-9-]+)*"
    r"\s*\.\s*(?:com|net|org|io|co|me|cc|xyz|site|online|info|app|top|club|vip|live|fun|pro|tv|ws|gg)"
    r"(?:/[^\s<>)\]]*)?"
)
_WM_TARGET = rf"(?:{_WM_DOMAIN_ANY_SITE}|{_WM_DOMAIN_STRICT}|{_WM_GENERIC_DOMAIN}|webnovel)"

_WM_PHRASE_RE = re.compile(
    rf"[\(\[\{{]?\s*(?:"
    rf"follow\s+(?:current|the\s+latest|more|new)\s+novels?\s+(?:on|at|in)\s+{_WM_TARGET}(?:\s+for\s+[^.!?\n<>]{{1,60}})?"
    rf"|read\s+(?:the\s+)?(?:latest|more|newest|full|free)\s+(?:chapters?|novels?|stories)\s+(?:at|on|in|from)\s+{_WM_TARGET}(?:\s+for\s+[^.!?\n<>]{{1,60}})?"
    rf"|(?:new\s+)?(?:novel\s+)?chapters?\s+(?:are|is)\s+(?:published|posted|updated|hosted)\s+(?:on|at|in)\s+{_WM_TARGET}"
    rf"|(?:the\s+)?source\s+of\s+this\s+(?:content|chapter|novel|text)\s+is\s+{_WM_TARGET}"
    rf"|(?:updated|taken|stolen|copied)\s+from\s+{_WM_TARGET}"
    rf"|visit\s+(?:us\s+at\s+)?{_WM_TARGET}(?:\s+for\s+[^.!?\n<>]{{1,80}})?"
    rf"|find\s+authorized\s+novels?\s+(?:in|on|at)\s+{_WM_TARGET}(?:[^.!?\n<>]{{0,80}})?"
    rf"|this\s+chapter\s+is\s+(?:hosted|uploaded|updated)\s+(?:on|at|by)\s+{_WM_TARGET}"
    rf"|(?:acompanhe|siga)\s+(?:os\s+)?(?:romances?|novels?|livros?)\s+(?:atuais|mais\s+recentes?)\s+(?:em|no|na)\s+{_WM_TARGET}(?:\s+para\s+[^.!?\n<>]{{1,60}})?"
    rf"|leia\s+(?:os\s+)?(?:capitulos?|romances?)\s+(?:mais\s+recentes?|novos?|completos?)\s+(?:em|no|na)\s+{_WM_TARGET}(?:\s+para\s+[^.!?\n<>]{{1,60}})?"
    rf"|(?:novos?\s+)?capitulos?\s+(?:sao|foram)\s+(?:publicados?|atualizados?|postados?)\s+(?:em|no|na)\s+{_WM_TARGET}"
    rf"|(?:a\s+)?fonte\s+deste\s+(?:conteudo|capitulo|texto)\s+e\s+{_WM_TARGET}"
    rf"|atualizado\s+(?:de|em|por)\s+{_WM_TARGET}"
    rf"|visite\s+{_WM_TARGET}(?:\s+para\s+[^.!?\n<>]{{1,80}})?"
    rf"|(?:please\s+|directly\s+)?support\s+(?:the\s+)?(?:original\s+)?(?:authors?|creators?|us)\s+(?:on|at|in|via)\s+{_WM_TARGET}(?:[^.!?\n<>]{{0,60}})?"
    rf"|(?:por\s+favor\s+)?apoie\s+(?:diretamente\s+)?(?:os?\s+)?(?:autores?|criadores?|nos)\s+(?:da|do|de|na|no|em)\s+{_WM_TARGET}(?:[^.!?\n<>]{{0,60}})?"
    rf"|(?:\bsource\s*:\s*)?{_WM_DOMAIN_ANY_SITE}"
    rf"|(?:\bsource\s*:\s*)?{_WM_DOMAIN_STRICT}"
    rf")\s*[\)\]\}}]?[.!?]*",
    re.IGNORECASE,
)

_WM_STRICT_SITE_RE = re.compile(
    rf"(?:{_WM_DOMAIN_ANY_SITE}|{_WM_DOMAIN_STRICT})",
    re.IGNORECASE,
)

_WM_PROMO_CUE_RE = re.compile(
    r"\b(?:follow|read|visit|updated|source|chapters?|novels?|support|website|site|hosted|uploaded|authorized|"
    r"leia|visite|acompanhe|siga|fonte|atualizado|capitulos?|romances?|apoie|hospedado)\b",
    re.IGNORECASE,
)

_WM_INLINE_TAG_RE = re.compile(r"</?t\d+>|<br\d*\s*/?>", re.IGNORECASE)
_WM_EMPTY_TAG_RE = re.compile(r"<t(\d+)>\s*</t\1>", re.IGNORECASE)
_WM_EDGE_BR_RE = re.compile(r"^(?:\s*<br\d*\s*/?>\s*)+|(?:\s*<br\d*\s*/?>\s*)+$", re.IGNORECASE)


def _normalize_with_orig_map(text: str) -> tuple[str, list[int]]:
    norm_chars: list[str] = []
    orig_indices: list[int] = []
    for idx, ch in enumerate(text):
        nch = _normalize_homoglyphs(ch)
        for c in nch:
            norm_chars.append(c)
            orig_indices.append(idx)
    return "".join(norm_chars), orig_indices


def _strip_watermarks_single_pass(text: str) -> tuple[str, bool]:
    norm_text, orig_indices = _normalize_with_orig_map(text)
    if not norm_text:
        return text, False

    has_brand = bool(_IGNORABLE_WATERMARK_RE.search(norm_text))
    has_spoof = any(0x1D400 <= ord(ch) <= 0x1D7FF for ch in text)
    if not has_brand and not has_spoof and not _WM_PHRASE_RE.search(norm_text):
        return text, False

    spans: list[tuple[int, int]] = []

    # 1. Remove full promo sentences containing a strict pirate site (e.g., "Please support us on novelfull.")
    if _WM_STRICT_SITE_RE.search(norm_text):
        sent_start = 0
        for m in re.finditer(r"(?:[.!?]+\s+|\n+|<br\d*\s*/?>)", norm_text, re.IGNORECASE):
            seg = norm_text[sent_start : m.end()]
            if _WM_STRICT_SITE_RE.search(seg) and _WM_PROMO_CUE_RE.search(seg):
                spans.append((sent_start, m.end()))
            sent_start = m.end()
        tail = norm_text[sent_start:]
        if tail and _WM_STRICT_SITE_RE.search(tail) and _WM_PROMO_CUE_RE.search(tail):
            spans.append((sent_start, len(norm_text)))

    # 2. Remove explicit watermark phrases and standalone/bracketed pirate domains
    for m in _WM_PHRASE_RE.finditer(norm_text):
        spans.append((m.start(), m.end()))

    if not spans:
        return text, False

    # Merge overlapping spans in normalized coordinates and map back to original string indices
    spans.sort()
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if s >= e:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    orig_spans: list[tuple[int, int]] = []
    for ns, ne in merged:
        os_idx = orig_indices[ns]
        oe_idx = orig_indices[ne - 1] + 1
        while oe_idx < len(text) and unicodedata.combining(text[oe_idx]):
            oe_idx += 1
        if orig_spans and os_idx <= orig_spans[-1][1]:
            orig_spans[-1] = (orig_spans[-1][0], max(orig_spans[-1][1], oe_idx))
        else:
            orig_spans.append((os_idx, oe_idx))

    parts: list[str] = []
    pos = 0
    for os_idx, oe_idx in orig_spans:
        if os_idx > pos:
            parts.append(text[pos:os_idx])
        pos = oe_idx
    if pos < len(text):
        parts.append(text[pos:])

    cleaned = "".join(parts)
    # Remove empty inline tag wrappers left behind by stripped watermarks
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _WM_EMPTY_TAG_RE.sub("", cleaned)
    cleaned = _WM_EDGE_BR_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    return cleaned, True


def strip_pirate_watermarks(text: str) -> str:
    """Remove webnovel pirate-site watermarks (normal, homoglyph, or boilerplate phrases).

    Returns an empty string if the entire paragraph is a watermark, or preserves the
    surrounding literary paragraph intact when a watermark is appended to it.
    """
    if not text or not text.strip():
        return text

    # Check if the whole paragraph (ignoring inline <tN>/<brN/> placeholders) is purely a watermark
    if _WM_INLINE_TAG_RE.search(text):
        plain = re.sub(r"\s+", " ", _WM_INLINE_TAG_RE.sub(" ", text)).strip()
        plain_cleaned, plain_changed = _strip_watermarks_single_pass(plain)
        if plain_changed and not re.sub(r"[\s\(\)\[\]\{\}\-–—|:;,.!?…·•~*]+", "", plain_cleaned):
            return ""

    cleaned, changed = _strip_watermarks_single_pass(text)
    if not changed:
        return text

    visible = _WM_INLINE_TAG_RE.sub("", cleaned).strip()
    if not visible or not re.sub(r"[\s\(\)\[\]\{\}\-–—|:;,.!?…·•~*]+", "", visible):
        return ""
    return cleaned


def protect_inline_tags(element: Tag) -> tuple[str, dict[int, tuple[str, dict]]]:
    """Serialize an element's children into text with numbered <tN> / <brN/> placeholders."""
    tag_map: dict[int, tuple[str, dict]] = {}
    counter = [0]

    def _walk(node) -> str:
        if isinstance(node, NavigableString):
            # Ignore comments / processing instructions
            if type(node) is not NavigableString:
                return ""
            return str(node)

        if not isinstance(node, Tag):
            return ""

        name = node.name.lower() if node.name else ""
        if name in SKIP_PARENTS:
            return ""

        if name in VOID_INLINE_TAGS:
            idx = counter[0]
            counter[0] += 1
            tag_map[idx] = (node.name, dict(node.attrs))
            return f"<br{idx}/>"

        if name in INLINE_TAGS:
            idx = counter[0]
            counter[0] += 1
            tag_map[idx] = (node.name, dict(node.attrs))
            inner = "".join(_walk(child) for child in node.children)
            return f"<t{idx}>{inner}</t{idx}>"

        # Fallback: preserve unknown inline/child elements as numbered wrapper if small, else recurse
        if node.find(True):
            return "".join(_walk(child) for child in node.children)
        idx = counter[0]
        counter[0] += 1
        tag_map[idx] = (node.name, dict(node.attrs))
        return f"<t{idx}>{node.get_text()}</t{idx}>"

    serialized = "".join(_walk(child) for child in element.children)
    return serialized, tag_map


_TOKEN_RE = re.compile(r"(<t(\d+)>|</t(\d+)>|<br(\d+)\s*/?>)", re.IGNORECASE)


def restore_inline_tags(
    element: Tag,
    translated_text: str,
    tag_map: dict[int, tuple[str, dict]],
    soup: BeautifulSoup,
) -> list:
    """Rebuild BeautifulSoup child nodes from translated text and the inline tag map."""
    if not tag_map:
        cleaned = re.sub(r"(?<=\S)<br\d+\s*/?>(?=\S)", " ", translated_text, flags=re.IGNORECASE)
        cleaned = _TOKEN_RE.sub("", cleaned)
        return [NavigableString(cleaned)]

    if (
        len(tag_map) == 1
        and 0 in tag_map
        and tag_map[0][0].lower() not in VOID_INLINE_TAGS
        and not re.search(r"</?t0>", translated_text, re.IGNORECASE)
    ):
        translated_text = f"<t0>{translated_text}</t0>"

    root_nodes: list = []
    stack: list[tuple[int, Tag]] = []

    def _append_node(node) -> None:
        if stack:
            stack[-1][1].append(node)
        else:
            root_nodes.append(node)

    pos = 0
    for match in _TOKEN_RE.finditer(translated_text):
        start, end = match.span()
        if start > pos:
            _append_node(NavigableString(translated_text[pos:start]))
        pos = end

        open_id = match.group(2)
        close_id = match.group(3)
        void_id = match.group(4)

        if open_id is not None:
            idx = int(open_id)
            if idx in tag_map:
                tag_name, attrs = tag_map[idx]
                new_tag = soup.new_tag(tag_name)
                for k, v in attrs.items():
                    new_tag[k] = copy.deepcopy(v)
                _append_node(new_tag)
                stack.append((idx, new_tag))
        elif close_id is not None:
            idx = int(close_id)
            # Pop down to matching open tag if present on stack
            found_at = None
            for i in range(len(stack) - 1, -1, -1):
                if stack[i][0] == idx:
                    found_at = i
                    break
            if found_at is not None:
                del stack[found_at:]
        elif void_id is not None:
            idx = int(void_id)
            if idx in tag_map:
                tag_name, attrs = tag_map[idx]
                new_tag = soup.new_tag(tag_name)
                for k, v in attrs.items():
                    new_tag[k] = copy.deepcopy(v)
                _append_node(new_tag)
            elif (
                start > 0
                and end < len(translated_text)
                and not translated_text[start - 1].isspace()
                and not translated_text[end].isspace()
            ):
                _append_node(NavigableString(" "))

    if pos < len(translated_text):
        _append_node(NavigableString(translated_text[pos:]))

    return root_nodes


def _has_alpha(text: str) -> bool:
    return any(ch.isalpha() for ch in text)


def _is_leaf_translatable_block(tag: Tag) -> bool:
    if not tag.name:
        return False
    name = tag.name.lower()
    if name not in BLOCK_TAGS:
        return False
    for parent in tag.parents:
        if parent.name and parent.name.lower() in SKIP_PARENTS:
            return False
    # Do not select container elements that wrap other block elements
    for desc in tag.descendants:
        if isinstance(desc, Tag) and desc.name and desc.name.lower() in CONTAINER_BLOCK_TAGS:
            return False
    plain = tag.get_text(" ", strip=True)
    return bool(plain and _has_alpha(plain))


def _parse_markup(raw_bytes: bytes, is_xml: bool) -> tuple[BeautifulSoup, bool]:
    text = raw_bytes.decode("utf-8", errors="replace")
    looks_xml = is_xml or text.lstrip().startswith("<?xml") or "http://www.w3.org/1999/xhtml" in text[:600]
    if looks_xml:
        try:
            soup = BeautifulSoup(text, "xml")
            if soup.find(True) is not None:
                return soup, True
        except Exception:
            pass
    soup = BeautifulSoup(text, "lxml")
    return soup, False


def _serialize_markup(soup: BeautifulSoup, is_xml_mode: bool) -> bytes:
    if is_xml_mode:
        return str(soup).encode("utf-8")
    return soup.encode("utf-8")


_HEAD_ONLY_TAGS = frozenset({"title", "meta", "link", "style", "base"})


def _ensure_valid_xhtml_structure(soup: BeautifulSoup, is_xml_mode: bool = True) -> bool:
    """Repair malformed XHTML chapters missing <head> and/or <body> so strict EPUB readers render them.

    Returns True if structural repairs were applied, False if the document already had <head> and <body>.
    """
    html_tag = soup.find("html")
    repaired = False
    if html_tag is None:
        html_tag = soup.new_tag("html")
        if is_xml_mode:
            html_tag["xmlns"] = "http://www.w3.org/1999/xhtml"
        for child in list(soup.contents):
            if isinstance(child, Tag) or (type(child) is NavigableString and child.strip()):
                html_tag.append(child.extract())
        soup.append(html_tag)
        repaired = True
    elif is_xml_mode and not html_tag.get("xmlns"):
        html_tag["xmlns"] = "http://www.w3.org/1999/xhtml"

    head_tag = html_tag.find("head")
    body_tag = html_tag.find("body")
    if head_tag is not None and body_tag is not None and not repaired:
        return False

    loose_children = [
        ch
        for ch in list(html_tag.contents)
        if ch is not head_tag and ch is not body_tag
    ]

    if head_tag is None:
        head_tag = soup.new_tag("head")
        repaired = True
    if body_tag is None:
        body_tag = soup.new_tag("body")
        repaired = True

    for ch in loose_children:
        if isinstance(ch, Tag) and (ch.name or "").lower() in _HEAD_ONLY_TAGS:
            head_tag.append(ch.extract())
        elif isinstance(ch, Tag) or (type(ch) is NavigableString and ch.strip()):
            body_tag.append(ch.extract())

    # Ensure <head> precedes <body> inside <html>
    if head_tag.parent is html_tag:
        head_tag.extract()
    if body_tag.parent is html_tag:
        body_tag.extract()
    html_tag.insert(0, head_tag)
    html_tag.append(body_tag)
    return repaired


def _repair_empty_ncx_from_nav(
    ncx_records: list[dict],
    temp_dir: str,
    opf_soup: Optional[BeautifulSoup],
    opf_dir: str,
) -> None:
    """Populate empty toc.ncx <navMap/> entries from EPUB3 nav.xhtml links when available."""
    if not ncx_records:
        return

    empty_recs = [
        rec for rec in ncx_records
        if rec["soup"].find("navMap") is not None and not rec["soup"].find("navMap").find("navPoint")
    ]
    if not empty_recs:
        return

    nav_full = None
    if opf_soup is not None:
        opf_posix = (opf_dir or "").replace("\\", "/").strip("/")
        for item in opf_soup.find_all("item"):
            href = item.get("href") or ""
            props = (item.get("properties") or "").lower().split()
            if "nav" in props and href:
                clean_href = urllib.parse.unquote(href.split("#")[0]).replace("\\", "/").strip()
                norm = posixpath.normpath(posixpath.join(opf_posix, clean_href) if opf_posix else clean_href).lstrip("./")
                cand = os.path.join(temp_dir, norm.replace("/", os.sep))
                if os.path.isfile(cand):
                    nav_full = cand
                    break

    if not nav_full:
        for root, _dirs, files in os.walk(temp_dir):
            for fname in sorted(files):
                if fname.lower() == "nav.xhtml":
                    nav_full = os.path.join(root, fname)
                    break
            if nav_full:
                break

    if not nav_full or not os.path.isfile(nav_full):
        return

    nav_rel = os.path.relpath(nav_full, temp_dir).replace("\\", "/")
    nav_dir = posixpath.dirname(nav_rel)
    with open(nav_full, "rb") as f:
        nav_soup = BeautifulSoup(f.read().decode("utf-8", errors="replace"), "html.parser")

    nav_el = None
    for cand_nav in nav_soup.find_all("nav"):
        etype = (cand_nav.get("epub:type") or cand_nav.get("type") or cand_nav.get("role") or "").lower()
        if "toc" in etype or "doc-toc" in etype:
            nav_el = cand_nav
            break
    if nav_el is None:
        nav_el = nav_soup.find("nav")
    if nav_el is None:
        return

    links: list[tuple[str, str]] = []
    for a in nav_el.find_all("a", href=True):
        href = (a["href"] or "").strip()
        label = re.sub(r"\s+", " ", a.get_text(" ", strip=True)).strip()
        if href and label:
            links.append((href, label))
    if not links:
        return

    for rec in empty_recs:
        soup = rec["soup"]
        nav_map = soup.find("navMap")
        if nav_map is None:
            continue
        ncx_rel = os.path.relpath(rec["fpath"], temp_dir).replace("\\", "/")
        ncx_dir = posixpath.dirname(ncx_rel)

        for idx, (href, label) in enumerate(links, 1):
            base_part, frag = (href.split("#", 1) + [""])[:2]
            decoded_base = urllib.parse.unquote(base_part).replace("\\", "/")
            joined = posixpath.normpath(posixpath.join(nav_dir, decoded_base) if nav_dir else decoded_base)
            rel_to_ncx = posixpath.relpath(joined, ncx_dir or ".") if ncx_dir else joined
            if frag:
                rel_to_ncx = f"{rel_to_ncx}#{frag}"

            np_tag = soup.new_tag("navPoint", attrs={"id": f"np-{idx}", "playOrder": str(idx)})
            nl_tag = soup.new_tag("navLabel")
            txt_tag = soup.new_tag("text")
            txt_tag.string = label
            nl_tag.append(txt_tag)
            content_tag = soup.new_tag("content", attrs={"src": rel_to_ncx})
            np_tag.append(nl_tag)
            np_tag.append(content_tag)
            nav_map.append(np_tag)

        with open(rec["fpath"], "wb") as f:
            f.write(str(soup).encode("utf-8"))


def _insert_bilingual_original(element: Tag, soup: BeautifulSoup) -> None:
    """Preserve the original text in a subtle .orig-text block above the translated block."""
    orig_div = soup.new_tag("div")
    orig_div["class"] = "orig-text"
    orig_div["style"] = "opacity:0.65; font-size:0.88em; margin-bottom:0.25em;"
    for child in list(element.contents):
        orig_div.append(copy.copy(child))

    tag_name = (element.name or "").lower()
    if tag_name in {"li", "td", "th", "dt", "dd", "caption"}:
        # Must keep wrapper valid inside list/table cells
        element.insert(0, orig_div)
    else:
        element.insert_before(orig_div)


def _get_epub_spine_and_opf(zf: zipfile.ZipFile) -> tuple[list[str], Optional[BeautifulSoup], str]:
    """Resolve spine-ordered archive paths plus parsed OPF soup and OPF base directory."""
    namelist = zf.namelist()
    opf_path = None
    if "META-INF/container.xml" in namelist:
        cdata = zf.read("META-INF/container.xml")
        csoup = BeautifulSoup(cdata, "xml")
        rf = csoup.find("rootfile")
        if rf and rf.get("full-path"):
            cand = rf["full-path"].strip().replace("\\", "/")
            if cand in namelist:
                opf_path = cand
    if not opf_path:
        for n in namelist:
            if n.lower().endswith(".opf"):
                opf_path = n
                break
    if not opf_path:
        files = sorted(n for n in namelist if n.lower().endswith((".xhtml", ".html", ".htm")))
        return files, None, ""

    opf_dir = os.path.dirname(opf_path)
    opf_soup = BeautifulSoup(zf.read(opf_path), "xml")
    manifest = {}
    for item in opf_soup.find_all("item"):
        item_id = item.get("id")
        href = item.get("href")
        if item_id and href:
            manifest[item_id] = urllib.parse.unquote(href)

    spine = opf_soup.find("spine")
    spine_files: list[str] = []
    if spine:
        for itemref in spine.find_all("itemref"):
            idref = itemref.get("idref")
            if idref in manifest:
                href = manifest[idref]
                target_rel = os.path.normpath(os.path.join(opf_dir, href)).replace("\\", "/")
                if target_rel in namelist and target_rel not in spine_files:
                    spine_files.append(target_rel)

    if not spine_files:
        spine_files = sorted(n for n in namelist if n.lower().endswith((".xhtml", ".html", ".htm")))
    return spine_files, opf_soup, opf_dir


def _get_epub_spine_zip_paths(zf: zipfile.ZipFile) -> list[str]:
    """Resolve spine-ordered HTML/XHTML archive paths inside an open EPUB ZipFile."""
    spine_files, _opf_soup, _opf_dir = _get_epub_spine_and_opf(zf)
    return spine_files


def list_epub_units(input_path: str) -> list[dict[str, Any]]:
    """Quickly inspect an EPUB file to list semantically classified chapter units without full extraction."""
    if not os.path.exists(input_path):
        return []
    units: list[dict[str, Any]] = []
    try:
        with zipfile.ZipFile(input_path, "r") as zf:
            spine_files, opf_soup, opf_dir = _get_epub_spine_and_opf(zf)
            opf_hints = extract_opf_section_hints(opf_soup, opf_dir) if opf_soup else {}
            toc_map = extract_epub_toc_map_from_zip(zf, opf_soup=opf_soup, opf_dir=opf_dir)
            for idx, sf in enumerate(spine_files):
                sample_html = ""
                try:
                    with zf.open(sf) as f:
                        header_bytes = f.read(6144)
                    sample_html = header_bytes.decode("utf-8", errors="replace")
                except Exception:
                    pass
                info = classify_epub_section(
                    rel_path=sf,
                    html_sample=sample_html,
                    opf_hint=opf_hints.get(sf, ""),
                    toc_title=toc_map.get(sf, ""),
                )
                units.append(
                    {
                        "index": idx,
                        "title": info.title,
                        "display_label": info.display_label,
                        "section_type": info.section_type,
                        "is_narrative": info.is_narrative,
                        "chapter_number": info.chapter_number,
                        "icon": info.icon,
                        "kind": "chapter",
                    }
                )
    except Exception as exc:
        _log_event(f"[epub] Erro ao listar capítulos: {exc}")
    return units


def extract_epub_preview_snippet(
    input_path: str,
    min_chars: int = 200,
    max_chapters: int = 10,
) -> str:
    """Fast scan of the first spine chapters in an EPUB to grab a representative paragraph."""
    if not os.path.exists(input_path):
        return ""
    best = ""
    try:
        with zipfile.ZipFile(input_path, "r") as zf:
            spine_files = _get_epub_spine_zip_paths(zf)
            for sf in spine_files[: max(1, max_chapters)]:
                try:
                    raw_bytes = zf.read(sf)
                    soup, _xml_mode = _parse_markup(raw_bytes, sf.lower().endswith(".xhtml"))
                    for tag in soup.find_all(BLOCK_TAGS):
                        if not _is_leaf_translatable_block(tag):
                            continue
                        serialized, _tmap = protect_inline_tags(tag)
                        clean = serialized.strip()
                        if not clean or not _has_alpha(clean):
                            continue
                        if len(clean) >= min_chars:
                            return clean
                        if len(clean) > len(best):
                            best = clean
                except Exception:
                    continue
    except Exception as exc:
        _log_event(f"[epub] Erro ao extrair prévia: {exc}")
    return best


def collect_epub_units_for_estimate(input_path: str) -> list[Unit]:
    """Quickly collect classified EPUB units directly from ZIP without extracting to disk."""
    if not os.path.exists(input_path):
        return []
    units: list[Unit] = []
    try:
        with zipfile.ZipFile(input_path, "r") as zf:
            spine_files, opf_soup, opf_dir = _get_epub_spine_and_opf(zf)
            opf_hints = extract_opf_section_hints(opf_soup, opf_dir) if opf_soup else {}
            toc_map = extract_epub_toc_map_from_zip(zf, opf_soup=opf_soup, opf_dir=opf_dir)
            for idx, sf in enumerate(spine_files):
                try:
                    raw_bytes = zf.read(sf)
                except Exception:
                    continue
                soup, _xml_mode = _parse_markup(raw_bytes, sf.lower().endswith(".xhtml"))
                blocks = [tag for tag in soup.find_all(BLOCK_TAGS) if _is_leaf_translatable_block(tag)]
                chapter_texts: list[str] = []
                for blk in blocks:
                    serialized, _tmap = protect_inline_tags(blk)
                    if serialized.strip() and _has_alpha(serialized):
                        chapter_texts.append(serialized)
                info = classify_epub_section(
                    rel_path=sf,
                    html_sample=raw_bytes[:6144].decode("utf-8", errors="replace"),
                    opf_hint=opf_hints.get(sf, ""),
                    toc_title=toc_map.get(sf, ""),
                    text_block_count=len(chapter_texts),
                )
                units.append(
                    Unit(
                        index=idx,
                        title=info.title,
                        kind="chapter",
                        texts=chapter_texts,
                        section_type=info.section_type,
                        display_label=info.display_label,
                        is_narrative=info.is_narrative,
                    )
                )
    except Exception as exc:
        _log_event(f"[epub] Erro ao estimar unidades: {exc}")
    return units


def _read_spine_order(temp_dir: str) -> list[str]:
    """Read the OPF spine to determine the true reading order of chapters."""
    try:
        container_path = os.path.join(temp_dir, "META-INF", "container.xml")
        opf_rel_path = None
        if os.path.exists(container_path):
            with open(container_path, "rb") as f:
                csoup = BeautifulSoup(f.read(), "xml")
            rootfile = csoup.find("rootfile")
            if rootfile and rootfile.get("full-path"):
                opf_rel_path = rootfile["full-path"].strip().replace("\\", "/")

        opf_path = None
        if opf_rel_path:
            cand = os.path.normpath(os.path.join(temp_dir, opf_rel_path))
            if os.path.exists(cand):
                opf_path = cand

        if not opf_path:
            for root, _dirs, files in os.walk(temp_dir):
                for f in files:
                    if f.lower().endswith(".opf"):
                        opf_path = os.path.join(root, f)
                        break
                if opf_path:
                    break

        if not opf_path or not os.path.exists(opf_path):
            return []

        opf_dir = os.path.dirname(opf_path)
        with open(opf_path, "rb") as f:
            opf_soup = BeautifulSoup(f.read(), "xml")

        manifest: dict[str, str] = {}
        for item in opf_soup.find_all("item"):
            item_id = item.get("id")
            href = item.get("href")
            if item_id and href:
                manifest[item_id] = urllib.parse.unquote(href)

        spine = opf_soup.find("spine")
        if not spine:
            return []

        ordered: list[str] = []
        for itemref in spine.find_all("itemref"):
            idref = itemref.get("idref")
            if idref in manifest:
                href = manifest[idref]
                target_path = os.path.normpath(os.path.join(opf_dir, href))
                if os.path.exists(target_path) and target_path not in ordered:
                    ordered.append(target_path)

        return ordered
    except Exception as exc:
        _log_event(f"[epub] Erro ao ler spine do OPF: {exc}")
        return []


def _safe_extract_zip(zf: zipfile.ZipFile, dest_dir: str) -> None:
    """Safely extract zip members, rejecting any Zip Slip path traversal entries."""
    dest_real = os.path.realpath(dest_dir)
    members = zf.infolist()
    for member in members:
        target = os.path.realpath(os.path.join(dest_real, member.filename))
        if target != dest_real and not target.startswith(dest_real + os.sep):
            raise ValueError(f"Caminho inválido no arquivo EPUB (Zip Slip): {member.filename}")
    for member in members:
        zf.extract(member, dest_real)


def translate_epub(
    input_path: str,
    output_path: str,
    translator: BaseTranslator,
    bilingual: bool = False,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    job_store: Optional[JobStore] = None,
    chapter_range: Optional[tuple[int, int]] = None,
    chapter_done_cb: Optional[Callable[[int], None]] = None,
    skip_non_narrative: bool = False,
    book_hash_override: Optional[str] = None,
    original_input_path: Optional[str] = None,
    strip_watermarks: bool = True,
) -> str:
    """Translate an EPUB file while preserving structure, styles, images, and TOC."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    temp_dir = tempfile.mkdtemp(prefix="epub_trans_")

    try:
        with zipfile.ZipFile(input_path, "r") as zf:
            _safe_extract_zip(zf, temp_dir)

        content_files: list[str] = []
        ncx_files: list[str] = []
        opf_files: list[str] = []

        for root, _dirs, files in os.walk(temp_dir):
            for fname in sorted(files):
                fpath = os.path.join(root, fname)
                low = fname.lower()
                if low.endswith((".xhtml", ".html", ".htm")):
                    content_files.append(fpath)
                elif low.endswith(".ncx"):
                    ncx_files.append(fpath)
                elif low.endswith(".opf"):
                    opf_files.append(fpath)

        spine_order = _read_spine_order(temp_dir)
        if spine_order:
            ordered_files: list[str] = []
            seen = set()
            for sf in spine_order:
                if sf in content_files and sf not in seen:
                    ordered_files.append(sf)
                    seen.add(sf)
            for cf in sorted(content_files):
                if cf not in seen:
                    ordered_files.append(cf)
                    seen.add(cf)
            content_files = ordered_files
        else:
            content_files.sort()
        ncx_files.sort()

        if progress_callback:
            progress_callback(0, 100, f"Analisando estrutura ({len(content_files)} capítulos)...")

        opf_hints: dict[str, str] = {}
        toc_map: dict[str, str] = {}
        opf_soup_main = None
        opf_dir_main = ""
        if opf_files:
            try:
                with open(opf_files[0], "rb") as f:
                    opf_soup_main = BeautifulSoup(f.read(), "xml")
                opf_dir_main = os.path.relpath(os.path.dirname(opf_files[0]), temp_dir).replace("\\", "/")
                if opf_dir_main == ".":
                    opf_dir_main = ""
                opf_hints = extract_opf_section_hints(opf_soup_main, opf_dir_main)
            except Exception:
                opf_soup_main = None
        try:
            toc_map = extract_epub_toc_map_from_dir(temp_dir, opf_soup=opf_soup_main, opf_dir=opf_dir_main)
        except Exception:
            toc_map = {}

        lang_code = _target_lang_bcp47(translator.target_lang)
        units: list[Unit] = []
        chapter_records: list[dict] = []
        ncx_records: list[dict] = []

        # 1. Parse all HTML/XHTML chapters upfront into classified units
        for chapter_idx, fpath in enumerate(content_files):
            if cancel_check and cancel_check():
                raise TranslationCancelled("Tradução cancelada pelo usuário.")

            with open(fpath, "rb") as f:
                raw_bytes = f.read()

            is_xhtml = fpath.lower().endswith(".xhtml")
            soup, xml_mode = _parse_markup(raw_bytes, is_xhtml)
            blocks: list[Tag] = [
                tag for tag in soup.find_all(BLOCK_TAGS) if _is_leaf_translatable_block(tag)
            ]

            active_blocks: list[Tag] = []
            tag_maps: list[dict[int, tuple[str, dict]]] = []
            chapter_texts: list[str] = []

            for blk in blocks:
                serialized, tmap = protect_inline_tags(blk)
                if serialized.strip() and _has_alpha(serialized):
                    active_blocks.append(blk)
                    tag_maps.append(tmap)
                    chapter_texts.append(serialized)

            rel_zip = os.path.relpath(fpath, temp_dir).replace("\\", "/")
            info = classify_epub_section(
                rel_path=rel_zip,
                html_sample=raw_bytes[:6144].decode("utf-8", errors="replace"),
                opf_hint=opf_hints.get(rel_zip, ""),
                toc_title=toc_map.get(rel_zip, ""),
                text_block_count=len(chapter_texts),
            )

            units.append(
                Unit(
                    index=chapter_idx,
                    title=info.title,
                    kind="chapter",
                    texts=chapter_texts,
                    section_type=info.section_type,
                    display_label=info.display_label,
                    is_narrative=info.is_narrative,
                )
            )
            chapter_records.append(
                {
                    "fpath": fpath,
                    "soup": soup,
                    "xml_mode": xml_mode,
                    "active_blocks": active_blocks,
                    "tag_maps": tag_maps,
                    "chapter_index": chapter_idx,
                    "title": info.display_label or info.title,
                }
            )

        # 2. Parse NCX Table of Contents labels into a TOC unit
        ncx_texts: list[str] = []
        for fpath in ncx_files:
            if cancel_check and cancel_check():
                raise TranslationCancelled("Tradução cancelada pelo usuário.")

            with open(fpath, "rb") as f:
                raw_bytes = f.read()

            soup = BeautifulSoup(raw_bytes.decode("utf-8", errors="replace"), "xml")
            text_nodes: list[Tag] = []

            for nav_label in soup.find_all("navLabel"):
                txt_tag = nav_label.find("text")
                if txt_tag:
                    val = txt_tag.get_text()
                    if val and _has_alpha(val):
                        text_nodes.append(txt_tag)
                        ncx_texts.append(val)

            ncx_records.append(
                {
                    "fpath": fpath,
                    "soup": soup,
                    "text_nodes": text_nodes,
                }
            )

        toc_unit_idx = len(chapter_records)
        if ncx_texts:
            units.append(
                Unit(
                    index=toc_unit_idx,
                    title="[Sumário]",
                    kind="toc",
                    texts=ncx_texts,
                    section_type="toc",
                    display_label="[Sumário]",
                    is_narrative=False,
                )
            )

        # 3. Translate units in order via chapter_runner and track in job_store
        job_id = None
        if job_store:
            book_hash = book_hash_override or compute_file_hash(input_path)
            job_id = job_store.create_or_resume_job(
                book_hash=book_hash,
                input_path=original_input_path or input_path,
                output_path=output_path,
                engine=translator.engine_name,
                model=translator.model_id,
                src_lang=translator.source_lang,
                tgt_lang=translator.target_lang,
                total_chapters=len(units),
            )

        try:
            translated_units = run_units(
                units=units,
                translator=translator,
                job_store=job_store,
                job_id=job_id,
                chapter_range=chapter_range,
                progress_cb=progress_callback,
                chapter_done_cb=chapter_done_cb,
                cancel_check=cancel_check,
                skip_non_narrative=skip_non_narrative,
            )
            if job_store and job_id:
                job_store.set_job_status(job_id, "done")
        except TranslationCancelled:
            if job_store and job_id:
                job_store.set_job_status(job_id, "cancelled")
            raise
        except Exception:
            if job_store and job_id:
                job_store.set_job_status(job_id, "failed")
            raise

        if progress_callback:
            progress_callback(100, 100, "Aplicando traduções e salvando capítulos...")

        # 4. Write translated chapters back preserving structure & inline tags
        for rec in chapter_records:
            unit_obj = units[rec["chapter_index"]]
            soup = rec["soup"]
            if not is_unit_included(
                unit_obj,
                chapter_range=chapter_range,
                skip_non_narrative=skip_non_narrative,
            ):
                if _ensure_valid_xhtml_structure(soup, is_xml_mode=rec["xml_mode"]):
                    with open(rec["fpath"], "wb") as f:
                        f.write(_serialize_markup(soup, rec["xml_mode"]))
                continue
            translated_slice = translated_units[rec["chapter_index"]]
            for blk, tmap, trans_txt in zip(rec["active_blocks"], rec["tag_maps"], translated_slice):
                if strip_watermarks:
                    trans_txt = strip_pirate_watermarks(trans_txt)
                    if not trans_txt.strip():
                        if (blk.name or "").lower() in {"td", "th"}:
                            blk.clear()
                        else:
                            blk.decompose()
                        continue
                if bilingual:
                    if (blk.name or "").lower() in {"li", "td", "th", "dt", "dd", "caption"}:
                        orig_copy = copy.copy(blk)
                        blk.clear()
                        orig_div = soup.new_tag("div")
                        orig_div["class"] = "orig-text"
                        orig_div["style"] = "opacity:0.65; font-size:0.88em; margin-bottom:0.25em;"
                        for ch in list(orig_copy.contents):
                            orig_div.append(ch)
                        blk.append(orig_div)
                        for node in restore_inline_tags(blk, trans_txt, tmap, soup):
                            blk.append(node)
                    else:
                        _insert_bilingual_original(blk, soup)
                        blk.clear()
                        for node in restore_inline_tags(blk, trans_txt, tmap, soup):
                            blk.append(node)
                else:
                    blk.clear()
                    for node in restore_inline_tags(blk, trans_txt, tmap, soup):
                        blk.append(node)

            _ensure_valid_xhtml_structure(soup, is_xml_mode=rec["xml_mode"])
            html_tag = soup.find("html")
            if html_tag and (html_tag.has_attr("lang") or html_tag.has_attr("xml:lang")):
                if html_tag.has_attr("lang"):
                    html_tag["lang"] = lang_code
                if html_tag.has_attr("xml:lang"):
                    html_tag["xml:lang"] = lang_code

            with open(rec["fpath"], "wb") as f:
                f.write(_serialize_markup(soup, rec["xml_mode"]))

        # 5. Write translated NCX TOC labels (and reconstruct empty <navMap/> from nav.xhtml if needed)
        if (
            ncx_texts
            and len(translated_units) > toc_unit_idx
            and is_unit_included(
                units[toc_unit_idx],
                chapter_range=chapter_range,
                skip_non_narrative=skip_non_narrative,
            )
        ):
            translated_labels = translated_units[toc_unit_idx]
            lbl_pos = 0
            for rec in ncx_records:
                count = len(rec["text_nodes"])
                sub_labels = translated_labels[lbl_pos : lbl_pos + count]
                lbl_pos += count
                for txt_tag, trans_val in zip(rec["text_nodes"], sub_labels):
                    txt_tag.string = trans_val
                with open(rec["fpath"], "wb") as f:
                    f.write(str(rec["soup"]).encode("utf-8"))
        _repair_empty_ncx_from_nav(ncx_records, temp_dir, opf_soup_main, opf_dir_main)

        # 6. Update OPF language metadata
        for fpath in opf_files:
            with open(fpath, "rb") as f:
                raw_bytes = f.read()
            soup = BeautifulSoup(raw_bytes.decode("utf-8", errors="replace"), "xml")
            lang_tag = soup.find("dc:language") or soup.find("language")
            if lang_tag:
                lang_tag.string = lang_code
            with open(fpath, "wb") as f:
                f.write(str(soup).encode("utf-8"))

        # 7. Repackage valid EPUB (mimetype stored uncompressed first)
        if progress_callback:
            total_segments = max(1, sum(len(u.texts) for u in units))
            progress_callback(total_segments, total_segments, "Empacotando arquivo EPUB final...")

        mimetype_path = os.path.join(temp_dir, "mimetype")
        with zipfile.ZipFile(output_path, "w") as zout:
            if os.path.exists(mimetype_path):
                zout.write(mimetype_path, "mimetype", compress_type=zipfile.ZIP_STORED)
            else:
                zout.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)

            for root, _dirs, files in os.walk(temp_dir):
                for fname in sorted(files):
                    full_path = os.path.join(root, fname)
                    rel_path = os.path.relpath(full_path, temp_dir).replace("\\", "/")
                    if rel_path == "mimetype":
                        continue
                    zout.write(full_path, rel_path, compress_type=zipfile.ZIP_DEFLATED)

        return output_path
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
