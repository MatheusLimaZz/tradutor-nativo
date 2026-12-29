"""Semantic section and chapter classification for ebooks (Phase 4: T4.1 & T4.2)."""

from __future__ import annotations

import os
import posixpath
import re
import urllib.parse
import zipfile
from dataclasses import dataclass
from typing import Optional

from bs4 import BeautifulSoup

PRE_TEXTUAL_TYPES = frozenset({"cover", "titlepage", "copyright", "dedication", "toc"})
NARRATIVE_TYPES = frozenset({"prologue", "chapter", "epilogue"})
POST_TEXTUAL_TYPES = frozenset({"appendix", "afterword", "notes", "acknowledgements", "about_author"})

_SECTION_LABELS = {
    "cover": "[Capa]",
    "titlepage": "[Folha de Rosto]",
    "copyright": "[Copyright]",
    "dedication": "[Dedicatória]",
    "toc": "[Sumário]",
    "appendix": "[Apêndice]",
    "afterword": "[Posfácio]",
    "notes": "[Notas]",
    "acknowledgements": "[Agradecimentos]",
    "about_author": "[Sobre o Autor]",
}

_SECTION_ICONS = {
    "cover": "📘",
    "titlepage": "📄",
    "copyright": "©️",
    "dedication": "💌",
    "toc": "📑",
    "appendix": "📎",
    "afterword": "📎",
    "notes": "📝",
    "acknowledgements": "🙏",
    "about_author": "👤",
}

_STATUS_ICONS = {
    "done": "🟢",
    "translating": "🟡",
    "pending": "⚪",
    "queued": "⚪",
    "failed": "🔴",
    "skipped": "⏭",
}

_CHAPTER_NUM_RE = re.compile(
    r"\b(?:chapter|cap[ií]tulo|cap\.?|ch\.?)\s+"
    r"("
    r"\d+"
    r"|(?=[IVXLCDM]+\b)M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
    r"|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty"
    r"|um|dois|tr[eê]s|quatro|cinco|seis|sete|oito|nove|dez"
    r")\b(?:\s*[:\-—–.]\s*(.+))?",
    re.IGNORECASE,
)


@dataclass
class SectionInfo:
    section_type: str
    is_narrative: bool
    chapter_number: Optional[str]
    title: str
    display_label: str
    icon: str


def _norm_zip_path(base_dir: str, href: str) -> str:
    clean_href = urllib.parse.unquote((href or "").split("#")[0]).replace("\\", "/").strip()
    if not clean_href:
        return ""
    joined = posixpath.join(base_dir, clean_href) if base_dir else clean_href
    return posixpath.normpath(joined).lstrip("./")


def section_icon(section_type: str, status: str = "") -> str:
    """Return a readable icon combining semantic role and optional job status."""
    st_icon = _STATUS_ICONS.get(status, "")
    role_icon = _SECTION_ICONS.get(section_type or "", "")
    if role_icon:
        if status in ("translating", "failed"):
            return f"{st_icon} {role_icon}"
        if status == "skipped":
            return f"⏭ {role_icon}"
        return role_icon
    return st_icon or "⚪"


def extract_chapter_number(title: str) -> Optional[str]:
    """Extract chapter number (digits, Roman numeral, or word) from a heading or title."""
    m = _CHAPTER_NUM_RE.search((title or "").strip())
    if not m:
        return None
    val = (m.group(1) or "").strip()
    return val or None


def extract_opf_section_hints(opf_soup: BeautifulSoup, opf_dir: str = "") -> dict[str, str]:
    """Read OPF <guide> references and <manifest> properties into a rel_path -> section_type map."""
    hints: dict[str, str] = {}
    opf_posix_dir = (opf_dir or "").replace("\\", "/").strip("/")

    guide_map = {
        "cover": "cover",
        "title-page": "titlepage",
        "titlepage": "titlepage",
        "copyright-page": "copyright",
        "copyright": "copyright",
        "dedication": "dedication",
        "toc": "toc",
        "contents": "toc",
        "loi": "toc",
        "lot": "toc",
        "acknowledgements": "acknowledgements",
        "acknowledgments": "acknowledgements",
        "notes": "notes",
        "endnotes": "notes",
        "appendix": "appendix",
        "afterword": "afterword",
        "prologue": "prologue",
        "epilogue": "epilogue",
        "text": "chapter",
        "bodymatter": "chapter",
    }

    for item in opf_soup.find_all("item"):
        href = item.get("href")
        props = (item.get("properties") or "").lower().split()
        if not href:
            continue
        norm = _norm_zip_path(opf_posix_dir, href)
        if not norm:
            continue
        if "nav" in props:
            hints[norm] = "toc"
        elif "cover-image" in props:
            hints[norm] = "cover"

    guide = opf_soup.find("guide")
    if guide:
        for ref in guide.find_all("reference"):
            rtype = (ref.get("type") or "").strip().lower()
            href = ref.get("href")
            if not href:
                continue
            norm = _norm_zip_path(opf_posix_dir, href)
            if norm and rtype in guide_map:
                hints[norm] = guide_map[rtype]

    return hints


def _parse_ncx_toc(raw_bytes: bytes, ncx_dir: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    try:
        soup = BeautifulSoup(raw_bytes.decode("utf-8", errors="replace"), "xml")
        for np in soup.find_all("navPoint"):
            content = np.find("content")
            nav_lbl = np.find("navLabel")
            txt_tag = nav_lbl.find("text") if nav_lbl else None
            if not content or not content.get("src") or not txt_tag:
                continue
            norm = _norm_zip_path(ncx_dir, content["src"])
            label = txt_tag.get_text(" ", strip=True)
            if norm and label and norm not in mapping:
                mapping[norm] = label
    except Exception:
        pass
    return mapping


def _parse_nav_toc(raw_bytes: bytes, nav_dir: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    try:
        soup = BeautifulSoup(raw_bytes.decode("utf-8", errors="replace"), "html.parser")
        nav = None
        for candidate in soup.find_all("nav"):
            etype = (candidate.get("epub:type") or candidate.get("type") or candidate.get("role") or "").lower()
            if "toc" in etype or "doc-toc" in etype:
                nav = candidate
                break
        if nav is None:
            nav = soup.find("nav")
        scope = nav if nav else soup
        for a in scope.find_all("a", href=True):
            norm = _norm_zip_path(nav_dir, a["href"])
            label = a.get_text(" ", strip=True)
            if norm and label and norm not in mapping:
                mapping[norm] = label
    except Exception:
        pass
    return mapping


def extract_epub_toc_map_from_zip(
    zf: zipfile.ZipFile,
    opf_soup: Optional[BeautifulSoup] = None,
    opf_dir: str = "",
) -> dict[str, str]:
    """Build rel_path -> TOC label mapping directly from an open EPUB ZipFile."""
    mapping: dict[str, str] = {}
    namelist = zf.namelist()
    if opf_soup is not None:
        opf_posix = (opf_dir or "").replace("\\", "/").strip("/")
        for item in opf_soup.find_all("item"):
            href = item.get("href") or ""
            props = (item.get("properties") or "").lower().split()
            norm = _norm_zip_path(opf_posix, href)
            if norm in namelist and "nav" in props:
                for k, v in _parse_nav_toc(zf.read(norm), posixpath.dirname(norm)).items():
                    mapping.setdefault(k, v)
    for name in sorted(namelist):
        if name.lower().endswith(".ncx"):
            for k, v in _parse_ncx_toc(zf.read(name), posixpath.dirname(name)).items():
                mapping.setdefault(k, v)
    return mapping


def extract_epub_toc_map_from_dir(
    temp_dir: str,
    opf_soup: Optional[BeautifulSoup] = None,
    opf_dir: str = "",
) -> dict[str, str]:
    """Build rel_path -> TOC label mapping from an extracted EPUB temp directory."""
    mapping: dict[str, str] = {}
    if opf_soup is not None:
        opf_posix = (opf_dir or "").replace("\\", "/").strip("/")
        for item in opf_soup.find_all("item"):
            href = item.get("href") or ""
            props = (item.get("properties") or "").lower().split()
            norm = _norm_zip_path(opf_posix, href)
            full = os.path.join(temp_dir, norm.replace("/", os.sep)) if norm else ""
            if norm and "nav" in props and os.path.isfile(full):
                with open(full, "rb") as f:
                    for k, v in _parse_nav_toc(f.read(), posixpath.dirname(norm)).items():
                        mapping.setdefault(k, v)
    for root, _dirs, files in os.walk(temp_dir):
        for fname in sorted(files):
            if fname.lower().endswith(".ncx"):
                full = os.path.join(root, fname)
                rel = os.path.relpath(full, temp_dir).replace("\\", "/")
                with open(full, "rb") as f:
                    for k, v in _parse_ncx_toc(f.read(), posixpath.dirname(rel)).items():
                        mapping.setdefault(k, v)
    return mapping


def _clean_heading_title(html_sample: str, fallback_name: str, toc_title: str = "") -> str:
    heading_title = ""
    head_title = ""
    try:
        soup = BeautifulSoup(html_sample or "", "html.parser")
        h = soup.find(["h1", "h2", "h3"])
        if h:
            heading_title = re.sub(r"\s+", " ", h.get_text(" ", strip=True)).strip()
        t = soup.find("title")
        if t:
            head_title = re.sub(r"\s+", " ", t.get_text(" ", strip=True)).strip()
    except Exception:
        pass
    if toc_title and heading_title:
        toc_num = extract_chapter_number(toc_title)
        head_num = extract_chapter_number(heading_title)
        if toc_num and not head_num:
            return toc_title
        if toc_num == head_num and len(toc_title) > len(heading_title):
            return toc_title
        return heading_title
    return heading_title or toc_title or head_title or fallback_name


def _format_display_label(
    section_type: str,
    title: str,
    chapter_number: Optional[str],
) -> str:
    if section_type in _SECTION_LABELS:
        base = _SECTION_LABELS[section_type]
        if section_type == "appendix" and title and title.lower() not in ("appendix", "apêndice", "apendice"):
            return f"{base} — {title}"
        return base

    if section_type == "prologue":
        m = re.match(r"^(?:prologue|pr[oó]logo)\s*(?:[:\-—–.]\s*(.+))?$", title, re.IGNORECASE)
        if m and m.group(1):
            return f"Prólogo — {m.group(1).strip()}"
        return "Prólogo" if not title else f"Prólogo ({title})" if "prolog" not in title.lower() else title

    if section_type == "epilogue":
        m = re.match(r"^(?:epilogue|ep[ií]logo)\s*(?:[:\-—–.]\s*(.+))?$", title, re.IGNORECASE)
        if m and m.group(1):
            return f"Epílogo — {m.group(1).strip()}"
        return "Epílogo" if not title else f"Epílogo ({title})" if "epilog" not in title.lower() else title

    if chapter_number:
        m = _CHAPTER_NUM_RE.search(title)
        sub = (m.group(2) or "").strip() if m else ""
        return f"Cap. {chapter_number} — {sub}" if sub else f"Cap. {chapter_number}"

    return title


def classify_epub_section(
    rel_path: str,
    html_sample: str,
    opf_hint: str = "",
    toc_title: str = "",
    text_block_count: Optional[int] = None,
) -> SectionInfo:
    """Classify an EPUB spine document by combining OPF hints, TOC, filename, and content."""
    stem = os.path.splitext(os.path.basename(rel_path or ""))[0]
    fname_low = os.path.basename(rel_path or "").lower()
    title = _clean_heading_title(html_sample, stem, toc_title=toc_title)
    title_low = title.lower()
    sample_low = (html_sample or "")[:3000].lower()

    chapter_number = extract_chapter_number(title) or extract_chapter_number(toc_title)

    sec_type = ""

    # 1. Explicit structural OPF hints for cover/toc always win when they match real metadata
    if opf_hint in ("cover", "toc"):
        sec_type = opf_hint
    # 2. Explicit numbered chapter (protect e.g. "Chapter 12: Under Cover" from filename heuristics)
    elif chapter_number:
        sec_type = "chapter"
    # 3. Other OPF hints
    elif opf_hint in (PRE_TEXTUAL_TYPES | NARRATIVE_TYPES | POST_TEXTUAL_TYPES):
        sec_type = opf_hint
    else:
        # 4. Filename patterns
        if re.search(r"(^|[-_/])(cover|capa)([-_.]|$)", fname_low):
            sec_type = "cover"
        elif re.search(r"(^|[-_/])(title_?page|folha_?rosto|halftitle)([-_.]|$)", fname_low):
            sec_type = "titlepage"
        elif re.search(r"(^|[-_/])(copyright|colophon|imprint|credits|ficha)([-_.]|$)", fname_low):
            sec_type = "copyright"
        elif re.search(r"(^|[-_/])(dedication|dedicatoria)([-_.]|$)", fname_low):
            sec_type = "dedication"
        elif re.search(r"(^|[-_/])(toc|nav|contents|sumario|indice)([-_.]|$)", fname_low):
            sec_type = "toc"
        elif re.search(r"(^|[-_/])(prologue|prologo)([-_.]|$)", fname_low):
            sec_type = "prologue"
        elif re.search(r"(^|[-_/])(epilogue|epilogo)([-_.]|$)", fname_low):
            sec_type = "epilogue"
        elif re.search(r"(^|[-_/])(appendix|apendice)([-_.]|$)", fname_low):
            sec_type = "appendix"
        elif re.search(r"(^|[-_/])(afterword|posfacio)([-_.]|$)", fname_low):
            sec_type = "afterword"
        elif re.search(r"(^|[-_/])(endnotes|notes|notas|footnotes)([-_.]|$)", fname_low):
            sec_type = "notes"
        elif re.search(r"(^|[-_/])(acknowledg\w*|agradecimentos?)([-_.]|$)", fname_low):
            sec_type = "acknowledgements"
        elif re.search(r"(^|[-_/])(about[_-]?the[_-]?author|about[_-]?author|sobre[_-]?o[_-]?autor|biography)([-_.]|$)", fname_low):
            sec_type = "about_author"
        # 5. Title / heading keywords
        elif title_low in ("cover", "capa", "cover page"):
            sec_type = "cover"
        elif re.match(r"^(?:title\s*page|folha\s*de\s*rosto|half\s*title)\b", title_low):
            sec_type = "titlepage"
        elif re.match(r"^(?:copyright|ficha\s*catalogr[aá]fica|colophon)\b", title_low):
            sec_type = "copyright"
        elif re.match(r"^(?:dedication|dedicat[oó]ria)\b", title_low):
            sec_type = "dedication"
        elif re.match(r"^(?:table\s+of\s+contents|contents|sum[aá]rio|[ií]ndice)\b", title_low):
            sec_type = "toc"
        elif re.match(r"^(?:prologue|pr[oó]logo)\b", title_low):
            sec_type = "prologue"
        elif re.match(r"^(?:epilogue|ep[ií]logo)\b", title_low):
            sec_type = "epilogue"
        elif re.match(r"^(?:appendix|ap[eê]ndice)\b", title_low):
            sec_type = "appendix"
        elif re.match(r"^(?:afterword|posf[aá]cio)\b", title_low):
            sec_type = "afterword"
        elif re.match(r"^(?:notes|endnotes|notas)\b", title_low):
            sec_type = "notes"
        elif re.match(r"^(?:acknowledg\w*|agradecimentos)\b", title_low):
            sec_type = "acknowledgements"
        elif re.match(r"^(?:about\s+the\s+author|sobre\s+o\s+autor)\b", title_low):
            sec_type = "about_author"
        # 6. Early body indicators
        elif ("all rights reserved" in sample_low or "copyright ©" in sample_low or "isbn" in sample_low) and len(sample_low) < 2800:
            sec_type = "copyright"
        elif 'epub:type="toc"' in sample_low or "table of contents" in sample_low[:800]:
            sec_type = "toc"
        elif text_block_count == 0 and ("<svg" in sample_low or "<img" in sample_low):
            sec_type = "cover"
        else:
            sec_type = "chapter"

    is_narrative = sec_type in NARRATIVE_TYPES
    display_label = _format_display_label(sec_type, title, chapter_number)
    return SectionInfo(
        section_type=sec_type,
        is_narrative=is_narrative,
        chapter_number=chapter_number,
        title=title,
        display_label=display_label,
        icon=section_icon(sec_type),
    )
