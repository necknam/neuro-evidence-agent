"""PMC JATS XML을 논문 정보와 문단으로 나눈다."""
import copy
import re
from dataclasses import dataclass, field

from lxml import etree

# 문단 안에 섞이면 근거 문장을 깨는 요소
_DROP = ("table-wrap", "fig", "fig-group", "disp-formula", "supplementary-material", "fn", "boxed-text")
_SKIP_SECTIONS = re.compile(
    r"^(references?|acknowledge?ments?|funding|conflicts? of interest|competing interests?|"
    r"author contributions?|data availability.*|supplementary.*|abbreviations?|ethics.*)$", re.I)
MIN_CHARS = 60


@dataclass
class Passage:
    section: str
    text: str


@dataclass
class Article:
    title: str
    article_type: str
    language: str
    year: int | None
    date: str
    passages: list[Passage] = field(default_factory=list)


def _drop(el):
    """요소만 지우고 뒤따르는 글(tail)은 남긴다."""
    parent, prev, tail = el.getparent(), el.getprevious(), el.tail or ""
    if prev is not None:
        prev.tail = (prev.tail or "") + tail
    else:
        parent.text = (parent.text or "") + tail
    parent.remove(el)


def _clean(text: str) -> str:
    text = re.sub(r"[\[(](?:\s|[,;–—-])*[\])]", "", text)  # 인용 번호를 뺀 빈 괄호
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s+([,.;:)])", r"\1", text).strip()


def _paragraph(p) -> str:
    p = copy.deepcopy(p)
    p.tail = None
    for tag in _DROP:
        for el in list(p.iter(tag)):
            if el is not p:
                _drop(el)
    cites = [x for x in p.iter("xref") if x.get("ref-type") == "bibr"]
    for x in cites:  # 인용 번호 사이의 쉼표와 붙임표는 번호와 함께 지운다
        if x.getnext() in cites and not re.search(r"[^\s,;–—-]", x.tail or ""):
            x.tail = ""
    for x in cites:
        _drop(x)
    return _clean("".join(p.itertext()))


def _inside(el, tags) -> bool:
    return any(a.tag in tags for a in el.iterancestors())


def _date(root) -> tuple[int | None, str]:
    found = []
    for d in root.iterfind(".//article-meta/pub-date"):
        year = (d.findtext("year") or "").strip()
        if year.isdigit():
            parts = [(d.findtext(t) or "").strip() for t in ("month", "day")]
            iso = year + "".join(f"-{int(x):02d}" for x in parts if x.isdigit())
            found.append((d.get("pub-type") or d.get("date-type") or "", iso))
    if not found:
        return None, ""
    iso = next((i for kind, i in found if kind in ("epub", "pub")), found[0][1])
    return int(iso[:4]), iso


def parse_article(xml: bytes) -> Article:
    parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, huge_tree=False)
    root = etree.fromstring(xml, parser)
    title_el = root.find(".//article-meta/title-group/article-title")
    year, date = _date(root)
    art = Article(
        title=_paragraph(title_el) if title_el is not None else "",
        article_type=root.get("article-type", ""),
        language=root.get("{http://www.w3.org/XML/1998/namespace}lang", "en"),
        year=year, date=date)

    for abstract in root.iterfind(".//article-meta/abstract"):
        if abstract.get("abstract-type") in (None, "", "structured"):
            for p in abstract.iter("p"):
                _add(art, "Abstract", p)
    body = root.find("body")
    if body is not None:
        for p in body.iter("p"):
            if _inside(p, _DROP) or _inside(p, ("p",)):
                continue
            titles = [_clean("".join(s.find("title").itertext())) for s in p.iterancestors("sec")
                      if s.find("title") is not None]
            if any(_SKIP_SECTIONS.match(re.sub(r"^[\d.\s]+", "", t)) for t in titles):
                continue
            _add(art, " > ".join(reversed(titles)) or "Body", p)
    return art


def _add(art: Article, section: str, p) -> None:
    text = _paragraph(p)
    if len(text) >= MIN_CHARS:
        art.passages.append(Passage(section, text))
