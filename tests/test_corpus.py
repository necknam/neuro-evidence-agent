import pytest

from neuro_evidence.corpus import quotes, store
from neuro_evidence.corpus.parse import parse_article

XML = """<article article-type="research-article" xml:lang="en"><front><article-meta>
<title-group><article-title>Tau and <italic>sleep</italic> in Alzheimer’s disease<xref ref-type="bibr">1</xref></article-title></title-group>
<pub-date pub-type="collection"><year>2024</year></pub-date>
<pub-date pub-type="epub"><day>3</day><month>2</month><year>2023</year></pub-date>
<abstract><p>Short sleep was associated with higher amyloid burden in older adults without dementia.</p></abstract>
<abstract abstract-type="graphical"><p>This graphical abstract text must never be included in the passages.</p></abstract>
</article-meta></front><body>
<sec><title>2. Results</title><sec><title>Plasma</title>
<p>Plasma p-tau217 levels were higher in the amyloid-positive group<sup><xref ref-type="bibr">7</xref>,<xref ref-type="bibr">9</xref>–<xref ref-type="bibr">11</xref></sup> [<xref ref-type="bibr">12</xref>,<xref ref-type="bibr">13</xref>], and the effect<table-wrap><p>TABLE CELL TEXT THAT SHOULD NOT APPEAR ANYWHERE IN THE PASSAGE</p></table-wrap> remained after adjustment.</p></sec></sec>
<sec><title>Funding</title><p>This work was supported by a grant from a foundation that funds many projects.</p></sec>
</body></article>""".encode()


@pytest.fixture
def db():
    db = store.create(":memory:")
    art = parse_article(XML)
    for i, disease in enumerate(["alzheimer", "parkinson"]):
        store.add_paper(db, pmcid=f"PMC{i}", article=art, disease=disease, topic="t", license="CC BY", xml_sha256="x")
    return db


def test_parse_keeps_sentences_whole():
    a = parse_article(XML)
    assert a.title == "Tau and sleep in Alzheimer’s disease"
    assert (a.year, a.date) == (2023, "2023-02-03")
    assert [p.section for p in a.passages] == ["Abstract", "2. Results > Plasma"]
    assert a.passages[1].text == ("Plasma p-tau217 levels were higher in the amyloid-positive group, "
                                  "and the effect remained after adjustment.")


def test_search_limits_each_paper_and_survives_symbols(db):
    hits = store.search(db, 'plasma "p-tau217" (amyloid) AND *', limit=4, per_paper=1)
    assert sorted(h["pmcid"] for h in hits) == ["PMC0", "PMC1"]
    assert store.search(db, "?? the of") == []


def test_quote_must_be_in_that_paper(db):
    assert quotes.find_quote(db, "PMC0", "plasma p‑tau217 levels  were higher") == 1
    assert quotes.find_quote(db, "PMC0", "Plasma p-tau217 levels were lower in the group") is None
    assert quotes.find_quote(db, "PMC9", "Plasma p-tau217 levels were higher") is None
    assert quotes.find_quote(db, "PMC0", "tau") is None


def test_read_returns_neighbours(db):
    assert [p["position"] for p in store.read(db, "PMC0", 1)] == [0, 1]
