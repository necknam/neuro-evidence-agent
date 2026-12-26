import csv

import pytest
from test_corpus import XML

from neuro_evidence.corpus import build, pmc, store

CFG = """per_disease = 3
candidates_per_topic = 9
since = 2018
licenses = ["CC BY"]
[diseases.alzheimer]
topics = ["one", "two"]
"""


@pytest.fixture
def world(tmp_path, monkeypatch):
    found = {"one": ["PMC1", "PMC2", "PMC3", "PMC4"], "two": ["PMC1", "PMC5"]}
    meta = lambda p: dict(pmcid=p, version=1, license_code=None if p == "PMC2" else "CC BY",
                          is_retracted=p == "PMC3", is_historical_ocr=False)
    monkeypatch.setattr(pmc, "search", lambda term, topic, since, limit: list(found[topic]))
    monkeypatch.setattr(pmc, "metadata", meta)
    monkeypatch.setattr(pmc, "article_xml", lambda m: XML)
    monkeypatch.setattr(build, "MIN_PASSAGES", 1)
    (tmp_path / "c.toml").write_text(CFG)
    return tmp_path


def test_select_then_build(world):
    manifest, xml, db = world / "papers.csv", world / "xml", world / "papers.db"
    build.select(world / "c.toml", manifest, xml, log=lambda _: None)
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    # 라이선스 없음(2), 철회(3), 중복(1)은 빠지고 주제를 번갈아 고른다
    assert [(r["pmcid"], r["topic"]) for r in rows] == [("PMC1", "one"), ("PMC5", "two"), ("PMC4", "one")]
    with pytest.raises(SystemExit):
        build.select(world / "c.toml", manifest, xml)

    build.build(manifest, xml, db, log=lambda _: None)
    assert store.connect(db).execute("SELECT count(*) FROM papers").fetchone()[0] == 3

    (xml / "PMC4.1.xml").write_bytes(XML + b"<!-- changed -->")
    with pytest.raises(SystemExit):
        build.build(manifest, xml, db)
    assert db.exists()  # 실패해도 이전 DB는 그대로
