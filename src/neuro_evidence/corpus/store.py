"""papers.db: 논문과 문단, 키워드 검색."""
import hashlib
import re
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE papers(
  pmcid TEXT PRIMARY KEY, title TEXT NOT NULL, date TEXT, year INTEGER, disease TEXT NOT NULL,
  topic TEXT, article_type TEXT, license TEXT NOT NULL, xml_sha256 TEXT NOT NULL);
CREATE TABLE passages(
  id INTEGER PRIMARY KEY, pmcid TEXT NOT NULL REFERENCES papers(pmcid),
  position INTEGER NOT NULL, section TEXT NOT NULL, text TEXT NOT NULL, UNIQUE(pmcid, position));
CREATE VIRTUAL TABLE passages_fts USING fts5(title, text, tokenize='porter unicode61');
"""
STOP = set("a an and are as at be by did do does for from how in is it of on or that the this to was were what "
           "which who why with can could has have had not between among their its than into".split())


def connect(path: Path | str) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db


def create(path: Path | str) -> sqlite3.Connection:
    db = connect(path)
    db.executescript(SCHEMA)
    return db


def fingerprint(db) -> str:
    """모든 문단의 지문. 실행끼리 같은 자료를 봤는지 확인한다."""
    h = hashlib.sha256()
    for r in db.execute("SELECT pmcid, position, text FROM passages ORDER BY pmcid, position"):
        h.update(f"{r['pmcid']}#{r['position']}\n{r['text']}\n".encode())
    return h.hexdigest()[:16]


def add_paper(db, *, pmcid, article, disease, topic, license, xml_sha256) -> None:
    with db:
        db.execute("INSERT INTO papers VALUES(?,?,?,?,?,?,?,?,?)",
                   (pmcid, article.title, article.date, article.year, disease, topic,
                    article.article_type, license, xml_sha256))
        for i, p in enumerate(article.passages):
            cur = db.execute("INSERT INTO passages(pmcid,position,section,text) VALUES(?,?,?,?)",
                             (pmcid, i, p.section, p.text))
            db.execute("INSERT INTO passages_fts(rowid,title,text) VALUES(?,?,?)",
                       (cur.lastrowid, article.title, p.text))


def _match(query: str) -> str:
    words = [w for w in re.findall(r"\w+", query.lower()) if w not in STOP]
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words))


def search(db, query: str, limit: int = 8, per_paper: int = 2) -> list[dict]:
    """문단을 관련도 순으로. 한 논문이 결과를 채우지 않게 논문마다 per_paper개까지만."""
    match = _match(query)
    if not match:
        return []
    rows = db.execute(
        """SELECT p.pmcid, p.position, p.section, p.text, a.title, a.year, a.article_type
           FROM passages_fts f JOIN passages p ON p.id=f.rowid JOIN papers a USING(pmcid)
           WHERE passages_fts MATCH ? ORDER BY bm25(passages_fts, 2.0, 1.0), p.id LIMIT ?""",
        (match, limit * 20))
    out, seen = [], {}
    for r in rows:
        if seen.get(r["pmcid"], 0) < per_paper:
            seen[r["pmcid"]] = seen.get(r["pmcid"], 0) + 1
            out.append(dict(r))
            if len(out) == limit:
                break
    return out


def read(db, pmcid: str, position: int, around: int = 1) -> list[dict]:
    return [dict(r) for r in db.execute(
        "SELECT pmcid, position, section, text FROM passages WHERE pmcid=? AND position BETWEEN ? AND ? "
        "ORDER BY position", (pmcid, position - around, position + around))]
