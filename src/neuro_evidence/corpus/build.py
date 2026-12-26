"""1) select: 논문을 골라 papers.csv에 고정  2) build: papers.csv대로 papers.db를 만든다."""
import csv
import hashlib
import tomllib
from pathlib import Path

from . import pmc, store
from .parse import parse_article

FIELDS = ["pmcid", "version", "disease", "topic", "date", "license", "xml_sha256", "title"]
TITLE_TERM = {"alzheimer": "alzheimer*", "parkinson": "parkinson*",
              "depression": "depressi*", "schizophrenia": "schizophreni*"}
MIN_PASSAGES = 10


def _check(pmcid: str, cfg: dict, raw_dir: Path):
    """쓸 수 있는 논문이면 (meta, article, sha), 아니면 None."""
    meta = pmc.metadata(pmcid)
    if not meta or meta["license_code"] not in cfg["licenses"] or meta["is_retracted"] or meta["is_historical_ocr"]:
        return None
    xml = _xml(meta, raw_dir)
    art = parse_article(xml)
    if art.language != "en" or not art.year or art.year < cfg["since"] or len(art.passages) < MIN_PASSAGES:
        return None
    return meta, art, hashlib.sha256(xml).hexdigest()


def _xml(meta: dict, raw_dir: Path) -> bytes:
    f = raw_dir / f"{meta['pmcid']}.{meta['version']}.xml"
    if not f.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        f.write_bytes(pmc.article_xml(meta))
    return f.read_bytes()


def select(config: Path, manifest: Path, raw_dir: Path, log=print) -> None:
    if manifest.exists():
        raise SystemExit(f"{manifest}가 이미 있습니다. 논문 목록은 고정이라 덮어쓰지 않습니다.")
    cfg = tomllib.loads(config.read_text("utf-8"))
    rows, used = [], set()
    for disease, d in cfg["diseases"].items():
        queues = {t: pmc.search(TITLE_TERM[disease], t, cfg["since"], cfg["candidates_per_topic"])
                  for t in d["topics"]}
        picked = 0
        while picked < cfg["per_disease"] and any(queues.values()):
            for topic, q in queues.items():
                while q and picked < cfg["per_disease"]:
                    pmcid = q.pop(0)
                    if pmcid in used:
                        continue
                    used.add(pmcid)
                    ok = _check(pmcid, cfg, raw_dir)
                    if ok:
                        meta, art, sha = ok
                        rows.append(dict(pmcid=pmcid, version=meta["version"], disease=disease, topic=topic,
                                         date=art.date, license=meta["license_code"], xml_sha256=sha, title=art.title))
                        picked += 1
                        break
        log(f"{disease}: {picked}편")
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def build(manifest: Path, raw_dir: Path, db_path: Path, log=print) -> None:
    tmp = db_path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = store.create(tmp)
    with manifest.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        xml = _xml({"pmcid": r["pmcid"], "version": r["version"]}, raw_dir)
        if hashlib.sha256(xml).hexdigest() != r["xml_sha256"]:
            raise SystemExit(f"{r['pmcid']}: 원문이 papers.csv를 만들 때와 다릅니다.")
        store.add_paper(db, pmcid=r["pmcid"], article=parse_article(xml), disease=r["disease"],
                        topic=r["topic"], license=r["license"], xml_sha256=r["xml_sha256"])
    n = db.execute("SELECT count(*) FROM passages").fetchone()[0]
    mark = store.fingerprint(db)
    db.close()
    tmp.replace(db_path)
    log(f"논문 {len(rows)}편, 문단 {n}개, 지문 {mark} → {db_path}")
