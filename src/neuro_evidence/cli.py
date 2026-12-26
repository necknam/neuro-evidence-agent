import argparse
import json
import os
import tomllib
from pathlib import Path

from .agents import closed_book, multi, single
from .corpus import build, quotes, store
from .llm.client import LLM, BadOutput, BudgetExceeded, Ledger
from .tracing.recorder import Recorder

CORPUS = Path("data/corpus")
DB, MANIFEST, XML = CORPUS / "papers.db", CORPUS / "papers.csv", CORPUS / "xml"
RUNS = Path("runs")
AGENTS = {"A": closed_book.run, "B": single.run, "C": multi.run}


def _load_env(path=Path(".env")) -> None:
    if path.exists():
        for line in path.read_text("utf-8-sig").splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.lstrip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _questions(split: str) -> list[dict]:
    lines = Path(f"data/questions/{split}.jsonl").read_text("utf-8").splitlines()
    return [json.loads(x) for x in lines if x.strip()]


def run_one(agent: str, q: dict, cfg: dict, client, db, runs_dir: Path = RUNS) -> dict:
    rec = Recorder(runs_dir, agent=agent, question_id=q["question_id"], split=q["split"],
                   question=q["question"], config=cfg,
                   corpus=store.fingerprint(db) if db is not None else None)
    llm = LLM(client, cfg, Ledger(runs_dir / "ledger.jsonl", cfg["price"], cfg["budget"]["max_usd"]), rec)
    try:
        out = AGENTS[agent](llm, db, q["question"])
    except (BadOutput, BudgetExceeded) as e:
        rec.log("failed", kind=type(e).__name__, message=str(e), tokens=llm.tokens)
        if isinstance(e, BudgetExceeded):
            raise
        return {"run_id": rec.run_id, "failed": str(e)}
    for c in out["claims"]:
        c["quote_position"] = (quotes.find_quote(db, c["pmcid"], c["quote"])
                               if db is not None and c["pmcid"] and c["quote"] else None)
    rec.log("final", output=out, tokens=llm.tokens)
    return {"run_id": rec.run_id, **out}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="nea")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select", help="논문을 골라 papers.csv에 고정(한 번만)")
    sub.add_parser("build", help="papers.csv로 papers.db 만들기")
    s = sub.add_parser("search", help="문단 검색")
    s.add_argument("query")
    r = sub.add_parser("run", help="질문 묶음 실행")
    r.add_argument("agent", choices=AGENTS)
    r.add_argument("--split", choices=["dev", "test"], default="dev")
    r.add_argument("--limit", type=int)
    sub.add_parser("cost", help="지금까지 쓴 비용")
    a = p.parse_args(argv)
    cfg = tomllib.loads(Path("configs/default.toml").read_text("utf-8"))

    if a.cmd == "select":
        build.select(Path("configs/corpus.toml"), MANIFEST, XML)
    elif a.cmd == "build":
        build.build(MANIFEST, XML, DB)
    elif a.cmd == "search":
        for h in store.search(store.connect(DB), a.query):
            print(f"[{h['pmcid']}#{h['position']}] {h['year']} {h['title']}\n  {h['section']}: {h['text'][:200]}\n")
    elif a.cmd == "cost":
        spent = Ledger(RUNS / "ledger.jsonl", cfg["price"], 0).spent()
        print(f"${spent:.4f} / 한도 ${cfg['budget']['max_usd']:.2f}")
    elif a.cmd == "run":
        _load_env()
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit(".env에 OPENAI_API_KEY를 넣어 주세요.")
        from openai import OpenAI
        if not DB.exists():
            raise SystemExit("papers.db가 없습니다. 먼저 nea build를 실행해 주세요.")
        db = store.connect(DB)
        client = OpenAI()
        for q in _questions(a.split)[:a.limit]:
            out = run_one(a.agent, q, cfg, client, db)
            print(q["question_id"], out.get("failed") or out["status"], out["run_id"])
