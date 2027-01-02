import argparse
import json
import os
import tomllib
from functools import partial
from pathlib import Path

from .agents import closed_book, multi, single
from .corpus import build, quotes, store
from .evaluation import agreement, answers, judge, pairs, searches
from .llm.client import LLM, BadOutput, BudgetExceeded, Ledger
from .tracing.recorder import Recorder

CORPUS = Path("data/corpus")
DB, MANIFEST, XML = CORPUS / "papers.db", CORPUS / "papers.csv", CORPUS / "xml"
RUNS = Path("runs")
LABELS = Path("data/labels")
PAIR_GUIDE, ANSWER_GUIDE = Path("docs/labeling_guideline.md"), Path("docs/answer_guideline.md")
AGENTS = {"A": closed_book.run, "B": single.run, "C": multi.run, "C+": multi.run_plus,
          "C-keep": partial(multi.run_plus, keep_revised=True)}
RERANKED = {"B-rerank": single.run, "C-rerank": multi.run_plus, "C-both": AGENTS["C-keep"]}


def _load_env(path=Path(".env")) -> None:
    if path.exists():
        for line in path.read_text("utf-8-sig").splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.lstrip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _questions(split: str) -> list[dict]:
    lines = Path(f"data/questions/{split}.jsonl").read_text("utf-8").splitlines()
    return [json.loads(x) for x in lines if x.strip()]


def _labels(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines()]


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def evaluate(split: str, model: str) -> None:
    db, d = store.connect(DB), LABELS / f"{split}_all"
    if not (d / "answers.jsonl").exists():  # 채점 대상은 처음 한 번만 정한다
        evidence = Path(f"data/questions/{split}_evidence.jsonl")
        _write(d / "answers.jsonl", answers.items(RUNS, db, split, _labels(evidence), 0))
        _write(d / "pairs.jsonl", pairs.every(RUNS, db, split, answers.PLAN[split][0], 0, "claim"))
    items, claims = _labels(d / "answers.jsonl"), _labels(d / "pairs.jsonl")
    judge.run(items, d / "answers_ai.jsonl", "item_id", ANSWER_GUIDE.read_text("utf-8") + judge.ANSWER_TASK, model,
              judge.answer_prompt, judge.check_answer)
    judge.run(claims, d / "pairs_ai.jsonl", "pair_id", PAIR_GUIDE.read_text("utf-8") + judge.PAIR_TASK, model,
              judge.pair_prompt, judge.check_pair)
    grade = {g["item_id"]: {k: g[k] for k in ("coverage", "contradicts", "overclaims", "withholds")}
             for g in _labels(d / "answers_ai.jsonl")}
    support = {g["pair_id"]: g["support"] for g in _labels(d / "pairs_ai.jsonl")}
    by_run: dict[str, list] = {}
    for c in claims:
        by_run.setdefault(c["run_id"], []).append(support[c["pair_id"]])
    table = answers.per_question(RUNS, split, _questions(split), {x["run_id"]: grade[x["item_id"]] for x in items}, by_run)
    result = {"model": model, "agents": {a: answers.summary(list(t.values())) for a, t in table.items()},
              "differences": {f"{new} - {old}, {m}": answers.difference(table, new, old, m)
                              for new, old, ms in answers.PLAN[split][1] for m in ms}}
    if "A" in result["agents"]:  # A는 인용을 하지 않는다
        result["agents"]["A"].update(quotes_found=None, claims_supported=None)
    text = json.dumps(result, ensure_ascii=False, indent=1)
    (d / "result.json").write_text(text + "\n", "utf-8")
    print(text)


def run_one(agent: str, q: dict, cfg: dict, client, db, runs_dir: Path = RUNS, search=None) -> dict:
    rec = Recorder(runs_dir, agent=agent, question_id=q["question_id"], split=q["split"],
                   question=q["question"], config=cfg,
                   corpus=store.fingerprint(db) if db is not None else None)
    llm = LLM(client, cfg, Ledger(runs_dir / "ledger.jsonl", cfg["price"], cfg["budget"]["max_usd"]), rec)
    try:
        out = RERANKED[agent](llm, db, q["question"], search=search) if search else AGENTS[agent](llm, db, q["question"])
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
    r.add_argument("agent", choices=[*AGENTS, *RERANKED])
    r.add_argument("--split", choices=["dev", "test", "test2"], default="dev")
    r.add_argument("--limit", type=int)
    t = sub.add_parser("pairs", help="채점할 주장과 인용 문장 뽑기")
    t.add_argument("name", help="쌍 이름 앞부분이자 파일 이름. 예: practice")
    t.add_argument("--split", choices=["dev", "test", "test2"], default="dev")
    t.add_argument("--per-agent", type=int, required=True)
    t.add_argument("--seed", type=int, required=True)
    for cmd, text in (("judge", "뽑은 쌍을 Claude CLI로 채점"), ("agree", "사람과 AI 채점 비교")):
        sub.add_parser(cmd, help=text).add_argument("name")
    e = sub.add_parser("evaluate", help="답과 주장 전체를 Claude CLI로 채점하고 방식별로 비교")
    e.add_argument("--split", choices=["dev", "test", "test2"], default="test")
    d = sub.add_parser("searches", help="검색이 질문 주제에서 벗어난 정도")
    d.add_argument("--split", choices=["dev", "test", "test2"], default="dev")
    sub.add_parser("cost", help="지금까지 쓴 비용")
    a = p.parse_args(argv)
    cfg = tomllib.loads(Path("configs/default.toml").read_text("utf-8"))

    judge_model = tomllib.loads(Path("configs/judge.toml").read_text("utf-8"))["model"]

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
    elif a.cmd == "pairs":
        out = LABELS / a.name / "pairs.jsonl"
        if out.exists():
            raise SystemExit(f"{out}가 이미 있습니다. 채점한 쌍이 바뀌지 않게 덮어쓰지 않습니다.")
        rows = pairs.sample(RUNS, store.connect(DB), a.split, a.per_agent, a.seed, a.name)
        ko = {q["question_id"]: q["question_ko"] for q in _questions(a.split)}
        rows = [{**r, "question_ko": ko[r["question_id"]]} for r in rows]
        _write(out, rows)
        blind = json.dumps(pairs.for_labeler(rows), ensure_ascii=False, indent=1)
        (out.parent / "screen.json").write_text(blind + "\n", "utf-8")
        print(f"{len(rows)}쌍: {out}")
    elif a.cmd == "judge":
        human = LABELS / a.name / "human.jsonl"
        if not human.exists():
            raise SystemExit(f"{human}가 없습니다. 사람 채점을 먼저 저장해야 AI 채점을 볼 수 있습니다.")
        judge.run(_labels(LABELS / a.name / "pairs.jsonl"), LABELS / a.name / "ai.jsonl", "pair_id",
                  PAIR_GUIDE.read_text("utf-8") + judge.PAIR_TASK, judge_model, judge.pair_prompt, judge.check_pair)
    elif a.cmd == "evaluate":
        evaluate(a.split, judge_model)
    elif a.cmd == "agree":
        d = LABELS / a.name
        human, ai = ({r["pair_id"]: r["support"] for r in _labels(d / f)} for f in ("human.jsonl", "ai.jsonl"))
        question = {p["pair_id"]: p["question_id"] for p in _labels(d / "pairs.jsonl")}
        print(json.dumps(agreement.compare(human, ai, question), ensure_ascii=False, indent=1))
    elif a.cmd == "searches":
        terms = Path(f"data/questions/{a.split}_terms.json")
        terms = json.loads(terms.read_text("utf-8")) if terms.exists() else {}
        for agent in ("B", "C", "C+"):
            print(agent, searches.drift(RUNS, store.connect(DB), _questions(a.split), a.split, agent, terms))
    elif a.cmd == "run":
        _load_env()
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit(".env에 OPENAI_API_KEY를 넣어 주세요.")
        from openai import OpenAI
        if not DB.exists():
            raise SystemExit("papers.db가 없습니다. 먼저 nea build를 실행해 주세요.")
        db = store.connect(DB)
        client = OpenAI()
        find = None
        if a.agent in RERANKED:
            from .corpus.rerank import Rerank, models
            find = Rerank(db, *models())
        for q in _questions(a.split)[:a.limit]:
            out = run_one(a.agent, q, cfg, client, db, search=find)
            print(q["question_id"], out.get("failed") or out["status"], out["run_id"])
