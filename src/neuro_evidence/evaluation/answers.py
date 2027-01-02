"""답 전체 채점할 것 만들기와 방식별 결과표."""
import json
import random
from pathlib import Path

from .pairs import latest_runs

ALL = ["coverage", "claims_supported"]
# 질문 묶음마다 비교한 방식과, 결과를 보기 전에 정한 비교(새것, 옛것, 지표)
PLAN = {
    "test": (("A", "B", "C", "C+"), (("B", "A", ["coverage"]), ("C", "B", ALL), ("C+", "C", ALL))),
    "test2": (("B", "B-rerank", "C+", "C-keep", "C-rerank", "C-both"),
              (("C-both", "B-rerank", ALL), ("C-keep", "C+", ALL), ("C-rerank", "C+", ALL), ("C-both", "C+", ALL),
               ("B-rerank", "B", ALL), ("C+", "B", ALL)))}
SCORE = {"all": 1.0, "some": 0.5, "none": 0.0}


def items(runs_dir: Path, db, split: str, evidence: list[dict], seed: int) -> list[dict]:
    """방식을 섞어 번호를 붙인다. run_id는 채점 프롬프트에 넣지 않는다."""
    refs: dict[str, list] = {}
    for e in evidence:
        if "quote" in e:
            text = db.execute("SELECT text FROM passages WHERE pmcid=? AND position=?",
                              (e["pmcid"], e["position"])).fetchone()["text"]
            refs.setdefault(e["question_id"], []).append({"quote": e["quote"], "passage": text})
    out = [{"run_id": r["run_id"], "question_id": q, "question": r["question"], "answer": r["output"]["answer"],
            "references": refs.get(q, [])}
           for agent in PLAN[split][0] for q, r in latest_runs(runs_dir, split, agent).items()]
    random.Random(seed).shuffle(out)
    return [{"item_id": f"answer-{n:03d}", **x} for n, x in enumerate(out, 1)]


def _events(runs_dir: Path, run_id: str) -> list[dict]:
    return [json.loads(x) for x in (runs_dir / f"{run_id}.jsonl").read_text("utf-8").splitlines()]


def per_question(runs_dir: Path, split: str, questions: list[dict], graded: dict, supports: dict) -> dict:
    """방식 → 질문 → 값. graded: run_id → 답 채점. supports: run_id → 주장 판정 목록. 실패한 실행은 None.

    비용 한도에 걸려 아예 실행하지 않은 질문은 표에서 뺀다. 실패로 세지 않는다.
    """
    table = {}
    for agent in PLAN[split][0]:
        runs = latest_runs(runs_dir, split, agent)
        table[agent], tried = {}, latest_runs(runs_dir, split, agent, failed=True)
        for q in questions:
            if q["question_id"] not in tried:
                continue
            r = runs.get(q["question_id"])
            if r is None:
                table[agent][q["question_id"]] = None
                continue
            ev, g = _events(runs_dir, r["run_id"]), graded[r["run_id"]]
            claims = r["output"]["claims"]
            table[agent][q["question_id"]] = {
                "answerable": q["answerable"], "type": q["type"], **g, "claims": len(claims),
                "quotes_found": sum(c["quote_position"] is not None for c in claims),
                "supported": sum(s == "supported" for s in supports.get(r["run_id"], [])),
                "seconds": ev[-1]["elapsed_s"], "usd": sum(e.get("usd", 0) for e in ev if e["event"] == "llm")}
    return table


def summary(rows: list[dict | None]) -> dict:
    """실패한 실행은 coverage 0점으로 센다. 실행하지 않은 것과 섞이지 않게 실패 수도 적는다."""
    ok = [r for r in rows if r]
    can, cannot = [r for r in ok if r["answerable"]], [r for r in ok if not r["answerable"]]
    claims = sum(r["claims"] for r in ok)
    ratio = lambda a, b: a / b if b else None  # noqa: E731
    return {"questions": len(rows), "failed": len(rows) - len(ok),
            "coverage": ratio(sum(SCORE[r["coverage"]] for r in can), len(rows) - len(cannot)),
            "contradicts": sum(r["contradicts"] for r in ok), "overclaims": sum(r["overclaims"] for r in ok),
            "withheld_unanswerable": f"{sum(r['withholds'] for r in cannot)}/{len(cannot)}",
            "withheld_answerable": f"{sum(r['withholds'] for r in can)}/{len(can)}",
            "claims": claims, "quotes_found": ratio(sum(r["quotes_found"] for r in ok), claims),
            "claims_supported": ratio(sum(r["supported"] for r in ok), claims),
            "seconds": round(sum(r["seconds"] for r in ok), 1), "usd": round(sum(r["usd"] for r in ok), 4)}


def difference(table: dict, new: str, old: str, metric: str, *, draws: int = 5000, seed: int = 0) -> dict:
    """두 방식 모두 실행한 질문끼리 짝지어 new - old. 질문을 다시 뽑아 95% 구간을 낸다."""
    ids, rng = sorted(table[new].keys() & table[old].keys()), random.Random(seed)

    def value(sampled):
        a, b = (summary([table[x][q] for q in sampled])[metric] for x in (new, old))
        return None if a is None or b is None else a - b

    stats = sorted(v for v in (value(rng.choices(ids, k=len(ids))) for _ in range(draws)) if v is not None)
    return {"diff": value(ids), "ci95": (stats[int(len(stats) * .025)], stats[int(len(stats) * .975)])}
