"""실행 기록에서 사람이 채점할 "주장 + 인용 문장" 쌍을 뽑는다."""
import json
import random
from collections import Counter
from pathlib import Path

from ..corpus.quotes import normalize


def latest_runs(runs_dir: Path, split: str, agent: str, *, failed: bool = False) -> dict[str, dict]:
    """질문마다 가장 최근 실행. 그 실행이 실패했으면 이전 성공으로 되돌아가지 않고 뺀다(failed면 남긴다).
    비용 한도로 끊긴 실행은 방식의 실패가 아니므로 실행하지 않은 것으로 본다."""
    out = {}
    for path in sorted(runs_dir.glob("2*.jsonl")):
        events = [json.loads(x) for x in path.read_text("utf-8").splitlines()]
        head, last = events[0], events[-1]
        if last.get("kind") == "BudgetExceeded":
            continue
        if head["agent"] == agent and head["split"] == split:
            out[head["question_id"]] = {**head, "output": last["output"] if last["event"] == "final" else None}
    return {q: r for q, r in out.items() if failed or r["output"]}


def span(text: str, quote: str) -> tuple[int, int]:
    """원문에서 인용 문장의 시작과 끝. 글자 모양 차이는 find_quote와 같게 무시한다."""
    needle, chars, where = normalize(quote), [], []
    for i, c in enumerate(text):
        for n in normalize(c) or (" " if c.isspace() else ""):
            if n != " " or (chars and chars[-1] != " "):
                chars.append(n)
                where.append(i)
    start = "".join(chars).find(needle)
    if start < 0:
        raise ValueError(f"인용 문장의 위치를 찾지 못했습니다: {quote[:60]}")
    return where[start], where[start + len(needle) - 1] + 1


def found_claims(runs_dir: Path, split: str, agent: str) -> list[dict]:
    return [{"run_id": r["run_id"], "question_id": q, "question": r["question"], "claim_index": i, **c}
            for q, r in latest_runs(runs_dir, split, agent).items()
            for i, c in enumerate(r["output"]["claims"]) if c["quote_position"] is not None]


def sample(runs_dir: Path, db, split: str, per_agent: int, seed: int, prefix: str) -> list[dict]:
    """방식마다 per_agent쌍. 질문이 고르게 들어가고, 같은 문장은 다른 문장이 없을 때만 다시 뽑는다."""
    rng, out = random.Random(seed), []
    for agent in ("B", "C"):
        pool = found_claims(runs_dir, split, agent)
        if len(pool) < per_agent:
            raise SystemExit(f"{agent}에서 원문이 확인된 쌍이 {len(pool)}개라 {per_agent}개를 뽑을 수 없습니다.")
        rng.shuffle(pool)
        per_question, used = Counter(), Counter()
        for _ in range(per_agent):
            c = min(pool, key=lambda c: (used[c["pmcid"], c["quote"]], per_question[c["question_id"]]))
            pool.remove(c)
            per_question[c["question_id"]] += 1
            used[c["pmcid"], c["quote"]] += 1
            out.append(c)
    rng.shuffle(out)
    return build(out, db, prefix)


def every(runs_dir: Path, db, split: str, agents, seed: int, prefix: str) -> list[dict]:
    """방식마다 원문이 확인된 주장 전부. AI만 채점한다."""
    out = [c for agent in agents for c in found_claims(runs_dir, split, agent)]
    random.Random(seed).shuffle(out)
    return build(out, db, prefix)


def build(claims: list[dict], db, prefix: str) -> list[dict]:
    pairs = []
    for n, c in enumerate(claims, 1):
        p = db.execute("SELECT section, text, title, year, article_type FROM passages JOIN papers USING(pmcid) "
                       "WHERE pmcid=? AND position=?", (c["pmcid"], c["quote_position"])).fetchone()
        start, end = span(p["text"], c["quote"])
        pairs.append({"pair_id": f"{prefix}-{n:03d}", "run_id": c["run_id"], "claim_index": c["claim_index"],
                      "question_id": c["question_id"], "question": c["question"], "claim": c["claim"],
                      "pmcid": c["pmcid"], "quote": c["quote"], "quote_context": p["text"],
                      "quote_span": [start, end], "section": p["section"], "title": p["title"],
                      "year": p["year"], "article_type": p["article_type"]})
    return pairs


def for_labeler(pairs: list[dict]) -> list[dict]:
    """채점 화면에 줄 내용. 어느 실행인지 알 수 있는 값은 뺀다."""
    return [{k: v for k, v in p.items() if k not in ("run_id", "claim_index")} for p in pairs]
