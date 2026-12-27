"""검색이 질문에서 벗어났는지 센다. 답할 수 없는 질문은 뺀다."""
import json
import re
from pathlib import Path

from .pairs import latest_runs


def drift(runs_dir: Path, db, questions: list[dict], split: str, agent: str, terms: dict[str, str]) -> dict:
    """no_term: 질문의 핵심어(terms, 정규식)가 없는 검색 수. other_disease: 다른 질환 논문에서 온 문단 수."""
    disease = {r["pmcid"]: r["disease"] for r in db.execute("SELECT pmcid, disease FROM papers")}
    runs = latest_runs(runs_dir, split, agent)
    n = {"questions": 0, "searches": 0, "no_term": 0 if terms else None, "passages": 0, "other_disease": 0}
    for q in questions:
        if not q["answerable"] or q["question_id"] not in runs:
            continue
        n["questions"] += 1
        path = runs_dir / f"{runs[q['question_id']]['run_id']}.jsonl"
        for e in map(json.loads, path.read_text("utf-8").splitlines()):
            if e["event"] != "tool" or "query" not in e["args"]:
                continue
            n["searches"] += 1
            if terms:
                n["no_term"] += not re.search(terms[q["question_id"]], e["args"]["query"], re.I)
            n["passages"] += len(e["results"])
            n["other_disease"] += sum(disease[r.split("#")[0]] != q["disease"] for r in e["results"])
    return n
