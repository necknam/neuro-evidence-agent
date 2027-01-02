import json

from neuro_evidence.corpus import store
from neuro_evidence.corpus.parse import Article, Passage
from neuro_evidence.evaluation import pairs


def _run(d, run_id, agent, q, claims, event="final"):
    rows = [{"run_id": run_id, "event": "start", "agent": agent, "split": "dev", "question_id": q, "question": "?"},
            {"run_id": run_id, "event": event, "output": {"claims": claims}}]
    (d / f"{run_id}.jsonl").write_text("\n".join(map(json.dumps, rows)), "utf-8")


def test_span_ignores_letter_shapes_only():
    text = "Before.  Plasma p‐tau217   was “higher” in AD. After."
    a, b = pairs.span(text, 'plasma p-tau217 was "higher" in AD.')
    assert text[a:b] == "Plasma p‐tau217   was “higher” in AD."


def test_sample_uses_latest_run_and_hides_the_run(tmp_path):
    db = store.create(":memory:")
    text = "Sleep was associated with amyloid in older adults."
    store.add_paper(db, pmcid="PMC1", disease="alzheimer", topic="t", license="CC BY", xml_sha256="x",
                    article=Article(title="T", language="en", date="2024", year=2024, article_type="research-article",
                                    passages=[Passage(section="Results", text=text)]))
    found = {"claim": "new", "pmcid": "PMC1", "quote": text, "quote_position": 0}
    for agent in "BC":
        _run(tmp_path, f"20260101T00000{agent}", agent, "dev-001", [{**found, "claim": "old"}])
        _run(tmp_path, f"20260102T00000{agent}", agent, "dev-001",
             [found, {**found, "claim": "missing quote", "quote_position": None}])
    rows = pairs.sample(tmp_path, db, "dev", 1, 7, "practice")
    assert [r["claim"] for r in rows] == ["new", "new"]
    assert not {"run_id", "claim_index", "agent"} & pairs.for_labeler(rows)[0].keys()


def test_failed_latest_run_is_not_replaced_by_an_older_one(tmp_path):
    _run(tmp_path, "20260101T000000", "C", "dev-001", [])
    _run(tmp_path, "20260102T000000", "C", "dev-001", [], event="failed")
    assert pairs.latest_runs(tmp_path, "dev", "C") == {}


def test_failed_counts_but_never_run_is_left_out(tmp_path):
    from neuro_evidence.evaluation import answers
    good = {"answerable": True, "coverage": "all", "contradicts": False, "overclaims": False, "withholds": False,
            "claims": 0, "quotes_found": 0, "supported": 0, "seconds": 1, "usd": 0}
    table = {"new": {"q1": good, "q2": good}, "old": {"q1": None, "q2": good, "q3": None}}  # q3는 new가 실행 안 함
    assert answers.difference(table, "new", "old", "coverage", draws=20)["diff"] == 0.5
    (tmp_path / "2.jsonl").write_text('{"agent": "B", "split": "s", "question_id": "q1"}\n{"event": "llm"}\n'.replace(
        '"split"', '"event": "start", "split"'), "utf-8")
    from neuro_evidence.evaluation.pairs import latest_runs
    assert latest_runs(tmp_path, "s", "B") == {} and "q1" in latest_runs(tmp_path, "s", "B", failed=True)


def test_run_stopped_by_budget_is_not_a_failure(tmp_path):
    from neuro_evidence.evaluation.pairs import latest_runs
    (tmp_path / "2.jsonl").write_text('{"event": "start", "agent": "B", "split": "s", "question_id": "q1"}\n'
                                      '{"event": "failed", "kind": "BudgetExceeded"}\n', "utf-8")
    assert latest_runs(tmp_path, "s", "B", failed=True) == {}
