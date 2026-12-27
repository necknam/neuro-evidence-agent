import json

import pytest

from neuro_evidence.evaluation import agreement, answers, judge

PAIR = {"title": "T", "year": 2024, "article_type": "review-article", "claim": "c", "quote": "q", "quote_context": "x q y"}
GOOD = {"reason": "r", "support": "partial", "causal_overclaim": False, "species_overreach": False}


def test_retries_a_bad_format_once_and_resumes(tmp_path):
    calls = []

    def ask(system, text, model, cwd):
        calls.append(text)
        if len(calls) == 1:
            raise ValueError
        return GOOD, ["m"]

    out = tmp_path / "ai.jsonl"
    judge.run([{**PAIR, "pair_id": "p-1"}], out, "pair_id", "guide", "m", judge.pair_prompt, judge.check_pair, ask)
    judge.run([{**PAIR, "pair_id": "p-1"}, {**PAIR, "pair_id": "p-2"}], out, "pair_id", "guide", "m", judge.pair_prompt, judge.check_pair, ask)
    assert [json.loads(x)["pair_id"] for x in out.read_text("utf-8").splitlines()] == ["p-1", "p-2"]
    assert len(calls) == 3


def test_overclaim_cannot_be_supported():
    with pytest.raises(ValueError):
        judge.check_pair(PAIR, {**GOOD, "support": "supported", "causal_overclaim": True})


def test_agreement_leaves_out_cannot_judge():
    human = {"1": "supported", "2": "supported", "3": "partial", "4": "partial", "5": "cannot_judge"}
    ai = {"1": "supported", "2": "partial", "3": "partial", "4": "partial", "5": "partial"}
    r = agreement.compare(human, ai, {"1": "a", "2": "a", "3": "b", "4": "b", "5": "b"}, draws=200)
    assert (r["cannot_judge"], r["agreement"], r["kappa"]) == (1, 0.75, 0.5)
    assert r["agreement_ci95"] == (0.5, 1.0)


def test_parse_accepts_one_object_only():
    assert judge.parse('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        judge.parse('{"a": 1} {"a": 2}')


def test_answers_are_graded_without_naming_the_agent_or_status():
    item = {"question": "q?", "answer": "a", "references": [], "run_id": "secret", "question_id": "test-001"}
    text = judge.answer_prompt(item)
    assert "secret" not in text and "coverage must be null" in text
    grade = {"coverage": None, "contradicts": False, "overclaims": False, "withholds": True}
    judge.check_answer(item, grade)
    with pytest.raises(ValueError):
        judge.check_answer({**item, "references": [{}]}, grade)


def _row(coverage, supported, answerable=True):
    return {"answerable": answerable, "coverage": coverage, "contradicts": False, "overclaims": False,
            "withholds": not answerable, "claims": 2, "quotes_found": 2, "supported": supported, "seconds": 1, "usd": 0}


def test_failed_runs_score_zero_and_differences_are_paired():
    new = {"1": _row("all", 2), "2": _row("some", 2), "3": _row(None, 0, answerable=False)}
    old = {"1": _row("some", 1), "2": None, "3": _row(None, 0, answerable=False)}
    s = answers.summary(list(old.values()))
    assert (s["failed"], s["coverage"], s["withheld_unanswerable"]) == (1, 0.25, "1/1")
    assert answers.difference({"C+": new, "C": old}, "C+", "C", "coverage", draws=200)["diff"] == 0.5
