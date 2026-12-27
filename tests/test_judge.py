import json

import pytest

from neuro_evidence.evaluation import agreement, judge

PAIR = {"title": "T", "year": 2024, "article_type": "review-article", "claim": "c", "quote": "q", "quote_context": "x q y"}
GOOD = {"reason": "r", "support": "partial", "causal_overclaim": False, "species_overreach": False, "models": ["m"]}


def test_retries_a_bad_format_once_and_resumes(tmp_path):
    calls = []

    def ask(system, text, model, cwd):
        calls.append(text)
        if len(calls) == 1:
            raise ValueError
        return GOOD

    out = tmp_path / "ai.jsonl"
    judge.run([{**PAIR, "pair_id": "p-1"}], out, "guide", "m", ask)
    judge.run([{**PAIR, "pair_id": "p-1"}, {**PAIR, "pair_id": "p-2"}], out, "guide", "m", ask)
    assert [json.loads(x)["pair_id"] for x in out.read_text("utf-8").splitlines()] == ["p-1", "p-2"]
    assert len(calls) == 3


def test_overclaim_cannot_be_supported():
    with pytest.raises(ValueError):
        judge.check({**GOOD, "support": "supported", "causal_overclaim": True})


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
