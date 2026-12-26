import json
from types import SimpleNamespace as NS

import pytest
from test_corpus import db  # noqa: F401
from test_run import CFG, Q, events

from neuro_evidence.cli import run_one

QUOTE = "Short sleep was associated with higher amyloid burden in older adults without dementia."


def act(action, query=None, pmcid=None, position=None):
    return dict(action=action, query=query, pmcid=pmcid, position=position)


def answer(*quotes):
    return {"status": "answered", "answer": "a",
            "claims": [{"claim": "c", "pmcid": "PMC0", "quote": q} for q in quotes]}


class Script:
    """행동은 순서대로 내고, 답을 요청받으면 answer를 낸다."""

    def __init__(self, actions, final, tokens=10):
        self.actions, self.final, self.tokens, self.steps, self.inputs = list(actions), final, tokens, [], []
        self.responses = self

    def create(self, **kw):
        step = kw["text"]["format"]["name"]
        self.steps.append(step)
        self.inputs.append(kw["input"])
        out = self.final if step == "answer" else self.actions.pop(0)
        return NS(model="m-1", output_text=json.dumps(out), status="completed",
                  usage=NS(input_tokens=self.tokens, output_tokens=0))


def cfg(**limits):
    return {**CFG, "budget": {"max_usd": 1.0},
            "limits": {"search_results": 4, "max_steps": 5, "question_tokens": 1000, **limits}}


def test_searches_reads_then_answers_with_checked_quotes(tmp_path, db):  # noqa: F811
    s = Script([act("search", "sleep amyloid"), act("read", None, "PMC0", 1), act("read", None, "PMC7", 1),
                act("search"), act("answer")], answer(QUOTE, "Short sleep causes higher amyloid burden in everyone."))
    out = run_one("B", Q, cfg(), s, db, tmp_path)
    assert [c["quote_position"] for c in out["claims"]] == [0, None]
    final = s.inputs[-1]
    assert QUOTE in final and "[PMC0#0] (already shown above)" in final
    assert "No such passage." in final and "search: missing arguments." in final
    tools = [e for e in events(tmp_path, out["run_id"]) if e["event"] == "tool"]
    assert [t["tool"] for t in tools] == ["search", "read", "read"]


@pytest.mark.parametrize("limits,tokens,acts", [({"max_steps": 2}, 10, 2), ({"question_tokens": 900}, 500, 2)])
def test_limits_force_an_answer(tmp_path, db, limits, tokens, acts):  # noqa: F811
    s = Script([act("search", "sleep")] * 9, answer(QUOTE), tokens)
    run_one("B", Q, cfg(**limits), s, db, tmp_path)
    assert s.steps == ["act"] * acts + ["answer"]


@pytest.mark.parametrize("extra", [json.dumps(act("answer")), " garbage {"])
def test_only_the_first_action_runs(tmp_path, db, extra):  # noqa: F811
    s = Script([act("search", "sleep"), act("answer")], answer(QUOTE))
    plain = s.create

    def create(**kw):
        r = plain(**kw)
        if len(s.steps) == 1:
            r.output_text += extra
        return r

    s.create = create
    out = run_one("B", Q, cfg(), s, db, tmp_path)
    assert s.steps == ["act", "act", "answer"] and out["status"] == "answered"
    assert [e["kind"] for e in events(tmp_path, out["run_id"]) if e["event"] == "extra_output"] == ["discarded"]
