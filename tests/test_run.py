import json
from types import SimpleNamespace as NS

import pytest

from neuro_evidence.cli import run_one
from neuro_evidence.llm.client import BudgetExceeded

CFG = {"model": {"name": "m", "reasoning_effort": "low", "max_output_tokens": 100},
       "price": {"input": 1.0, "output": 10.0}, "budget": {"max_usd": 0.01}}
Q = {"question_id": "dev-001", "split": "dev", "question": "Q?"}
GOOD = json.dumps({"status": "answered", "answer": "a", "claims": [{"claim": "c", "pmcid": None, "quote": None}]})


class Fake:
    def __init__(self, text=GOOD, status="completed", tokens=(200, 50)):
        self.calls = 0
        self.responses = self
        self._r = NS(model="m-1", output_text=text, status=status,
                     usage=NS(input_tokens=tokens[0], output_tokens=tokens[1]))

    def create(self, **kw):
        self.calls += 1
        return self._r


def events(tmp_path, run_id):
    return [json.loads(x) for x in (tmp_path / f"{run_id}.jsonl").read_text("utf-8").splitlines()]


def test_run_records_every_step_and_cost(tmp_path):
    out = run_one("A", Q, CFG, Fake(), None, tmp_path)
    start, llm, final = events(tmp_path, out["run_id"])
    assert (start["event"], start["agent"], start["config"]) == ("start", "A", CFG)
    assert (llm["model"], llm["usd"]) == ("m-1", pytest.approx(0.0007))
    assert final["output"]["claims"][0]["quote_position"] is None


@pytest.mark.parametrize("fake", [Fake(status="incomplete"), Fake(text="not json"), Fake(text=""), Fake(text=GOOD + "{}")])
def test_bad_output_is_recorded_as_failure(tmp_path, fake):
    out = run_one("A", Q, CFG, fake, None, tmp_path)
    assert events(tmp_path, out["run_id"])[-1]["kind"] == "BadOutput"


def test_budget_stops_before_calling(tmp_path):
    fake = Fake(tokens=(0, 900))  # 한 번에 $0.009
    run_one("A", Q, CFG, fake, None, tmp_path)
    with pytest.raises(BudgetExceeded):
        run_one("A", Q, CFG, fake, None, tmp_path)
    assert fake.calls == 1


def test_identical_repeat_is_accepted_and_recorded(tmp_path):
    out = run_one("A", Q, CFG, Fake(text=GOOD + "\n" + GOOD), None, tmp_path)
    assert out["status"] == "answered"
    assert [e["event"] for e in events(tmp_path, out["run_id"])] == ["start", "llm", "repeated_output", "final"]
