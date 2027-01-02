import json
from types import SimpleNamespace as NS

from test_corpus import db  # noqa: F401
from test_run import Q, events
from test_single import QUOTE, act, cfg

from neuro_evidence.cli import run_one

CLAIM = {"claim": "Short sleep went with amyloid.", "pmcid": "PMC0", "quote": QUOTE}


def review(i, verdict, follow_up=None):
    return {"id": i, "verdict": verdict, "reason": "r", "follow_up": follow_up}


class Roles:
    """역할마다 정해 둔 답을 차례로 낸다. 마지막 답은 되풀이한다."""

    def __init__(self, tokens=10, **outputs):
        self.outputs, self.tokens, self.steps, self.inputs = outputs, tokens, [], []
        self.responses = self

    def create(self, **kw):
        step = kw["text"]["format"]["name"]
        self.steps.append(step)
        self.inputs.append(kw["input"])
        queue = self.outputs[step]
        out = queue.pop(0) if len(queue) > 1 else queue[0]
        return NS(model="m-1", output_text=json.dumps(out), status="completed",
                  usage=NS(input_tokens=self.tokens, output_tokens=0))


def roles(critic, claim_ids, tokens=10, claims=(CLAIM, CLAIM)):
    return Roles(tokens, plan=[{"subquestions": ["s1", "s2"]}], act=[act("search", "sleep amyloid")],
                 verify=[{"claims": list(claims)}], critic=[{"reviews": r} for r in critic],
                 report=[{"status": "answered", "answer": "a", "claim_ids": claim_ids}])


def run(tmp_path, db, fake, **limits):  # noqa: F811
    return run_one("C", Q, cfg(subquestion_steps=1, **limits), fake, db, tmp_path)


def test_goes_back_to_search_only_once(tmp_path, db):  # noqa: F811
    fake = roles([[review(0, "keep"), review(1, "revise", "is it causal?")]], [0, 1, 1, 9])
    out = run(tmp_path, db, fake)
    assert fake.steps == ["plan", "act", "act", "verify", "critic", "act", "verify", "critic", "report"]
    assert "is it causal?" in fake.inputs[5]
    assert [c["quote_position"] for c in out["claims"]] == [0, 0]  # 중복과 없는 번호는 버린다


def test_unreviewed_and_dropped_claims_never_reach_the_answer(tmp_path, db):  # noqa: F811
    fake = roles([[review(0, "drop")]], [0])  # 1번은 비판이 빠뜨림
    assert run(tmp_path, db, fake)["claims"] == []
    assert "No claims survived review." in fake.inputs[-1]


def test_token_limit_ends_early_and_is_recorded(tmp_path, db):  # noqa: F811
    fake = roles([[review(0, "keep")]], [0], tokens=600)
    out = run(tmp_path, db, fake)  # 한도 1000: 계획과 첫 검색에서 이미 넘음
    assert fake.steps == ["plan", "act", "verify", "report"]
    assert any(e["event"] == "skipped" for e in events(tmp_path, out["run_id"]))


def test_no_claims_skips_critic(tmp_path, db):  # noqa: F811
    fake = roles([[]], [], claims=())
    run(tmp_path, db, fake)
    assert "critic" not in fake.steps


def test_c_plus_gives_the_main_question_to_every_search(tmp_path, db):  # noqa: F811
    outs = {}
    for agent in ("C", "C+"):
        fake = roles([[review(0, "keep"), review(1, "revise", "is it causal?")]], [0])
        run_one(agent, Q, cfg(subquestion_steps=1), fake, db, tmp_path)
        outs[agent] = [t for s, t in zip(fake.steps, fake.inputs) if s == "act"]
    assert all(Q["question"] not in t for t in outs["C"])
    assert len(outs["C+"]) == 3 and all(Q["question"] in t for t in outs["C+"])
    assert "s1" in outs["C+"][0] and "is it causal?" in outs["C+"][2]


def test_keep_revised_keeps_the_softened_claim(tmp_path, db):  # noqa: F811
    soft = "In older adults, short sleep was associated with amyloid."
    reviews = [{**review(0, "drop"), "corrected_claim": None},
               {**review(1, "revise", "is it causal?"), "corrected_claim": soft}]
    fake = roles([reviews, []], [0])
    out = run_one("C-keep", Q, cfg(subquestion_steps=1), fake, db, tmp_path)
    assert [c["claim"] for c in out["claims"]] == [soft] and out["claims"][0]["quote_position"] == 0
    assert fake.steps.count("act") == 3  # 남기면서도 다시 찾아본다


def test_rerank_is_used_by_every_search(tmp_path, db):  # noqa: F811
    import numpy as np

    from neuro_evidence.corpus.rerank import Rerank
    find = Rerank(db, lambda texts: np.ones((len(texts), 1)), lambda q, texts: [-len(t) for t in texts])
    hits = find(db, "sleep amyloid", 3)
    assert hits and {"pmcid", "position", "section", "text", "title", "year", "article_type"} <= set(hits[0])
    fake = roles([[review(0, "keep"), review(1, "keep")]], [0])
    calls = []
    def spy(*a):  # noqa: E306
        calls.append(a[1])
        return find(*a)
    run_one("C-rerank", Q, cfg(subquestion_steps=1), fake, db, tmp_path, search=spy)
    assert len(calls) == 2
