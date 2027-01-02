"""방식 C: 계획 → 검색 → 검증 → 비판 → 보고. 비판이 고치라고 하면 검색으로 한 번만 돌아간다.

방식 C+는 하나만 다르다. 검색 담당이 작은 질문과 함께 원래 질문도 받는다.
keep_revised는 "고쳐라"를 받은 주장을 버리지 않고, 비판 담당이 인용에 맞게 낮춘 표현으로 남긴다.
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..corpus import store
from .answer import CITATION_RULES, COMMON_RULES
from .evidence import Evidence
from .single import gather

MAX_CLAIMS = 5


def _obj(**props) -> dict:
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


def _list(item) -> dict:
    return {"type": "array", "items": item}


TEXT, NUMBER = {"type": "string"}, {"type": "integer"}
PLAN_SCHEMA = _obj(subquestions=_list(TEXT))
CLAIMS_SCHEMA = _obj(claims=_list(_obj(claim=TEXT, pmcid=TEXT, quote=TEXT)))
REVIEW_SCHEMA = _obj(reviews=_list(_obj(
    id=NUMBER, verdict={"type": "string", "enum": ["keep", "revise", "drop"]}, reason=TEXT,
    follow_up={"type": ["string", "null"]})))
KEEP_SCHEMA = _obj(reviews=_list(_obj(
    id=NUMBER, verdict={"type": "string", "enum": ["keep", "revise", "drop"]}, reason=TEXT,
    follow_up={"type": ["string", "null"]}, corrected_claim={"type": ["string", "null"]})))
REPORT_SCHEMA = _obj(status={"type": "string", "enum": ["answered", "insufficient_evidence"]},
                     answer=TEXT, claim_ids=_list(NUMBER))

PLAN = """You plan a literature search in a fixed collection of neuroscience papers.
Split the question into 2 to 4 short sub-questions that together answer it. Do not answer them."""
VERIFY = """You extract evidence for a neuroscience question from the passages below.
Write atomic claims that help answer the question. Return no claims if the passages do not help.
- Do not turn an association into a cause.
- Do not present animal or cell results as effects in humans.""" + CITATION_RULES
CRITIC = """You review claims written by someone else. Judge each claim only against its own quote.
- keep: the quote fully supports the claim and the claim helps answer the question.
- revise: the claim is useful but goes beyond the quote, turns an association into a cause, or extends
  animal or cell results to humans. Set follow_up to a question whose answer would settle it.
- drop: the quote does not support the claim, or the claim is off topic or a duplicate.
Return one review per claim id. Set follow_up to null unless the verdict is revise."""
KEEP = CRITIC + """
When the verdict is revise, also set corrected_claim to the same claim reworded so that its quote fully supports
it, for example by naming the animal model or saying "was associated with". Otherwise set it to null."""
REPORT = COMMON_RULES + f"""
- Use only the reviewed claims below. List the ids you used in claim_ids, at most {MAX_CLAIMS}.
- With "insufficient_evidence", return no claim_ids."""


class State(TypedDict, total=False):
    question: str
    todo: list[str]      # 아직 찾지 않은 작은 질문
    passages: str        # 이번 검색에서 모은 기록
    pending: list[dict]  # 아직 비판을 받지 않은 주장
    kept: list[dict]
    revised: bool
    output: dict


def _numbered(claims: list[dict]) -> str:
    return "\n\n".join(f"id {i}\nclaim: {c['claim']}\npaper: {c['pmcid']}\nquote: {c['quote']}"
                       for i, c in enumerate(claims))


def build(llm, db, *, main_question_in_search: bool = False, keep_revised: bool = False,
          find=store.search):
    limits = llm.cfg["limits"]

    def over() -> bool:
        return llm.tokens >= limits["question_tokens"]

    def plan(s: State) -> State:
        subs = llm.json("plan", PLAN, s["question"], PLAN_SCHEMA)["subquestions"][:4]
        return {"todo": subs or [s["question"]], "kept": [], "revised": False}

    def search(s: State) -> State:
        about = f"\nIt is one part of this main question: {s['question']}" if main_question_in_search else ""
        logs = [gather(llm, Evidence(db, llm.rec, limits, find), q + about, limits["subquestion_steps"])
                for q in s["todo"] if not over()]
        return {"passages": "\n\n---\n\n".join(logs), "todo": []}

    def verify(s: State) -> State:
        user = f"Main question: {s['question']}\n\n{s['passages']}"
        return {"pending": llm.json("verify", VERIFY, user, CLAIMS_SCHEMA)["claims"]}

    def critic(s: State) -> State:
        if not s["pending"]:
            return {}
        if over():
            llm.rec.log("skipped", step="critic", reason="question_tokens")
            return {"kept": s["kept"] + s["pending"], "pending": []}
        user = f"Question: {s['question']}\n\n{_numbered(s['pending'])}"
        prompt, schema = (KEEP, KEEP_SCHEMA) if keep_revised else (CRITIC, REVIEW_SCHEMA)
        reviews = {r["id"]: r for r in llm.json("critic", prompt, user, schema)["reviews"]}
        verdicts = [(c, reviews.get(i, {"verdict": "drop"})) for i, c in enumerate(s["pending"])]
        todo = [r["follow_up"] for _, r in verdicts if r["verdict"] == "revise" and r["follow_up"]]
        kept = [c for c, r in verdicts if r["verdict"] == "keep"]
        if keep_revised:
            kept += [{**c, "claim": r["corrected_claim"]} for c, r in verdicts
                     if r["verdict"] == "revise" and r["corrected_claim"]]
        return {"kept": s["kept"] + kept, "pending": [],
                "todo": [] if s["revised"] else todo[:2], "revised": True}

    def next_step(s: State) -> str:
        return "search" if s["todo"] and not over() else "report"

    def report(s: State) -> State:
        user = f"Question: {s['question']}\n\n{_numbered(s['kept']) or 'No claims survived review.'}"
        r = llm.json("report", REPORT, user, REPORT_SCHEMA)
        ids = [i for i in dict.fromkeys(r["claim_ids"]) if 0 <= i < len(s["kept"])][:MAX_CLAIMS]
        return {"output": {"status": r["status"], "answer": r["answer"], "claims": [dict(s["kept"][i]) for i in ids]}}

    g = StateGraph(State)
    for node in (plan, search, verify, critic, report):
        g.add_node(node.__name__, node)
    g.add_edge(START, "plan")
    g.add_edge("plan", "search")
    g.add_edge("search", "verify")
    g.add_edge("verify", "critic")
    g.add_conditional_edges("critic", next_step, ["search", "report"])
    g.add_edge("report", END)
    return g.compile()


def run(llm, db, question: str) -> dict:
    return build(llm, db).invoke({"question": question})["output"]


def run_plus(llm, db, question: str, search=store.search, keep_revised: bool = False) -> dict:
    graph = build(llm, db, main_question_in_search=True, keep_revised=keep_revised, find=search)
    return graph.invoke({"question": question})["output"]
