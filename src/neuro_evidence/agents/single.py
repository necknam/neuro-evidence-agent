"""방식 B: 에이전트 하나가 검색과 읽기를 직접 고르며 근거를 모은 뒤 답한다."""
from .answer import ANSWER_SCHEMA, CITATION_RULES, COMMON_RULES
from .evidence import Evidence

ACTION_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["action", "query", "pmcid", "position"],
    "properties": {
        "action": {"type": "string", "enum": ["search", "read", "answer"]},
        "query": {"type": ["string", "null"]},
        "pmcid": {"type": ["string", "null"]},
        "position": {"type": ["integer", "null"]}}}

ACT = """You answer neuroscience questions using a fixed collection of papers. Choose the next action.
- search: keyword search. Set query to a few specific English keywords.
- read: show a passage with its neighbours. Set pmcid and position, for example PMC123 and 4 for [PMC123#4].
- answer: stop when the passages are enough, or when more searching is unlikely to help.
Set the fields you do not use to null."""

ANSWER = COMMON_RULES + CITATION_RULES


def run(llm, db, question: str) -> dict:
    limits = llm.cfg["limits"]
    evidence = Evidence(db, llm.rec, limits)
    log = [f"Question: {question}"]
    for step in range(limits["max_steps"]):
        if llm.tokens >= limits["question_tokens"]:
            break
        left = limits["max_steps"] - step
        a = llm.json("act", ACT, "\n\n".join(log) + f"\n\nActions left: {left}", ACTION_SCHEMA)
        if a["action"] == "answer":
            break
        if a["action"] == "search" and a["query"]:
            log.append(f"search: {a['query']}\n\n{evidence.search(a['query'])}")
        elif a["action"] == "read" and a["pmcid"] and a["position"] is not None:
            log.append(f"read: {a['pmcid']}#{a['position']}\n\n{evidence.read(a['pmcid'], a['position'])}")
        else:
            log.append(f"{a['action']}: missing arguments.")
    return llm.json("answer", ANSWER, "\n\n".join(log), ANSWER_SCHEMA)
