"""방식 B: 에이전트 하나가 검색과 읽기를 직접 고르며 근거를 모은 뒤 답한다."""
from ..corpus import store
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
- search: {search}
- read: show a passage with its neighbours. Set pmcid and position, for example PMC123 and 4 for [PMC123#4].
- answer: stop when the passages are enough, or when more searching is unlikely to help.
Set the fields you do not use to null."""

ANSWER = COMMON_RULES + CITATION_RULES


def gather(llm, evidence, question: str, max_steps: int) -> str:
    """검색과 읽기를 고르며 근거를 모은 기록. 방식 C의 검색 담당도 이 함수를 쓴다."""
    log, prompt = [f"Question: {question}"], ACT.replace("{search}", evidence.about)
    for step in range(max_steps):
        if llm.tokens >= llm.cfg["limits"]["question_tokens"]:
            break
        a = llm.json("act", prompt, "\n\n".join(log) + f"\n\nActions left: {max_steps - step}",
                     ACTION_SCHEMA, one_step=True)
        if a["action"] == "answer":
            break
        if a["action"] == "search" and a["query"]:
            log.append(f"search: {a['query']}\n\n{evidence.search(a['query'])}")
        elif a["action"] == "read" and a["pmcid"] and a["position"] is not None:
            log.append(f"read: {a['pmcid']}#{a['position']}\n\n{evidence.read(a['pmcid'], a['position'])}")
        else:
            log.append(f"{a['action']}: missing arguments.")
    return "\n\n".join(log)


def run(llm, db, question: str, search=store.search) -> dict:
    limits = llm.cfg["limits"]
    log = gather(llm, Evidence(db, llm.rec, limits, search), question, limits["max_steps"])
    return llm.json("answer", ANSWER, log, ANSWER_SCHEMA)
