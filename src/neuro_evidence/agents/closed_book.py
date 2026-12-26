"""방식 A: 논문을 보지 않고 모델만 답한다."""
from .answer import ANSWER_SCHEMA, COMMON_RULES

SYSTEM = COMMON_RULES + """
- You have no access to papers. Set pmcid and quote to null for every claim."""


def run(llm, db, question: str) -> dict:
    return llm.json("answer", SYSTEM, question, ANSWER_SCHEMA)
