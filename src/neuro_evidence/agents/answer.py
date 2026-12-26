"""모든 방식이 함께 쓰는 최종 답 형식."""

ANSWER_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["status", "answer", "claims"],
    "properties": {
        "status": {"type": "string", "enum": ["answered", "insufficient_evidence"]},
        "answer": {"type": "string"},
        "claims": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["claim", "pmcid", "quote"],
            "properties": {
                "claim": {"type": "string"},
                "pmcid": {"type": ["string", "null"]},
                "quote": {"type": ["string", "null"]}}}}}}

COMMON_RULES = """Answer the neuroscience question in English.
- Split the answer into atomic claims, at most 5.
- Do not turn an association into a cause.
- Do not present animal or cell results as effects in humans.
- If you cannot support an answer, set status to "insufficient_evidence" and return no claims."""

CITATION_RULES = """
- Use only the passages shown to you, not your own memory.
- Support every claim with one quote. Set pmcid to the paper's ID, for example PMC123.
- Copy the quote word for word from a single passage: one or two full sentences, no ellipsis, no edits."""
