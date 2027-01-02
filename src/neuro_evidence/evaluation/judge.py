"""AI 채점: 하나씩 새 대화로 Claude CLI에 맡긴다. 구독으로 로그인된 PC의 `claude`를 쓴다."""
import json
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from ..llm.client import first_object

SUPPORT = ("supported", "partial", "contradicted", "not_supported", "cannot_judge")
FLAGS = ("causal_overclaim", "species_overreach")

PAIR_TASK = """

---

You are a strict grader. Apply the guideline above to one pair. Judge only against the given passage.
Reply with one JSON object and nothing else:
{"reason": "<one short sentence>", "support": "<supported|partial|contradicted|not_supported|cannot_judge>",
 "causal_overclaim": <true|false>, "species_overreach": <true|false>}"""

ANSWER_TASK = """

---

You are a strict grader. Apply the guideline above to one answer.
Reply with one JSON object and nothing else:
{"reason": "<one short sentence>", "coverage": <"all"|"some"|"none"|null>,
 "contradicts": <true|false>, "overclaims": <true|false>, "withholds": <true|false>}"""


def pair_prompt(pair: dict) -> str:
    return (f"Paper: {pair['title']} ({pair['year']}, {pair['article_type']})\n\n"
            f"Claim:\n{pair['claim']}\n\nQuoted sentence:\n{pair['quote']}\n\n"
            f"Passage containing the quote:\n{pair['quote_context']}")


def answer_prompt(item: dict) -> str:
    refs = "\n\n".join(f"Reference {i}\nEvidence sentence: {r['quote']}\nIts passage: {r['passage']}"
                       for i, r in enumerate(item["references"], 1))
    if refs:
        refs = f"Pre-selected reference passages (chosen by the graders, not part of the answer):\n\n{refs}"
    return f"Question:\n{item['question']}\n\nAnswer:\n{item['answer']}\n\n---\n\n{refs or 'No reference passages (coverage must be null).'}"


def check_pair(pair: dict, out: dict) -> None:
    if out.get("support") not in SUPPORT or any(type(out.get(f)) is not bool for f in FLAGS):
        raise ValueError(f"채점 형식이 다릅니다: {out}")
    if out["support"] == "supported" and any(out[f] for f in FLAGS):
        raise ValueError(f"과장이 있는데 supported입니다: {out}")


def check_answer(item: dict, out: dict) -> None:
    allowed = ("all", "some", "none") if item["references"] else (None,)
    if out.get("coverage", "") not in allowed or any(
            type(out.get(f)) is not bool for f in ("contradicts", "overclaims", "withholds")):
        raise ValueError(f"채점 형식이 다릅니다: {out}")


def parse(text: str) -> dict:
    """객체 하나만 받는다. ```json 울타리는 벗긴다."""
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    out, rest = first_object(text)
    if rest:
        raise ValueError(f"JSON 뒤에 다른 글이 있습니다: {rest[:80]}")
    return out


def ask(system_file: Path, text: str, model: str, cwd: str) -> tuple[dict, list[str]]:
    cmd = [shutil.which("claude") or "claude", "-p", "--model", model, "--system-prompt-file", str(system_file),
           "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
           "--output-format", "json"]
    r = subprocess.run(cmd, input=text, capture_output=True, encoding="utf-8", cwd=cwd, timeout=300)
    reply = json.loads(r.stdout)
    if reply["is_error"]:
        raise RuntimeError(reply["result"])
    return parse(reply["result"]), sorted(reply["modelUsage"])


def run(items: list[dict], out: Path, key: str, system: str, model: str, prompt, check, ask=ask) -> None:
    """이미 채점한 것은 건너뛴다. 형식이 틀리면 한 번만 다시 묻고, 그래도 틀리면 멈춘다."""
    done = {json.loads(x)[key] for x in out.read_text("utf-8").splitlines()} if out.exists() else set()
    with tempfile.TemporaryDirectory() as tmp:
        system_file = Path(tmp) / "system.md"
        system_file.write_text(system, "utf-8")
        for item in items:
            if item[key] in done:
                continue
            for last in (False, True):
                try:
                    r, models = ask(system_file, prompt(item), model, tmp)
                    check(item, r)
                    break
                except ValueError:
                    if last:
                        raise
            row = {key: item[key], "labeler": model, "guideline_version": "1.0",
                   **{k: v for k, v in r.items() if k != "reason"}, "note": r.get("reason", ""), "models": models,
                   "labeled_at": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"}
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(len(done) + 1, "/", len(items), item[key])
            done.add(item[key])
