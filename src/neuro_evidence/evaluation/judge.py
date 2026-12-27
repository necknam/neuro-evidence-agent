"""AI 채점: 사람과 같은 기준, 같은 자료로 한 쌍씩 Claude CLI에 맡긴다.

구독으로 로그인된 PC의 `claude`를 쓴다. 도구, 설정, 이전 대화 없이 한 쌍마다 새로 시작한다.
"""
import json
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from ..llm.client import first_object

SUPPORT = ("supported", "partial", "contradicted", "not_supported", "cannot_judge")
FLAGS = ("causal_overclaim", "species_overreach")

TASK = """

---

You are a strict grader. Apply the guideline above to one pair. Judge only against the given passage.
Reply with one JSON object and nothing else:
{"reason": "<one short sentence>", "support": "<supported|partial|contradicted|not_supported|cannot_judge>",
 "causal_overclaim": <true|false>, "species_overreach": <true|false>}"""


def prompt(pair: dict) -> str:
    return (f"Paper: {pair['title']} ({pair['year']}, {pair['article_type']})\n\n"
            f"Claim:\n{pair['claim']}\n\nQuoted sentence:\n{pair['quote']}\n\n"
            f"Passage containing the quote:\n{pair['quote_context']}")


def check(out: dict) -> dict:
    if out.get("support") not in SUPPORT or any(type(out.get(f)) is not bool for f in FLAGS):
        raise ValueError(f"채점 형식이 다릅니다: {out}")
    if out["support"] == "supported" and any(out[f] for f in FLAGS):
        raise ValueError(f"과장이 있는데 supported입니다: {out}")
    return out


def parse(text: str) -> dict:
    """객체 하나만 받는다. ```json 울타리는 벗긴다."""
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    out, rest = first_object(text)
    if rest:
        raise ValueError(f"JSON 뒤에 다른 글이 있습니다: {rest[:80]}")
    return out


def ask(system_file: Path, text: str, model: str, cwd: str) -> dict:
    cmd = [shutil.which("claude") or "claude", "-p", "--model", model, "--system-prompt-file", str(system_file),
           "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
           "--output-format", "json"]
    r = subprocess.run(cmd, input=text, capture_output=True, encoding="utf-8", cwd=cwd, timeout=300)
    reply = json.loads(r.stdout)
    if reply["is_error"]:
        raise RuntimeError(reply["result"])
    return {**check(parse(reply["result"])), "models": sorted(reply["modelUsage"])}


def run(pairs: list[dict], out: Path, guideline: str, model: str, ask=ask) -> None:
    """이미 채점한 쌍은 건너뛴다. 형식이 틀리면 한 번만 다시 묻고, 그래도 틀리면 멈춘다."""
    done = {json.loads(x)["pair_id"] for x in out.read_text("utf-8").splitlines()} if out.exists() else set()
    with tempfile.TemporaryDirectory() as tmp:
        system = Path(tmp) / "system.md"
        system.write_text(guideline + TASK, "utf-8")
        for p in pairs:
            if p["pair_id"] in done:
                continue
            try:
                r = ask(system, prompt(p), model, tmp)
            except ValueError:
                r = ask(system, prompt(p), model, tmp)
            row = {"pair_id": p["pair_id"], "labeler": model, "guideline_version": "1.0",
                   **{k: r[k] for k in ("support", *FLAGS)}, "note": r["reason"], "models": r["models"],
                   "labeled_at": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"}
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(p["pair_id"], r["support"], *[k for k in FLAGS if r[k]])
