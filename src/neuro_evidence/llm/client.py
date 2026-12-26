"""모델 호출 한 곳. 비용을 누적하고, 한도를 넘길 수 있는 호출은 보내지 않는다."""
import json
import time
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


class BadOutput(RuntimeError):
    """응답이 비었거나, 잘렸거나, JSON이 아님."""


def parse_object(text: str) -> tuple[dict, int]:
    """JSON 객체와 반복 횟수. 모델이 같은 객체를 이어서 여러 번 보낼 때가 있어 똑같은 반복만 받아들인다."""
    decoder, found, pos = json.JSONDecoder(), [], 0
    while pos < len(text):
        obj, end = decoder.raw_decode(text, pos)
        found.append(obj)
        pos = end + len(text[end:]) - len(text[end:].lstrip())
    if not found or any(obj != found[0] for obj in found):
        raise ValueError("서로 다른 JSON이 섞임" if found else "빈 응답")
    return found[0], len(found)


class Ledger:
    """모든 실행이 함께 쓰는 누적 비용 기록."""

    def __init__(self, path: Path, price: dict, max_usd: float):
        self.path, self.price, self.max_usd = path, price, max_usd

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.price["input"] + tokens_out * self.price["output"]) / 1e6

    def spent(self) -> float:
        if not self.path.exists():
            return 0.0
        return sum(json.loads(line)["usd"] for line in self.path.read_text("utf-8").splitlines() if line)

    def check(self, prompt_chars: int, max_output_tokens: int) -> None:
        # 영어는 보통 토큰당 4자 안팎이라, 2자로 잡아 비용을 넉넉하게 본다.
        worst = self.cost(prompt_chars // 2, max_output_tokens)
        spent = self.spent()
        if spent + worst > self.max_usd:
            raise BudgetExceeded(f"누적 ${spent:.4f} + 이번 최대 ${worst:.4f} > 한도 ${self.max_usd:.2f}")

    def add(self, run_id: str, model: str, tokens_in: int, tokens_out: int) -> float:
        usd = self.cost(tokens_in, tokens_out)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"run_id": run_id, "model": model, "tokens_in": tokens_in,
                                "tokens_out": tokens_out, "usd": usd}) + "\n")
        return usd


class LLM:
    def __init__(self, client, cfg: dict, ledger: Ledger, recorder):
        self.client, self.cfg, self.ledger, self.rec = client, cfg, ledger, recorder
        self.tokens = 0  # 이 질문에 쓴 입력과 출력 토큰

    def json(self, step: str, system: str, user: str, schema: dict) -> dict:
        """schema에 맞는 JSON 하나를 받는다."""
        m = self.cfg["model"]
        self.ledger.check(len(system) + len(user) + len(json.dumps(schema)), m["max_output_tokens"])
        t = time.monotonic()
        r = self.client.responses.create(
            model=m["name"], instructions=system, input=user,
            max_output_tokens=m["max_output_tokens"], reasoning={"effort": m["reasoning_effort"]},
            text={"format": {"type": "json_schema", "name": step, "schema": schema, "strict": True}}, store=False)
        self.tokens += r.usage.input_tokens + r.usage.output_tokens
        usd = self.ledger.add(self.rec.run_id, r.model, r.usage.input_tokens, r.usage.output_tokens)
        self.rec.log("llm", step=step, model=r.model, system=system, user=user, output=r.output_text,
                     status=r.status, tokens_in=r.usage.input_tokens, tokens_out=r.usage.output_tokens,
                     usd=usd, latency_s=round(time.monotonic() - t, 3))
        if r.status != "completed":
            raise BadOutput(f"{step}: 응답 상태 {r.status}")
        try:
            out, copies = parse_object(r.output_text)
        except ValueError as e:
            raise BadOutput(f"{step}: {e}") from e
        if copies > 1:
            self.rec.log("repeated_output", step=step, copies=copies)
        return out
