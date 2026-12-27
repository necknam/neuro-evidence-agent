"""사람과 AI 채점의 일치도. 신뢰구간은 쌍이 아니라 질문을 다시 뽑아 구한다."""
import random
from collections import Counter


def kappa(rows: list[tuple[str, str]]) -> float | None:
    n = len(rows)
    a, b = Counter(x for x, _ in rows), Counter(y for _, y in rows)
    chance = sum(a[k] * b[k] for k in a) / n**2
    return None if chance == 1 else (sum(x == y for x, y in rows) / n - chance) / (1 - chance)


def compare(human: dict, ai: dict, question: dict, *, draws: int = 5000, seed: int = 0) -> dict:
    """human, ai: pair_id → support. question: pair_id → question_id."""
    ids = [i for i in human if i in ai]
    judged = [i for i in ids if "cannot_judge" not in (human[i], ai[i])]
    rows = [(human[i], ai[i]) for i in judged]
    groups: dict[str, list] = {}
    for i in judged:
        groups.setdefault(question[i], []).append((human[i], ai[i]))
    rng, stats, names = random.Random(seed), [], sorted(groups)
    for _ in range(draws):
        rs = [r for q in rng.choices(names, k=len(names)) for r in groups[q]]
        stats.append(sum(x == y for x, y in rs) / len(rs))
    stats.sort()
    return {"pairs": len(ids), "cannot_judge": len(ids) - len(judged), "questions": len(groups),
            "agreement": sum(x == y for x, y in rows) / len(rows),
            "agreement_ci95": (stats[int(draws * .025)], stats[int(draws * .975)]),
            "kappa": kappa(rows), "confusion": dict(Counter(f"{x} → {y}" for x, y in rows))}
