"""키워드와 의미 검색을 합친 뒤 다시 정렬하는 검색. ai-lab의 01-search에서 가장 나았던 방법과 설정을 그대로 쓴다."""
import numpy as np

from . import store

CANDIDATES, RRF_K, RERANK, PER_PAPER = 100, 60, 50, 2


def models(device: str | None = None):
    from sentence_transformers import CrossEncoder, SentenceTransformer
    encoder = SentenceTransformer("BAAI/bge-m3", device=device)
    encoder.max_seq_length = 1024
    ranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device=device, max_length=1024)
    return (lambda texts: encoder.encode(texts, batch_size=16, normalize_embeddings=True),
            lambda query, texts: ranker.predict([(query, t) for t in texts], batch_size=16))


class Rerank:
    """store.search와 같은 모양으로 돌려준다. encode(글 목록) → 길이 1인 벡터, rank(질문, 글 목록) → 점수."""
    about = "search by meaning and keywords. Set query to a short, specific English question or phrase."

    def __init__(self, db, encode, rank):
        self.encode, self.rank = encode, rank
        self.rows = {(r["pmcid"], r["position"]): dict(r) for r in db.execute(
            "SELECT p.pmcid, p.position, p.section, p.text, a.title, a.year, a.article_type "
            "FROM passages p JOIN papers a USING(pmcid) ORDER BY p.id")}
        self.keys = list(self.rows)
        self.vectors = encode([self._text(k) for k in self.keys])

    def _text(self, key) -> str:
        return f"{self.rows[key]['title']}\n{self.rows[key]['text']}"

    def __call__(self, db, query: str, limit: int) -> list[dict]:
        words = [(r["pmcid"], r["position"]) for r in store.search(db, query, CANDIDATES, per_paper=CANDIDATES)]
        near = np.argsort(-(self.vectors @ self.encode([query])[0]), kind="stable")[:CANDIDATES]
        score: dict[tuple, float] = {}
        for ranking in (words, [self.keys[i] for i in near]):
            for n, key in enumerate(ranking, 1):
                score[key] = score.get(key, 0) + 1 / (RRF_K + n)
        keys = sorted(score, key=lambda k: (-score[k], k))[:RERANK]
        points = self.rank(query, [self._text(k) for k in keys])
        out, seen = [], {}
        for _, key in sorted(zip(points, keys), key=lambda x: (-x[0], x[1])):
            if seen.get(key[0], 0) < PER_PAPER:
                seen[key[0]] = seen.get(key[0], 0) + 1
                out.append(self.rows[key])
                if len(out) == limit:
                    break
        return out
