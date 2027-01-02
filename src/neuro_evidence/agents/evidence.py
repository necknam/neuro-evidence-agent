"""논문 도구와, 지금까지 본 문단을 모으는 곳. 방식 B와 C가 같은 도구를 쓴다."""
from ..corpus import store


class Evidence:
    def __init__(self, db, rec, limits: dict, search=store.search):
        self.db, self.rec, self.limits, self.find = db, rec, limits, search
        self.about = getattr(search, "about", "keyword search. Set query to a few specific English keywords.")
        self.seen: set[tuple[str, int]] = set()

    def search(self, query: str) -> str:
        hits = self.find(self.db, query, self.limits["search_results"])
        return self._show("search", {"query": query}, hits, "No passages found. Try other words.")

    def read(self, pmcid: str, position: int) -> str:
        """그 문단과 앞뒤 문단."""
        return self._show("read", {"pmcid": pmcid, "position": position},
                          store.read(self.db, pmcid, position), "No such passage.")

    def _show(self, tool: str, args: dict, rows: list[dict], empty: str) -> str:
        self.rec.log("tool", tool=tool, args=args, results=[f"{r['pmcid']}#{r['position']}" for r in rows])
        out = []
        for r in rows:
            key = (r["pmcid"], r["position"])
            ref = f"[{key[0]}#{key[1]}]"
            if key in self.seen:
                out.append(f"{ref} (already shown above)")
                continue
            self.seen.add(key)
            about = f" {r['title']} ({r['year']}, {r['article_type']})" if "title" in r else ""
            out.append(f"{ref}{about} | {r['section']}\n{r['text']}")
        return "\n\n".join(out) or empty
