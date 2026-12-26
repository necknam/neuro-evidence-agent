"""근거 문장이 해당 논문에 실제로 있는지 코드로 확인한다."""
import re
import unicodedata

MIN_QUOTE_CHARS = 20
_MAP = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
                      "‘": "'", "’": "'", "“": '"', "”": '"', "\u00ad": ""})


def normalize(text: str) -> str:
    """글자 모양 차이(따옴표, 붙임표, 공백, 대소문자)만 맞춘다. 단어는 바꾸지 않는다."""
    text = unicodedata.normalize("NFKC", text).translate(_MAP)
    return re.sub(r"\s+", " ", text).strip().casefold()


def find_quote(db, pmcid: str, quote: str) -> int | None:
    """문장이 있는 문단 위치. 없거나 너무 짧으면 None."""
    needle = normalize(quote)
    if len(needle) < MIN_QUOTE_CHARS:
        return None
    for r in db.execute("SELECT position, text FROM passages WHERE pmcid=? ORDER BY position", (pmcid,)):
        if needle in normalize(r["text"]):
            return r["position"]
    return None
