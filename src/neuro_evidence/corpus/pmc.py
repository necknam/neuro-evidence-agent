"""논문 검색은 NCBI E-utilities, 본문은 PMC 공개 S3 저장소에서 받는다."""
import json
import time
import urllib.error
import urllib.parse
import urllib.request

ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
S3 = "https://pmc-oa-opendata.s3.amazonaws.com"
_last = 0.0


def _get(url: str, tries: int = 4) -> bytes:
    for n in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429 or n == tries - 1:
                raise
        except urllib.error.URLError:
            if n == tries - 1:
                raise
        time.sleep(2 ** n)
    raise AssertionError("unreachable")


def search(disease_term: str, topic: str, since: int, limit: int) -> list[str]:
    """관련도 순 PMCID. 키가 없으면 초당 3회가 한도라 간격을 둔다."""
    global _last
    time.sleep(max(0.0, 0.4 - (time.monotonic() - _last)))
    term = f'({disease_term}[Title]) AND ({topic}) AND "open access"[filter] AND {since}:3000[pdat]'
    q = urllib.parse.urlencode({"db": "pmc", "term": term, "retmode": "json",
                                "retmax": limit, "sort": "relevance", "tool": "neuro-evidence-agent"})
    result = json.loads(_get(f"{ESEARCH}?{q}"))["esearchresult"]
    _last = time.monotonic()
    return ["PMC" + i for i in result.get("idlist", [])]


def metadata(pmcid: str, version: int = 1) -> dict | None:
    try:
        return json.loads(_get(f"{S3}/metadata/{pmcid}.{version}.json"))
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return None
        raise


def article_xml(meta: dict) -> bytes:
    key = f"{meta['pmcid']}.{meta['version']}"
    return _get(f"{S3}/{key}/{key}.xml")
