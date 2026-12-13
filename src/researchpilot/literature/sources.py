"""外部索引适配器。来源错误由聚合层隔离，不输出包含凭证的 URL。"""
import html
import json
import os
import time
import re
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

OA = "https://api.openalex.org/works"
CR = "https://api.crossref.org/works"
S2 = "https://api.semanticscholar.org/graph/v1/paper"
PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
FIELDS = "title,year,externalIds,abstract,url"


def get(url, **params):
    headers = {"User-Agent": "ResearchPilot/0.1", "Accept": "application/json"}
    if url.startswith(OA) and os.getenv("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    if url.startswith(S2) and os.getenv("SEMANTIC_SCHOLAR_API_KEY"):
        headers["x-api-key"] = os.environ["SEMANTIC_SCHOLAR_API_KEY"]
    if params:
        url += "?" + urlencode(params)
    with urlopen(Request(url, headers=headers), timeout=10) as response:
        deadline = time.monotonic() + 15
        buf = bytearray()
        while len(buf) <= 3_000_000:
            part = response.read1(65536)
            if not part:
                return json.loads(buf)
            buf.extend(part)
            if time.monotonic() > deadline:
                raise TimeoutError("response deadline")
        raise ValueError("response too large")


def clean(value):
    return " ".join(html.unescape(re.sub("<[^>]+>", " ", str(value or ""))).split())


def doi_of(value):
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value.strip().lower())
    if re.fullmatch(r"10\.\d{4,9}/[^\s?#]{1,180}", doi):
        return doi
    return ""


def row(source, title, year=None, doi="", abstract="", url="", arxiv_id=""):
    doi = doi_of(doi or "")
    if not arxiv_id and doi.startswith("10.48550/arxiv."):
        arxiv_id = doi.split("arxiv.")[-1]
    return dict(title=clean(title)[:350], year=int(year) if str(year).isdigit() else None,
                doi=doi, abstract=clean(abstract)[:1300], arxiv_id=arxiv_id or "",
                url="https://doi.org/" + doi if doi else url, sources=[source])


def arxiv(q, n, year, latest):
    from ..tools.papers import search_arxiv
    hits = search_arxiv(q, n, year, "latest" if latest else "relevance")
    if isinstance(hits, dict):
        hits = hits["papers"]
    return [row("arXiv", x["title"], x["date"][:4], abstract=x["abstract"],
                url=x["url"], arxiv_id=x["url"].split("/")[-1]) for x in hits]


def crossref(q, n, year, latest):
    params = {"query.title": q, "rows": n}
    if year:
        params["filter"] = f"from-pub-date:{year}-01-01,until-pub-date:{year}-12-31"
    if latest:
        params.update(sort="published", order="desc")
    records = get(CR, **params)["message"]["items"]
    return [row("Crossref", (x.get("title") or [""])[0],
                x.get("published", {}).get("date-parts", [[None]])[0][0],
                x.get("DOI"), x.get("abstract")) for x in records]


def oa_row(x):
    inverted = x.get("abstract_inverted_index") or {}
    abstract = " ".join(word for _, word in sorted((i, w) for w, pos in inverted.items() for i in pos))
    return row("OpenAlex", x.get("title"), x.get("publication_year"), x.get("doi"),
               abstract, x.get("id"))


def openalex(q, n, year, latest):
    params = {"search": q, "per_page": n}
    if year:
        params["filter"] = f"publication_year:{year}"
    if latest:
        params["sort"] = "publication_date:desc"
    return [oa_row(x) for x in get(OA, **params)["results"]]


def s2_row(x):
    ids = x.get("externalIds") or {}
    return row("Semantic Scholar", x.get("title"), x.get("year"), ids.get("DOI"),
               x.get("abstract"), x.get("url"), ids.get("ArXiv"))


def semantic(q, n, year, latest):
    params = dict(query=q, limit=n, fields=FIELDS)
    if year:
        params["year"] = year
    return [s2_row(x) for x in get(S2 + "/search", **params).get("data", [])]


def pmc(q, n, year, latest):
    if year:
        q += f" AND PUB_YEAR:{year}"
    if latest:
        q += " sort_date:y"
    records = get(PMC + "/search", query=q, format="json", pageSize=n)["resultList"]["result"]
    return [row("Europe PMC", x.get("title"), x.get("pubYear"), x.get("doi"),
                url=f"https://europepmc.org/article/{x['source']}/{x['id']}") for x in records]


SEARCH = {"arXiv": arxiv, "Crossref": crossref, "OpenAlex": openalex,
          "Semantic Scholar": semantic, "Europe PMC": pmc}


def links(doi, direction, n):
    suffix = quote(doi, safe="/")
    backward = direction == "references"

    def oa():
        work = get(OA + "/https://doi.org/" + suffix)
        if backward:
            ids = [x.split("/")[-1] for x in work.get("referenced_works", [])[:n]]
            if not ids:
                return []
            condition = "openalex:" + "|".join(ids)
        else:
            condition = "cites:" + work["id"].split("/")[-1]
        return [oa_row(x) for x in get(OA, filter=condition, per_page=n)["results"]]

    def s2():
        field = "citedPaper" if backward else "citingPaper"
        data = get(f"{S2}/DOI:{suffix}/{direction}", limit=n, fields=FIELDS)
        return [s2_row(x[field]) for x in data["data"] if x.get(field)]

    def cr():
        refs = get(CR + "/" + suffix)["message"].get("reference", [])
        return [row("Crossref", x.get("article-title") or x.get("unstructured") or x["DOI"],
                    x.get("year"), x["DOI"]) for x in refs if x.get("DOI")][:n]

    def oc():
        records = get(f"https://api.opencitations.net/index/v2/{direction}/doi:{suffix}")
        hits = []
        for record in records:
            ids = record.get("cited" if backward else "citing", "").split()
            target = next((doi_of(x) for x in ids if x.startswith("doi:")), "")
            if target:
                hits.append(row("OpenCitations", target, doi=target))
            if len(hits) >= n:
                break
        return hits

    providers = {"OpenAlex": oa, "Semantic Scholar": s2, "OpenCitations": oc}
    if backward:
        providers["Crossref"] = cr
    return providers
