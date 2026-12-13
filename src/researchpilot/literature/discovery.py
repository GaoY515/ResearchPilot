"""多索引并行检索，按来源保留失败信息和候选覆盖范围。"""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import re
import time
from urllib.error import HTTPError

from . import sources

_cooldown = {}


def collect(providers):
    papers, coverage = [], {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {}
        for name, fetch in providers.items():
            if time.monotonic() < _cooldown.get(name, 0):
                coverage[name] = "限流冷却中"
            else:
                jobs[name] = pool.submit(fetch)
        for name, job in jobs.items():
            try:
                records = job.result()
                coverage[name] = len(records)
                papers.extend(records)
            except HTTPError as error:
                error.close()
                coverage[name] = f"HTTP {error.code}"
                if error.code == 429:
                    delay = (error.headers or {}).get("Retry-After", "60")
                    _cooldown[name] = time.monotonic() + max(60, int(delay) if delay.isdigit() else 60)
            except Exception as error:
                coverage[name] = str(error)[:140] if name == "arXiv" and str(error).startswith("arXiv") else type(error).__name__
    return papers, coverage


def norm(title):
    return re.sub(r"[\W_]", "", title.casefold())


def equivalent(a, b):
    if a["doi"] and a["doi"] == b["doi"]:
        return True
    if a["arxiv_id"] and re.sub(r"v\d+$", "", a["arxiv_id"]) == re.sub(r"v\d+$", "", b["arxiv_id"]):
        return True
    if a["doi"] and b["doi"] and all(not x["doi"].startswith("10.48550/arxiv.") for x in (a,b)):
        return False
    key = norm(a["title"])
    return len(key) >= 12 and key == norm(b["title"])


def merge(records):
    unique = []
    for item in records:
        if not item["title"] or not item["url"]:
            continue
        match = next((p for p in unique if equivalent(p, item)), None)
        if not match:
            unique.append({**item, "sources": list(item["sources"])})
            continue
        match["sources"] = sorted(set(match["sources"] + item["sources"]))
        if item["doi"] and (not match["doi"] or match["doi"].startswith("10.48550/arxiv.")):
            match.update(doi=item["doi"], url=item["url"])
        if len(item["abstract"]) > len(match["abstract"]):
            match["abstract"] = item["abstract"]
        if match["title"].lower() == match["doi"] and item["title"]:
            match["title"] = item["title"]
        match["arxiv_id"] = match["arxiv_id"] or item["arxiv_id"]
        match["year"] = match["year"] or item["year"]
        if "note" in item:
            match["note"] = item["note"]
    return unique


def relevance(p, query):
    terms = set(re.findall(r"[a-z0-9]+", query.lower())) - {"a", "of", "in", "and", "the", "for"}
    if not terms:
        return 0
    title = p["title"].lower()
    words = set(re.findall(r"[a-z0-9]+", title))
    body = set(re.findall(r"[a-z0-9]+", p["abstract"].lower()))
    score = (len(terms & words) + 0.25 * len((terms - words) & body)) / len(terms)
    if norm(query) in norm(title):
        score += 1
    return score


def discover(query, limit=5, year=None, latest=False, alternatives=()):
    query = query.strip()
    if not query or not re.search(r"[a-zA-Z0-9]", query):
        raise ValueError("请输入英文关键词或模型原名")
    variants = list(dict.fromkeys([query] + [q.strip() for q in alternatives if q.strip()]))[:3]
    records, coverage = [], []
    for term in variants:
        batch, status = collect({name: partial(fn, term, 5, year, latest)
                                 for name, fn in sources.SEARCH.items()})
        records.extend(p for p in batch if not year or p["year"] == year)
        coverage.append({"query": term, "sources": status})
    ranked = []
    for p in merge(records):
        score = max(relevance(p, term) for term in variants)
        if any("traffic" in q.lower() for q in variants) and not any(
            w in query.lower() for w in ("air traffic", "network traffic", "mobile", "noise", "cellular")
        ) and re.search(r"\b(air traffic|mobile traffic|network traffic|traffic noise|cellular traffic)\b",
                        p["title"], re.I):
            continue
        if score < 0.35:
            continue
        if len(query.split()) == 1 and len(variants) == 1 and norm(query) not in norm(p["title"] + p["abstract"]):
            continue
        rank = ((p["year"] or 0) if latest else 0, score, relevance(p, query),
                bool(p["abstract"]), len(p["sources"]))
        ranked.append((rank, p))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return {"coverage": coverage, "papers": [p for _, p in ranked[:limit]]}


def trace_doi(doi, direction="references", limit=5):
    doi = sources.doi_of(doi)
    if not doi or direction not in ("references", "citations"):
        raise ValueError("请指定合法 DOI 和引文方向")
    rows, status = collect(sources.links(doi, direction, limit))
    return {"direction": direction, "coverage": status,
            "papers": [p for p in merge(rows) if p["doi"] != doi][:limit]}


def compact(report):
    return {**report, "papers": [{**p, "abstract": p["abstract"][:250]} for p in report["papers"]]}
