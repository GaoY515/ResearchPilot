"""通过 arXiv Atom API 搜论文元数据。"""
import re
import time
from typing import Annotated, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

from pydantic import Field

from .registry import tool

_last = 0.0
ATOM = "{http://www.w3.org/2005/Atom}"


def parse_feed(raw):
    root = ET.fromstring(raw)
    if root.tag != ATOM + "feed":
        raise ValueError("arXiv 响应格式异常")
    papers = []
    for item in root.findall(ATOM + "entry"):
        def field(key):
            return " ".join(item.findtext(ATOM + key, "").split())
        if field("title").lower() == "error":
            raise ValueError("arXiv 查询失败，请换关键词")
        papers.append({"title": field("title"), "url": field("id"),
                       "date": field("published")[:10], "abstract": field("summary")[:900]})
    return papers


@tool
def search_arxiv(query: Annotated[str, Field(min_length=1, max_length=150)],
                 max_results: Annotated[int, Field(ge=1, le=5)] = 3,
                 year: Annotated[int, Field(ge=1991, le=2100)] | None = None,
                 sort_by: Literal["relevance", "latest"] = "relevance"):
    """搜索 arXiv 论文标题与摘要。query 只写英文关键词，首次提交年份单独传 year，最新用 sort_by=latest。"""

    if year is not None:
        query = re.sub(rf"\b{year}\b", " ", query)
    words = re.findall(r"[A-Za-z0-9]+(?:[-.][A-Za-z0-9]+)*", query)
    if not words:
        raise ValueError("请提供英文关键词")
    # 首次使用原词。仅在临时网络错误时重试一次，保留实际检索词。
    first = " ".join(words)
    alternate = re.sub(r"\btraffic (?:flow )?prediction\b", "traffic forecasting",
                       first, flags=re.I)
    failures = []
    for keywords in (first, alternate):
        try:
            papers = _fetch(keywords.split(), max_results, year, sort_by)
            if failures:
                return {"retry_query": keywords, "first_error": failures[0], "papers": papers}
            return papers
        except HTTPError as exc:
            exc.close()
            if exc.code not in (408, 500, 502, 503, 504) or exc.headers.get("Retry-After"):
                raise ValueError(f"arXiv HTTP {exc.code}，请稍后再试") from exc
            failures.append(f"HTTP {exc.code}")
        except (TimeoutError, URLError, ConnectionError) as exc:
            reason = getattr(exc, "reason", exc)
            failures.append("连接超时" if isinstance(reason, TimeoutError) else type(reason).__name__)
    raise ValueError("arXiv 两次请求均失败：" + "，".join(failures))


def _fetch(words, max_results, year, sort_by):
    global _last
    search = " AND ".join("all:" + w for w in words)
    # 限定交通预测短语，避免 traffic、flow 分散匹配网络流量论文。
    if sort_by == "latest" and re.fullmatch(
        r"traffic (?:flow )?(?:forecasting|prediction)", " ".join(words), re.I
    ):
        terms = ("traffic flow prediction", "traffic flow forecasting", "traffic forecasting")
        search = "(" + " OR ".join(f'ti:"{term}"' for term in terms) + ")"
        search = f'({search} ANDNOT ti:"mobile traffic" ANDNOT ti:"network traffic" ANDNOT ti:"cellular traffic")'
    if year is not None:
        search += f" AND submittedDate:[{year}01010000 TO {year}12312359]"
    order = {"sortBy": "submittedDate", "sortOrder": "descending"} if sort_by == "latest" else {}
    params = urlencode({"search_query": search, **order,
                        "start": 0, "max_results": max_results})
    req = Request("https://export.arxiv.org/api/query?" + params,
                  headers={"User-Agent": "ResearchPilot/0.1 (academic search)"})
    time.sleep(max(0, 3.1 - (time.monotonic() - _last)))
    _last = time.monotonic()
    with urlopen(req, timeout=10) as response:
        papers = parse_feed(response.read(500000))
    if year is not None:
        papers = [p for p in papers if p["date"].startswith(f"{year}-")]
    if sort_by == "latest":
        papers.sort(key=lambda p: p["date"], reverse=True)
    return papers[:max_results]
