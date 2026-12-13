from typing import Annotated, Literal
from pydantic import Field

from .registry import tool
from ..literature.discovery import compact, discover, relevance, trace_doi
from ..literature.library import PROJECT
from ..literature.survey import shelf

Limit = Annotated[int, Field(ge=1, le=5)]


@tool
def search_papers(query: Annotated[str, Field(min_length=1, max_length=120)],
                  max_results: Limit = 5,
                  year: Annotated[int, Field(ge=1900, le=2100)] | None = None,
                  latest: bool = False):
    """默认论文搜索工具。并行查五个索引。查询模型名时只填原名，其他用英文关键词。"""
    return compact(discover(query, max_results, year, latest))


@tool
def trace_citations(doi: str, direction: Literal["references", "citations"], max_results: Limit = 5):
    """用 DOI 追踪引文。references 查本文引用的论文，citations 查后续引用本文的论文。"""
    return compact(trace_doi(doi, direction, max_results))


@tool
def search_reading_list(query: str = ""):
    """查当前项目已收藏的论文题录和摘要，英文关键词可选。与全文向量库分开。"""
    rows = shelf(PROJECT.get())
    if query.strip():
        rows = sorted((p for p in rows if relevance(p, query) > 0),
                      key=lambda p: relevance(p, query), reverse=True)
    return compact({"papers": rows[:5]})
