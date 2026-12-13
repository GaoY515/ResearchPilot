"""聊天工具只操作用户选中的项目。归档与切换项目留给本地命令。"""

from typing import Annotated

from pydantic import Field

from .registry import tool
from ..literature.library import PROJECT, catalog, index, retrieve


@tool
def index_paper(paper_id: str):
    """将选中的公开 arXiv 论文下载、解析并存入当前项目。只传数字 ID 含版本，如 2301.06650v3。"""
    return index(PROJECT.get(), paper_id)


@tool
def list_papers():
    """列出当前项目内已有论文编号及状态。"""
    return catalog(PROJECT.get())[:100]


@tool
def search_library(query: Annotated[str, Field(min_length=1, max_length=400)],
                   paper_id: str | None = None):
    """按英文研究问题检索当前项目已入库的原文，可限定论文编号，返回页码和摘录。"""
    hits = retrieve(PROJECT.get(), query, 4, paper_id)
    return [{**h, "text": h["text"][:1100]} for h in hits]
