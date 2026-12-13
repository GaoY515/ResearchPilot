"""LLMClient 的离线测试：不调用真实 API，用假的 chat() 模拟模型输出。

运行：.venv\\Scripts\\python -m pytest -q
"""
import pytest
from pydantic import BaseModel

from researchpilot.llm import LLMClient, StructuredOutputError


class Point(BaseModel):
    x: int
    y: int


def make_client(monkeypatch, replies):
    """造一个 LLMClient，它的 chat() 会按顺序返回 replies，并记录每次收到的 messages。"""
    monkeypatch.setenv("LLM_API_KEY", "fake")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost")
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    client = LLMClient()
    received = []

    def fake_chat(messages, **kwargs):
        received.append(list(messages))
        return replies[len(received) - 1]

    monkeypatch.setattr(client, "chat", fake_chat)
    return client, received


def test_valid_json_first_try(monkeypatch):
    client, received = make_client(monkeypatch, ['{"x": 1, "y": 2}'])
    assert client.chat_json([], Point) == Point(x=1, y=2)
    assert len(received) == 1


def test_retry_feeds_error_back(monkeypatch):
    # 第一次缺了 y，第二次修好
    client, received = make_client(monkeypatch, ['{"x": 1}', '{"x": 1, "y": 2}'])
    assert client.chat_json([], Point) == Point(x=1, y=2)
    assert len(received) == 2
    # 第二次请求里，必须包含模型上次的错误输出 + 错误说明
    assert received[1][-2] == {"role": "assistant", "content": '{"x": 1}'}
    assert "不合法" in received[1][-1]["content"]


def test_gives_up_after_max_retries(monkeypatch):
    client, _ = make_client(monkeypatch, ["oops"] * 3)
    with pytest.raises(StructuredOutputError):
        client.chat_json([], Point, max_retries=3)
