"""统一的大模型客户端。

后面所有 Agent（文献调研员、实验员、分析员……）都通过这个类调用模型，
所以"换模型、重试、记账、结构化输出"这些事只需要在这里写一次。
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TypeVar

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

# DeepSeek 官方价格（元 / 百万 token），只用于估算花费；换模型时改这里
PRICE_PER_M_INPUT = 2.0
PRICE_PER_M_OUTPUT = 8.0


@dataclass
class UsageTracker:
    """累计记录 token 消耗。跑通宵实验时，这就是你的"电表"。"""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, usage) -> None:
        if usage is None:
            return
        self.calls += 1
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cost_yuan(self) -> float:
        return (
            self.prompt_tokens * PRICE_PER_M_INPUT
            + self.completion_tokens * PRICE_PER_M_OUTPUT
        ) / 1_000_000

    def summary(self) -> str:
        return (
            f"调用 {self.calls} 次 | 输入 {self.prompt_tokens} + 输出 {self.completion_tokens}"
            f" = {self.total_tokens} tokens | 约 {self.cost_yuan:.4f} 元"
        )


class StructuredOutputError(Exception):
    """重试多次后，模型仍然没有给出合法的结构化输出。"""


@dataclass
class LLMClient:
    model: str = ""
    temperature: float = 0.3
    usage: UsageTracker = field(default_factory=UsageTracker)

    def __post_init__(self) -> None:
        load_dotenv()
        self.model = self.model or os.environ["LLM_MODEL"]
        # 换模型供应商只需要改 .env 里的 base_url 和 model，代码不用动
        self._client = OpenAI(
            api_key=os.environ["LLM_API_KEY"],
            base_url=os.environ["LLM_BASE_URL"],
        )

    # ---------- 普通调用 ----------
    def chat(self, messages: list[dict], **kwargs) -> str:
        return self.chat_message(messages, **kwargs).content or ""

    def chat_message(self, messages: list[dict], **kwargs):
        """保留完整 assistant 消息，包含文字和 tool_calls。"""
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.pop("temperature", self.temperature),
            **kwargs,
        )
        self.usage.add(resp.usage)
        return resp.choices[0].message

    # ---------- 流式调用 ----------
    def chat_stream(self, messages: list[dict], **kwargs) -> Iterator[str]:
        """逐段产出文字。用法：for piece in client.chat_stream(msgs): print(piece, end="")"""
        stream = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.pop("temperature", self.temperature),
            stream=True,
            # 流式模式默认不返回 token 用量，要显式要求它在最后一个 chunk 里带上
            stream_options={"include_usage": True},
            **kwargs,
        )
        for chunk in stream:
            if chunk.usage:  # 最后一个 chunk：只有用量，没有文字
                self.usage.add(chunk.usage)
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    # ---------- 结构化输出 ----------
    def chat_json(self, messages: list[dict], schema: type[T], max_retries: int = 3) -> T:
        """让模型返回符合 schema 的 JSON，并校验。不合法就把错误告诉模型，让它重来。

        三道保险：
          1. 提示词里给出字段说明（JSON Schema）
          2. response_format=json_object，让 API 保证返回的是 JSON
          3. Pydantic 校验字段和类型；失败则带着错误信息重试
        """
        schema_hint = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        msgs = list(messages) + [{
            "role": "system",
            "content": f"只输出一个 JSON 对象，不要输出任何其他文字。JSON 必须符合这个 Schema：\n{schema_hint}",
        }]

        last_error = None
        for attempt in range(1, max_retries + 1):
            raw = self.chat(msgs, response_format={"type": "json_object"}, temperature=0)
            try:
                return schema.model_validate_json(raw)
            except ValidationError as e:
                last_error = e
                # 关键：不是简单重试，而是把"错在哪"告诉模型，让它针对性修正
                msgs += [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"你的输出不合法，错误如下，请修正后重新输出：\n{e}"},
                ]
        raise StructuredOutputError(f"重试 {max_retries} 次仍失败：{last_error}")
