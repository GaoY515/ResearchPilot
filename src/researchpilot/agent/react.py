"""有界 ReAct 循环。每个任务独立保存动作和观察，跨轮只带近期对话。"""
import json
from dataclasses import dataclass, field
from typing import Callable

from ..tool_chat import SYSTEM
from ..tools import descriptions, dispatch

RULES = """
本机真实训练历史用 experiment_history，区别于 EXP001 模拟查询。仅在明确要求训练时用 run_lstm，每次任务最多一次，报告验证集指标，不把模拟数据当真实科研结果。
相互依赖的操作必须分轮执行。
普通论文搜索不入库。用户明确要求精读、入库或基于全文调研时，先搜索再选择最多两篇相关论文，使用返回的精确版本 ID 调用 index_paper，成功后用英文问题调用 search_library。已有知识库优先直接检索，按原文标注 arXiv ID、PDF 页和证据，区分原文事实与新假设。不要声称读过未检索的内容。收到结果后再决定下一步，满足需求即回答。
找不到论文时先尝试原名或更短的关键词。遇到失败可换策略，不能反复做同一件事。
用户拒绝写入就停止写入。只有看到工具返回 created 才能说保存成功。
只汇报可核实的事实和未完成部分。不要输出内部思考。"""


def observation(result, limit):
    raw = json.dumps(result, ensure_ascii=False, default=str)
    if len(raw) <= limit:
        return raw
    # 截断后仍是有效 JSON，避免把半截列表当作完整结果。
    return json.dumps({"truncated": True, "preview": raw[:(limit - 64) // 2]},
                      ensure_ascii=False)


@dataclass
class ReActAgent:
    client: object
    max_steps: int = 6
    max_calls: int = 8
    result_limit: int = 6000
    approve: Callable | None = None
    trace: Callable = print
    events: list = field(default_factory=list, init=False)
    stop_reason: str = field(default="", init=False)

    def _stop(self, reason, answer):
        self.stop_reason = reason
        self.trace(f"[结束] {reason}")
        return answer

    def run(self, task: str, history=()):
        self.events.clear()
        self.stop_reason = ""
        if self.result_limit < 128 or self.max_steps < 1 or self.max_calls < 1:
            raise ValueError("请检查步数、调用数和结果长度上限")
        messages = [{"role": "system", "content": SYSTEM + RULES}]
        for msg in history[-8:]:
            if msg["role"] in ("user", "assistant"):
                messages.append({"role": msg["role"], "content": msg["content"][:2000]})
        messages.append({"role": "user", "content": task})
        specs = descriptions()
        seen = set()
        for step in range(1, self.max_steps + 1):
            self.trace(f"[步骤 {step}/{self.max_steps}]")
            try:
                reply = self.client.chat_message(messages, tools=specs, tool_choice="auto",
                                                 timeout=45)
            except Exception as exc:
                return self._stop("model_error", f"模型请求失败（{type(exc).__name__}），请核对已执行的工具。")
            calls = reply.tool_calls or []
            if not calls:
                if not reply.content:
                    return self._stop("empty", "模型没有返回答案。")
                return self._stop("answer", reply.content)
            if len(calls) > 3 or len(self.events) + len(calls) > self.max_calls:
                return self._stop("call_limit", "超出工具次数限制，本批未执行。")
            messages.append(reply.model_dump(exclude_none=True))
            for call in calls:
                name, raw = call.function.name, call.function.arguments
                try:
                    key = (name, json.dumps(json.loads(raw), sort_keys=True))
                except ValueError:
                    key = (name, raw)
                self.trace(f"[tool_calls] {name} {ascii(raw)[:180]}")
                if name == "run_lstm" and any(e["tool"] == name for e in self.events):
                    result = {"error": "每个任务最多一次训练请求"}
                elif key in seen:
                    result = {"error": "本任务已执行相同请求，请使用已有结果或更换策略"}
                else:
                    seen.add(key)
                    result = dispatch(name, raw, self.approve)
                    if 'error' not in result and name in ('write_file', 'change_operator', 'index_paper', 'run_lstm'):
                        seen.clear()
                body = observation(result, self.result_limit)
                self.events.append({"step": step, "tool": name, "id": call.id,
                                    "ok": "error" not in result})
                self.trace("[tool] " + body[:300])
                if result.get("error") in ("用户未确认写入", "用户未确认训练"):
                    return self._stop("denied", "已取消操作，停止本次任务。")
                messages.append({"role": "tool", "tool_call_id": call.id, "content": body})
        return self._stop("step_limit", "已达到模型步数上限，任务尚未确认完成，请检查执行记录。")
