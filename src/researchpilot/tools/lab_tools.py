"""模型只能请求固定训练任务，用户确认后才占用算力。"""
from typing import Annotated, Literal

from pydantic import Field

from .registry import tool
from ..lab import history, run_experiment


@tool
def run_lstm(lr: Annotated[float, Field(ge=0.00001, le=0.1)] | None = None,
             hidden: Annotated[int, Field(ge=2, le=128)] | None = None,
             device: Literal["auto", "cpu", "cuda"] = "auto"):
    """经用户确认后真实训练一次模拟时序 LSTM，默认继承最佳版本，lr 是学习率，hidden 是隐藏维度。"""
    return run_experiment(lr=lr, hidden=hidden, device=device)


@tool
def experiment_history(limit: Annotated[int, Field(ge=1, le=10)] = 5):
    """查本机 LSTM 真实训练历史，按时间倒序。kept 是当时刷新纪录，reverted 未提升。"""
    return history(limit)
