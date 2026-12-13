"""单层练习目录。这里不执行用户或模型生成的代码。"""
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from .registry import tool

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "data" / "workspace"


def checked_path(path):
    if not re.fullmatch(r"[\w-]{1,80}\.(txt|md|py|json|csv)", path):
        raise ValueError("仅允许工作区内的简单文件名，支持 txt、md、py、json、csv")
    target = WORK / path
    if target.is_reserved() or target.is_symlink() or target.resolve() != target:
        raise ValueError("拒绝保留名、链接或重定向路径")
    if target.exists() and (not target.is_file() or target.stat().st_nlink != 1):
        raise ValueError("只允许普通文件")
    return target


@tool
def read_file(path: str):
    """按文件名读取 data/workspace 中的 UTF-8 文本，最多 8000 字节。"""
    target = checked_path(path)
    with target.open("rb") as f:
        raw = f.read(8001)
    if len(raw) > 8000:
        raise ValueError("文件过大，请先摘录")
    return raw.decode("utf-8-sig")


@tool
def write_file(path: str, content: Annotated[str, Field(max_length=8000)]):
    """经用户确认后在 data/workspace 创建 UTF-8 文本文件，不覆盖已有文件。"""
    target = checked_path(path)
    if len(content.encode()) > 8000:
        raise ValueError("内容超过 8000 字节")
    if WORK.parent.resolve() != WORK.parent or WORK.resolve() != WORK:
        raise ValueError("工作目录不能是链接")
    WORK.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="") as f:
        f.write(content)
    return {"created": path}


@tool
def run_command(cmd: Literal["python --version", "demo_experiment"],
                timeout: Annotated[int, Field(ge=1, le=15)] = 5):
    """查询 Python 版本或运行内置演示实验（固定样本计算 MAE），超时单位秒。"""
    commands = {
        "python --version": [sys.executable, "-I", "--version"],
        "demo_experiment": [sys.executable, "-I", "-S", "-c",
                            "print('demo MAE:', sum(abs(x-y) for x,y in [(2,3),(4,6)])/2)"],
    }
    WORK.mkdir(parents=True, exist_ok=True)
    if WORK.resolve() != WORK:
        raise ValueError("工作目录不能是链接")
    try:
        proc = subprocess.run(commands[cmd], cwd=WORK, timeout=timeout,
                              env={k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ},
                              capture_output=True, text=True, shell=False)
    except subprocess.TimeoutExpired:
        raise TimeoutError("命令超时，已停止") from None
    return {"exit_code": proc.returncode, "output": (proc.stdout + proc.stderr).strip()[:1000]}


@tool
def get_experiment_result(experiment_id: str):
    """查询模拟实验编号，仅 EXP001 有示例结果，不代表真实训练。"""
    if experiment_id != "EXP001":
        raise ValueError("没有该实验记录")
    return {"experiment_id": experiment_id, "MAE": 19.52, "RMSE": 31.20, "simulated": True}
