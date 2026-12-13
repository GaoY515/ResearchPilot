"""只在本演示进程中注册修错工具。可修改项仅限单个算术运算符。"""
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from researchpilot.agent import ReActAgent
from researchpilot.llm import LLMClient
from researchpilot.tools import tool


def register_demo(directory):
    path = Path(directory) / "demo.py"

    def source(op):
        return f"def add(a, b):\n    return a {op} b\n\nassert add(5, 2) == 7\nassert add(-1, 3) == 2\n"

    path.write_text(source("-"), encoding="utf-8")

    @tool
    def check_add():
        """运行演示脚本并返回源代码、测试状态与报错。"""
        code = path.read_text(encoding="utf-8")
        if code not in [source(op) for op in "+-*/"]:
            raise ValueError("拒绝运行非模板脚本")
        proc = subprocess.run([sys.executable, "-I", "-S", "-c", code], cwd=directory,
                              capture_output=True, text=True, timeout=5,
                              env={k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ})
        return {"source": code, "passed": proc.returncode == 0, "stderr": proc.stderr[:500]}

    @tool
    def change_operator(operator: Literal["+", "-", "*", "/"]):
        """仅替换演示脚本 add 函数的运算符，并返回修改后的代码。"""
        path.write_text(source(operator), encoding="utf-8")
        return {"updated": source(operator)}

    return check_add


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check = register_demo(directory)
        agent = ReActAgent(LLMClient())
        print(agent.run("先单独调用 check_add 检查演示脚本，失败则用 change_operator 修复，"
                        "下一轮再次调用 check_add 复测，通过后再汇报。"))
        if not check()["passed"]:
            raise SystemExit("独立复测失败")
        print("独立复测通过。演示临时目录将在退出时清理。")
