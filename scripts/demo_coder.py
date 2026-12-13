"""固定五个对照实验，使用同一版本，各自仅一个允许的候选。"""
import json
from researchpilot.agent.coder import run_coder
from researchpilot.lab import runner
from researchpilot.lab.patches import LAYERS, HEADS, READOUTS
from researchpilot.llm import LLMClient

CASES = [
    ("将单层 LSTM 改为单层 GRU", LAYERS[2]),
    ("将单层 LSTM 改为双层 LSTM", LAYERS[1]),
    ("在线性预测头前加 LayerNorm", HEADS[1]),
    ("在线性预测头前加 0.2 的 Dropout", HEADS[2]),
    ("将最后一步读出改为对时间维均值池化", READOUTS[1]),
]


def main():
    client = LLMClient()
    base = runner.git("rev-parse", "best")
    for task, expected in CASES:
        def matches(diff):
            added = [line[1:].strip() for line in diff.splitlines()
                     if line.startswith("+") and not line.startswith("+++")]
            return added == [expected]

        result = run_coder(client, task, matches, compare_only=True)
        print(json.dumps({"task": task, **result}, ensure_ascii=False), flush=True)
        if runner.git("rev-parse", "best") != base:
            raise RuntimeError("基线发生变化，终止对照实验")


if __name__ == "__main__":
    main()
