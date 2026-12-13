"""两篇公开论文的端到端示例。最后一步会调用已配置的大模型。"""
import json

from researchpilot.literature.library import DATA, index, retrieve
from researchpilot.literature.research import propose, render
from researchpilot.llm import LLMClient

if __name__ == "__main__":
    project = "交通预测示例"
    for paper in ("2301.06650v3", "2410.19192v3"):
        print(index(project, paper), flush=True)
    hits = retrieve(project, "traffic forecasting error modeling dynamic regression "
                    "spatial temporal correlation topology evolution adaptive learning", 8)
    if not hits:
        raise SystemExit("示例论文已归档，请先恢复")
    client = LLMClient()
    ideas = propose(client, "交通流预测如何适应道路拓扑变化与时序误差？给出五个能独立验证的改进方案。", hits)
    folder = DATA / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "traffic-demo.json").write_text(
        json.dumps(ideas, indent=2, ensure_ascii=False), encoding="utf-8")
    print(render(ideas))
    print(client.usage.summary())
