"""执行一次真实模型请求与本地模拟工具的往返。"""
from researchpilot.llm import LLMClient
from researchpilot.tool_chat import SYSTEM, ask


if __name__ == "__main__":
    client = LLMClient()
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "请调用工具查询模拟实验 EXP001 的 MAE 和 RMSE。"}]
    print(ask(client, messages))
    print(client.usage.summary())
