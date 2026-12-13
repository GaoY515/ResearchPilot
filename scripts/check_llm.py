"""ResearchPilot 阶段 0 连通性测试：确认 API Key 能用。

运行：.venv\\Scripts\\python scripts\\check_llm.py
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # 从项目根目录的 .env 读取配置

client = OpenAI(
    api_key=os.environ["LLM_API_KEY"],
    base_url=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com"),
)

resp = client.chat.completions.create(
    model=os.environ.get("LLM_MODEL", "deepseek-chat"),
    messages=[{"role": "user", "content": "用一句话介绍你自己"}],
)

print("模型回答：", resp.choices[0].message.content)
print("本次消耗 token：", resp.usage.total_tokens)
