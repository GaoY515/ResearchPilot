"""阶段 1 · 第 1 步：最朴素的多轮聊天。

要点：大模型本身没有记忆。"记得上文"是因为我们每一轮
都把完整的 messages 列表（全部历史）重新发给它。

运行：.venv\\Scripts\\python scripts\\chat_v1_basic.py   输入 exit 退出
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ["LLM_BASE_URL"])
MODEL = os.environ["LLM_MODEL"]

# system 消息：给模型的"人设"和规则，只在开头放一次
messages = [{"role": "system", "content": "你是一个科研助手，回答简洁。"}]

while True:
    user_input = input("\n你：").strip()
    if user_input == "exit":
        break
    if not user_input:
        continue

    # ① 把用户的话加入历史
    messages.append({"role": "user", "content": user_input})

    # ② 把【完整历史】发给模型
    resp = client.chat.completions.create(model=MODEL, messages=messages)
    answer = resp.choices[0].message.content
    print(f"助手：{answer}")

    # ③ 把模型的回答也加入历史 —— 注释掉这一行，模型就会"失忆"
    messages.append({"role": "assistant", "content": answer})

print(f"\n本次对话共 {len(messages)} 条消息")
