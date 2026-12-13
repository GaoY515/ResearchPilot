"""阶段 1 · 第 2 步：流式输出。

和 v1 只有一处核心区别：stream=True。
模型不再等全部生成完才返回，而是每生成一小段（一个 chunk）就推送一次。

运行：.venv\\Scripts\\python scripts\\chat_v2_stream.py   输入 exit 退出
"""
import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ["LLM_BASE_URL"])
MODEL = os.environ["LLM_MODEL"]

messages = [{"role": "system", "content": "你是一个科研助手，回答简洁。"}]

while True:
    user_input = input("\n你：").strip()
    if user_input == "exit":
        break
    if not user_input:
        continue
    messages.append({"role": "user", "content": user_input})

    start = time.time()
    first_chunk_at = None

    # stream=True：返回的不是一个完整回答，而是一个可以逐个遍历的"流"
    stream = client.chat.completions.create(model=MODEL, messages=messages, stream=True)

    print("助手：", end="", flush=True)
    pieces = []
    for chunk in stream:
        delta = chunk.choices[0].delta.content  # 这一小段新增的文字
        if delta:
            if first_chunk_at is None:
                first_chunk_at = time.time() - start
            print(delta, end="", flush=True)  # flush=True：立刻显示，不要攒着
            pieces.append(delta)

    # 流结束后，把所有小段拼成完整回答，照样存进历史
    answer = "".join(pieces)
    messages.append({"role": "assistant", "content": answer})

    total = time.time() - start
    print(f"\n  [首字延迟 {first_chunk_at:.2f}s / 总耗时 {total:.2f}s]")
