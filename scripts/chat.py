"""阶段 1 最终版：基于 LLMClient 的多轮流式聊天。

对比 chat_v1 / chat_v2：连接、流式、记账的细节都藏进了 LLMClient，
这里只剩"对话逻辑"本身。

运行：.venv\\Scripts\\python scripts\\chat.py
命令：exit 退出 | /history 查看发送给模型的完整列表 | /usage 查看花费
"""
import json

from researchpilot.llm import LLMClient

client = LLMClient()
messages = [{"role": "system", "content": "你是一个科研助手，回答简洁。"}]

while True:
    user_input = input("\n你：").strip()
    if user_input == "exit":
        break
    if user_input == "/history":
        print(json.dumps(messages, ensure_ascii=False, indent=2))
        continue
    if user_input == "/usage":
        print(client.usage.summary())
        continue
    if not user_input:
        continue

    messages.append({"role": "user", "content": user_input})

    print("助手：", end="", flush=True)
    pieces = []
    for piece in client.chat_stream(messages):
        print(piece, end="", flush=True)
        pieces.append(piece)
    messages.append({"role": "assistant", "content": "".join(pieces)})

print(f"\n{client.usage.summary()}")
