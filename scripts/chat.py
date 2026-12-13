"""默认模式支持工具。/plain 切回阶段一流式聊天。"""
import json

from researchpilot.agent import ReActAgent
from researchpilot.agent.coder import run_coder
from researchpilot.literature.cli import HELP, command
from researchpilot.llm import LLMClient
from researchpilot.tool_chat import SYSTEM, ask


def confirm(args):
    if "training" in args:
        print("真实训练模拟数据 LSTM，最多 600 秒，参数留空时继承最佳版本：", args["training"])
        return input("输入 yes 启动本次训练，其他输入取消：").strip() == "yes"
    print("请求新建文件（不会覆盖）：", repr(args["path"]))
    print("内容：", repr(args["content"]))
    return input("输入 yes 确认，其他输入取消：").strip() == "yes"


def confirm_diff(diff):
    print(diff)
    return input("输入 yes 运行这份候选，指标改善会更新本地 best，其他输入取消：").strip() == "yes"


def main():
    client = LLMClient()
    messages = [{"role": "system", "content": SYSTEM}]
    mode = "/react"
    agent = ReActAgent(client, approve=confirm)
    help_text = "/code 修改要求（发送最佳 model.py 至模型）\n/react 多步模式  /tools 单轮工具  /plain 普通流式  /history 历史  /usage 用量  /clear 清空对话  exit 退出\n" + HELP
    print("ResearchPilot | ReAct 多步模式。工具返回的文件和实验记录会发送给模型，请仅放置公开练习资料。")
    print(help_text)
    while True:
        try:
            question = input("\n你：").strip()
            if not question:
                continue
            if question == "exit":
                break
            if question == "/code" or question.startswith("/code "):
                task = question[5:].strip()
                result = run_coder(client, task, confirm_diff)
                print(json.dumps(result, ensure_ascii=False, indent=2))
                continue
            if command(question, messages, client):
                continue
            if question == "/help":
                print(help_text)
            elif question == "/history":
                print(json.dumps(messages, ensure_ascii=False, indent=2))
            elif question == "/usage":
                print(client.usage.summary())
            elif question == "/clear":
                del messages[1:]
                print("已清空本次对话。")
            elif question in ("/react", "/tools", "/plain"):
                mode = question
                print("模式：", mode)
            else:
                user = {"role": "user", "content": question}
                pending = [*messages, user]
                if mode == "/react":
                    answer = agent.run(question, history=messages[1:])
                    print("助手：", answer)
                elif mode == "/tools":
                    answer = ask(client, pending, confirm)
                    print("助手：", answer)
                else:
                    print("助手：", end="", flush=True)
                    pieces = []
                    for piece in client.chat_stream(pending):
                        print(piece, end="", flush=True)
                        pieces.append(piece)
                    print()
                    answer = "".join(pieces)
                messages.extend([user, {"role": "assistant", "content": answer}])
        except (EOFError, KeyboardInterrupt):
            break
        except ValueError as exc:
            print("请检查参数：", str(exc)[:200])
        except Exception as exc:
            print(f"请求失败：{type(exc).__name__}。请核对工具执行记录、网络和模型配置。")
    print(client.usage.summary())


if __name__ == "__main__":
    main()
