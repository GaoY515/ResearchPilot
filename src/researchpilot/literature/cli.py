from .library import archive, catalog, collection_name, index, retrieve
from .research import propose, render
from .library import PROJECT

HELP = """/project 名称  切换项目并清空对话
/library  当前项目论文   /index 编号  入库
/archive 编号  暂停检索   /restore 编号  恢复
/research 英文检索词 | 中文任务  基于本项目提出五个假设（发送检索片段给模型）"""


def command(question, messages, client):
    cmd, _, arg = question.partition(" ")
    arg = arg.strip()
    project = PROJECT.get()
    if cmd == "/project":
        if arg:
            collection_name(arg)
            PROJECT.set(arg)
            del messages[1:]
        print("当前项目：", PROJECT.get())
    elif cmd == "/library":
        print(project, catalog(project))
    elif cmd == "/index":
        print(index(project, arg))
    elif cmd in ("/archive", "/restore"):
        print(archive(project, arg, restore=cmd == "/restore"))
        del messages[1:]
    elif cmd == "/research":
        keywords, _, task = arg.partition("|")
        hits = retrieve(project, keywords, 8)
        if not hits:
            print("当前项目未找到活动论文，请先 /index 编号")
        else:
            print(render(propose(client, task.strip() or keywords, hits)))
    else:
        return False
    return True
