from .library import archive, catalog, collection_name, index, retrieve
from .research import propose, render
from .library import PROJECT
from .discovery import discover, trace_doi
from .survey import display, save, shelf, survey

_last = {}

HELP = """/project 名称  切换项目并清空对话
/find 英文原名或关键词  多源检索    /survey 中文主题  领域调研
/refs DOI  参考文献    /cited DOI  引用本文
/save 1 2  收藏最近一次斜杠查询的题录   /reading  查看当前项目收藏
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
    elif cmd in ("/find", "/survey", "/refs", "/cited"):
        _last.pop(project, None)
        if cmd == "/find":
            result = discover(arg)
        elif cmd == "/survey":
            result = survey(client, project, arg)
        else:
            result = trace_doi(arg, "references" if cmd == "/refs" else "citations")
        _last[project] = result["papers"]
        display(result)
    elif cmd == "/save":
        indices = [int(i) for i in arg.split()]
        rows = _last.get(project, [])
        if not indices or any(i < 1 or i > len(rows) for i in indices):
            raise ValueError("请先用 /find、/survey 或引文指令查询，然后选择有效的编号")
        print("当前项目已收藏", save(project, [rows[i-1] for i in indices]), "篇")
    elif cmd == "/reading":
        _last[project] = shelf(project)
        display({"papers": _last[project]})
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
