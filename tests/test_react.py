import json
from types import SimpleNamespace
from unittest.mock import Mock

from researchpilot.agent import ReActAgent
from researchpilot.agent.react import observation
from researchpilot.tools import local


def response(*requests, text=None):
    calls = [dict(id=uid, type="function", function=dict(name=name, arguments=json.dumps(args)))
             for uid, name, args in requests]
    msg = Mock(content=text)
    msg.tool_calls = [SimpleNamespace(id=c["id"], function=SimpleNamespace(**c["function"]))
                      for c in calls]
    msg.model_dump.return_value = {"role": "assistant", "tool_calls": calls}
    return msg


def make(*replies, **kwargs):
    client = Mock()
    client.chat_message.side_effect = replies
    return ReActAgent(client, **kwargs)


def query(uid="r1"):
    return uid, "get_experiment_result", {"experiment_id": "EXP001"}


def test_dependent_actions(tmp_path, monkeypatch):
    monkeypatch.setattr(local, "WORK", tmp_path / "files")
    write = ("w", "write_file", {"path": "report.md", "content": "19.52"})

    def decide(messages, **kwargs):
        last = messages[-1]
        if last["role"] == "user":
            return response(query())
        result = json.loads(last["content"])["result"]
        if last["tool_call_id"] == "r1":
            assert result["MAE"] == 19.52
            return response(write)
        assert result["created"] == "report.md"
        return response(text="已保存")

    agent = make(approve=lambda args: True)
    agent.client.chat_message.side_effect = decide
    assert agent.run("查实验后写文件") == "已保存"
    assert local.read_file("report.md") == "19.52"
    assert [e["step"] for e in agent.events] == [1, 2]


def test_error_and_pairing():
    agent = make(response(("bad", "unknown", {}), query()),
                 response(text="部分成功"))
    agent.run("test")
    msgs = agent.client.chat_message.call_args.args[0]
    assert [m["tool_call_id"] for m in msgs[-2:]] == ["bad", "r1"]
    assert "error" in json.loads(msgs[-2]["content"])
    assert agent.stop_reason == "answer"


def test_retry_after_invalid_input():
    agent = make(response(("bad", "read_file", {})), response(query()), response(text="ok"))
    assert agent.run("test") == "ok"
    assert [e["ok"] for e in agent.events] == [False, True]


def test_bound_and_duplicate():
    agent = make(response(query()), response(query("r2")), max_steps=2)
    agent.run("test")
    assert agent.stop_reason == "step_limit"
    assert not agent.events[-1]["ok"]


def test_batch_limit():
    agent = make(response(query(), query("r2")), max_calls=1)
    agent.run("test")
    assert not agent.events and agent.stop_reason == "call_limit"


def test_denied():
    agent = make(response(("w", "write_file", {"path": "file.txt", "content": "x"}), query()))
    agent.run("test")
    assert agent.stop_reason == "denied" and len(agent.events) == 1


def test_model_failure_and_reset():
    agent = make(TimeoutError(), response(text="ok"))
    agent.run("first")
    assert agent.stop_reason == "model_error"
    assert agent.run("second") == "ok"
    assert len(agent.client.chat_message.call_args.args[0]) == 2


def test_truncation():
    body = observation({"result": '"\n' * 900}, 256)
    assert len(body) <= 256 and json.loads(body)["truncated"]
