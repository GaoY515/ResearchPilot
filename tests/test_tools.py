import json
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from researchpilot.tools import descriptions, dispatch, local, papers
from researchpilot.tool_chat import ask


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(local, "WORK", tmp_path / "workspace")


def test_registry():
    specs = {t["function"]["name"]: t["function"]["parameters"] for t in descriptions()}
    assert set(specs) == {"get_experiment_result", "read_file", "write_file", "run_command", "search_arxiv",
                          "index_paper", "list_papers", "search_library", "run_lstm", "experiment_history",
                          "search_papers", "trace_citations", "search_reading_list"}
    assert specs["search_arxiv"]["required"] == ["query"]
    assert specs["run_command"]["additionalProperties"] is False


@pytest.mark.parametrize("name,args", [
    ("unknown", "{}"), ("read_file", "{"), ("read_file", "{}"),
    ("get_experiment_result", '{"experiment_id":"R99"}'),
    ("search_arxiv", '{"query":"x","max_results":6}'),
    ("run_command", '{"cmd":"python --version","timeout":0}'),
    ("run_command", '{"cmd":"python --version && echo no"}'),
    ("run_command", '{"cmd":"demo_experiment","extra":1}'),
])
def test_reject(name, args):
    assert "error" in dispatch(name, args)


@pytest.mark.parametrize("path", ["../bad.py", ".env", "D:/bad.py", "folder/file.txt", "a.bat"])
def test_path(path):
    with pytest.raises(ValueError):
        local.write_file(path, "x")


def test_file():
    args = json.dumps({"path": "note.md", "content": "第一次实验"})
    assert "error" in dispatch("write_file", args)
    assert not local.WORK.exists()
    assert "result" in dispatch("write_file", args, lambda _: True)
    assert "error" in dispatch("write_file", args, lambda _: True)
    assert local.read_file("note.md") == "第一次实验"


def test_commands():
    assert "Python" in local.run_command("python --version")["output"]
    assert "1.5" in local.run_command("demo_experiment")["output"]


def test_timeout(monkeypatch):
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=subprocess.TimeoutExpired("test", 1)))
    assert "超时" in dispatch("run_command", '{"cmd":"demo_experiment"}')["error"]


def test_search(monkeypatch):
    from io import BytesIO
    xml = b"""<feed xmlns="http://www.w3.org/2005/Atom">
    <entry><title>Traffic</title><id>paper1</id><summary>sample</summary></entry></feed>"""
    fetch = Mock(return_value=BytesIO(xml))
    monkeypatch.setattr(papers, "urlopen", fetch)
    result = papers.search_arxiv("traffic forecasting")
    assert result[0]["title"] == "Traffic"
    assert "all%3Atraffic+AND+all%3Aforecasting" in fetch.call_args.args[0].full_url


def test_conversation():
    client = Mock()
    client.chat_message.return_value = SimpleNamespace(content="你好", tool_calls=None)
    assert ask(client, []) == "你好"
    client.chat.assert_not_called()


def test_roundtrip():
    client = Mock()
    reqs = [{"id": key, "type": "function", "function": {
        "name": "get_experiment_result", "arguments": json.dumps({"experiment_id": key})}}
        for key in ("EXP001", "EXP002")]
    message = Mock()
    message.tool_calls = [SimpleNamespace(id=r["id"], function=SimpleNamespace(**r["function"])) for r in reqs]
    message.model_dump.return_value = {"role": "assistant", "tool_calls": reqs}
    client.chat_message.return_value = message
    client.chat.return_value = "完成"
    assert ask(client, []) == "完成"
    history = client.chat.call_args.args[0]
    assert history[0]["tool_calls"] == reqs
    assert [m["tool_call_id"] for m in history[1:]] == ["EXP001", "EXP002"]
    assert json.loads(history[1]["content"])["result"]["MAE"] == 19.52
    assert "error" in json.loads(history[2]["content"])


def test_arxiv_fallback(monkeypatch):
    fetch = Mock(side_effect=[TimeoutError(), [{"title": "Sample"}]])
    monkeypatch.setattr(papers, "_fetch", fetch)
    result = papers.search_arxiv("traffic flow prediction")
    assert result["retry_query"] == "traffic forecasting"
    assert result["papers"][0]["title"] == "Sample"
    assert fetch.call_count == 2


def test_arxiv_rate_limit(monkeypatch):
    fetch = Mock(side_effect=papers.HTTPError("url", 429, "Busy", {}, None))
    monkeypatch.setattr(papers, "_fetch", fetch)
    assert "429" in dispatch("search_arxiv", '{"query":"traffic"}')["error"]
    assert fetch.call_count == 1


def test_year_latest(monkeypatch):
    from io import BytesIO
    from urllib.parse import parse_qs, urlsplit

    entries = "".join(f"<entry><published>{date}T00:00:00Z</published></entry>"
                      for date in ["2025-12-31", "2026-01-01", "2026-12-01"])
    xml = f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'
    fetch = Mock(return_value=BytesIO(xml.encode()))
    monkeypatch.setattr(papers, "urlopen", fetch)
    monkeypatch.setattr(papers.time, "sleep", lambda _: None)
    result = papers.search_arxiv("traffic flow prediction 2026", 2, 2026, "latest")
    assert [r["date"] for r in result] == ["2026-12-01", "2026-01-01"]
    params = parse_qs(urlsplit(fetch.call_args.args[0].full_url).query)
    assert params["sortBy"] == ["submittedDate"]
    assert params["sortOrder"] == ["descending"]
    query = params["search_query"][0]
    assert "submittedDate:[202601010000 TO 202612312359]" in query
    assert 'ti:"traffic flow prediction"' in query
    assert "all:2026" not in query


def test_invalid_search_options():
    for extra in ['"year":1980', '"sort_by":"invalid"']:
        assert "error" in dispatch("search_arxiv", '{"query":"traffic",' + extra + '}')
