from unittest.mock import Mock

import pytest

from researchpilot.literature import library as lib
from researchpilot.literature.cli import command
from researchpilot.literature.research import Idea, propose, verify
from researchpilot.literature.library import PROJECT
from researchpilot.tools import dispatch

PAPER = "2301.06650v3"


def test_chunks_preserve_page_and_overlap():
    words = " ".join(str(n) for n in range(300))
    rows = list(lib.chunks(["", words, "last page"], 256))
    assert [(p, i) for p, i, _ in rows] == [(2, 0), (2, 224), (3, 0)]
    assert rows[1][-1].endswith("299")


def test_bad_id_before_network():
    for paper in ("../abc", "https://example.org/x", "2101.00001v0"):
        assert "error" in dispatch("index_paper", '{"paper_id":"' + paper + '"}')


def test_switch_isolates_history():
    token = PROJECT.set("default")
    try:
        messages = [{"role": "system"}, {"role": "user"}]
        assert command("/project 交通预测", messages, None)
        assert PROJECT.get() == "交通预测"
        assert messages == [{"role": "system"}]
        with pytest.raises(ValueError):
            command("/project ../x", messages, None)
    finally:
        PROJECT.reset(token)


def test_evidence_validation():
    quote = "The method models the temporal error."
    hit = {"paper": PAPER, "ref": "r1", "page": 7, "text": quote}
    idea = Idea(hypothesis="使用误差建模", experiment="固定基线后对照", expected_effect="降低误差",
                evidence=1, quote=quote)
    fake = idea.model_copy(update={"quote": "This was never mentioned in the article."})
    rows = verify([fake, idea.model_copy(update={"evidence": 9}), idea, idea], [hit])
    assert len(rows) == 1 and rows[0]["source"].endswith("#page=7")
    model = Mock()
    assert propose(model, "task", []) == []
    model.chat_json.assert_not_called()


def test_store_lifecycle(tmp_path, monkeypatch):
    import chromadb
    import numpy as np
    from chromadb.config import Settings

    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    monkeypatch.setattr(lib, "database", lambda: client)
    pages = Mock(return_value=["first", "second"])
    monkeypatch.setattr(lib, "pages", pages)
    monkeypatch.setattr(lib, "vectors", lambda texts: np.array(
        [[1., 0.] if t == "first" else [0., 1.] for t in texts]))
    assert lib.index("a", PAPER)["chunks"] == 2
    assert lib.index("a", PAPER)["existing"]
    assert pages.call_count == 1
    assert lib.retrieve("a", "second", paper=PAPER)[0]["page"] == 2
    assert not lib.retrieve("b", "second")
    lib.archive("a", PAPER)
    assert not lib.retrieve("a", "first")
    lib.archive("a", PAPER, restore=True)
    assert lib.retrieve("a", "first")[0]["page"] == 1
