from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from researchpilot.literature import discovery as d, sources as s, survey
from researchpilot.tools import dispatch


def test_merge_titles_doi_and_versions():
    a = s.row("arXiv", "A Test: Large Forecast", 2024, url="a", arxiv_id="2401.01234v1")
    b = s.row("Crossref", "A test large forecast", 2025, "10.1234/Abc", "full abstract")
    c = s.row("OpenAlex", "translated", 2025, "https://doi.org/10.1234/abc")
    merged = d.merge([a, b, c, {**a, "arxiv_id": "2401.01234v2"}])
    assert len(merged) == 1
    assert merged[0]["doi"] == "10.1234/abc" and merged[0]["arxiv_id"]
    assert len(merged[0]["sources"]) == 3
    assert len(d.merge([b, {**b, "doi": "10.1234/other"}])) == 2


def test_fallback_and_rate_limit(monkeypatch):
    blocked = Mock(side_effect=HTTPError("url", 429, "busy", {}, None))
    ok = Mock(return_value=[s.row("A", "SurfFold", 2025, "10.1234/test"),
                            s.row("A", "Unrelated", 2025, "10.1234/other")])
    monkeypatch.setattr(d, "_cooldown", {})
    monkeypatch.setattr(s, "SEARCH", {"A": ok, "B": blocked, "C": lambda *a: []})
    result = d.discover("SurfFold")
    assert result["coverage"][0]["sources"] == {"A": 2, "B": "HTTP 429", "C": 0}
    assert [p["title"] for p in result["papers"]] == ["SurfFold"]
    assert not d.discover("SurfFold", year=2026)["papers"]
    blocked.assert_called_once()


def test_alternative_and_order(monkeypatch):
    def search(query, *args):
        if query == "primary":
            return []
        return [s.row("A", "Forecast " + str(y), y, f"10.1234/{y}") for y in [2020, 2025]]
    monkeypatch.setattr(s, "SEARCH", {"demo": search})
    report = d.discover("primary", latest=True, alternatives=["forecast"])
    assert [p["year"] for p in report["papers"]] == [2025, 2020]


def test_reference_direction(monkeypatch):
    def get(url, **kwargs):
        field = "citedPaper" if url.endswith("references") else "citingPaper"
        return {"data": [{field: {"title": field, "url": "example"}}]}
    monkeypatch.setattr(s, "get", get)
    for direction, title in [("references", "citedPaper"), ("citations", "citingPaper")]:
        provider = s.links("10.1234/abc", direction, 3)["Semantic Scholar"]
        assert provider()[0]["title"] == title
    assert "error" in dispatch("trace_citations", '{"doi":"bad","direction":"references"}')


def test_source_parsers(monkeypatch):
    row = s.oa_row({"title": "x", "abstract_inverted_index": {"second": [1], "first": [0]}})
    assert row["abstract"] == "first second"
    monkeypatch.setattr(s, "get", lambda *a, **kw: {"resultList": {"result": [
        {"id": "123", "source": "MED", "title": "abc", "pubYear": "2020"}]}})
    assert s.pmc("abc", 1, None, False)[0]["url"].endswith("/MED/123")


def test_personal_shelf(tmp_path, monkeypatch):
    monkeypatch.setattr(survey, "DATA", tmp_path)
    paper = s.row("demo", "a", 2023, "10.1234/test")
    assert survey.save("one", [paper]) == survey.save("one", [paper]) == 1
    assert survey.shelf("two") == []
    with pytest.raises(ValueError):
        survey.shelf("../x")


def test_unsupported_quotes():
    llm = Mock()
    quote = "Traffic forecasting with topology changes."
    papers = [s.row("a", "A", abstract=quote), s.row("b", "B")]
    assert survey.summarize(llm, "task", papers[1:]) == []
    llm.chat_json.assert_not_called()
    llm.chat_json.return_value = survey.Findings(findings=[
        survey.Finding(number=n, quote=q, method="m", question="future")
        for n, q in [(1, quote), (2, quote), (1, "fabricated unsupported evidence")]])
    notes = survey.summarize(llm, "task", papers)
    assert len(notes) == 1 and notes[0]["number"] == 1


def test_open_citations(monkeypatch):
    records = [{"citing": "openalex:W123 doi:10.1234/new", "cited": "doi:10.1234/old"}]
    monkeypatch.setattr(s, "get", lambda *args: records)
    assert s.links("10.1234/old", "citations", 3)["OpenCitations"]()[0]["doi"] == "10.1234/new"
    assert s.links("10.1234/new", "references", 3)["OpenCitations"]()[0]["doi"] == "10.1234/old"


def test_traffic_context(monkeypatch):
    records = [s.row("A", x, 2021, url="example") for x in
               ("Air Traffic Forecasting", "Network Traffic Forecasting", "Road Traffic Forecasting")]
    monkeypatch.setattr(s, "SEARCH", {"A": lambda *args: records})
    assert len(d.discover("traffic forecasting")["papers"]) == 1
    assert d.discover("air traffic forecasting")["papers"][0]["title"] == records[0]["title"]


def test_topic_survives_model_failure(monkeypatch):
    client = Mock()
    client.chat_json.side_effect = [survey.Plan(query="forecast", alternative="prediction"),
                                   TimeoutError()]
    paper = s.row("A", "Forecast", 2024, "10.1234/abc", "weather " * 10)
    monkeypatch.setattr(survey, "discover", lambda *args, **kwargs: {"papers": [paper]})
    report = survey.survey(client, "topic", "预测")
    assert report["papers"] and report["summary_error"] == "TimeoutError"
