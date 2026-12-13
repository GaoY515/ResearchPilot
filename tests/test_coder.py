from unittest.mock import Mock

import pytest

from researchpilot.agent.coder import run_coder
from researchpilot.lab import runner
from researchpilot.lab.patches import Edit, Patch, apply, LAYERS, HEADS


def patch(old=LAYERS[0], new=LAYERS[2]):
    return Patch(edits=[Edit(old=old, new=new)])


SOURCE = (runner.SOURCE / "model.py").read_text(encoding="utf-8-sig")


@pytest.mark.parametrize("candidate", [
    patch(new="print('extra')"), patch(new=HEADS[0]), patch(old=LAYERS[1]),
    Patch(edits=[*patch().edits, *patch().edits]), Patch(edits=[]),
])
def test_reject_patch(candidate):
    with pytest.raises(ValueError):
        apply(SOURCE, candidate)


def test_exact_change():
    assert apply(SOURCE, patch()) == SOURCE.replace("nn.LSTM", "nn.GRU")
    with pytest.raises(ValueError):
        apply(SOURCE + SOURCE, patch())


@pytest.fixture
def model(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "LAB", tmp_path)
    monkeypatch.setattr(runner, "git", Mock(side_effect=["best_hash", SOURCE.strip()]))
    monkeypatch.setattr(runner, "run_experiment", Mock())
    return Mock()


def test_unconfirmed_never_runs(model):
    model.chat_json.return_value = patch()
    assert run_coder(model, "test", lambda _: False)["status"] == "denied"
    runner.run_experiment.assert_not_called()


def test_max_attempts(model):
    model.chat_json.return_value = patch(new="bad")
    assert run_coder(model, "test", lambda _: True)["status"] == "repair_limit"
    assert model.chat_json.call_count == 4
    runner.run_experiment.assert_not_called()


def test_repair_then_stop_on_worse(model):
    model.chat_json.side_effect = [patch(), patch(new=LAYERS[1])]
    for key in ("first", "second"):
        (runner.LAB / "runs" / key).mkdir(parents=True)
    (runner.LAB / "runs/first/train.log").write_text("private line\nRuntimeError: shape mismatch")
    runner.run_experiment.side_effect = [{"id": "first", "status": "failed"},
                                         {"id": "second", "status": "reverted"}]
    result = run_coder(model, "test", lambda _: True)
    assert result["status"] == "reverted"
    assert len(result["attempts"]) == 2
    feedback = model.chat_json.call_args.args[0][-1]["content"]
    assert "shape mismatch" in feedback and "private line" not in feedback
    assert runner.run_experiment.call_args.kwargs["expected_base"] == "best_hash"


def test_stale_baseline(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "LAB", tmp_path / "lab")
    with pytest.raises(ValueError, match="基线"):
        runner.run_experiment(patch=patch(), expected_base="stale")
