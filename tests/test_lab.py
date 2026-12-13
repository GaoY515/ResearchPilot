import json
import subprocess
from unittest.mock import Mock

import pytest
from filelock import FileLock
from pydantic import ValidationError

from researchpilot.lab import runner
from researchpilot.tools import dispatch, lab_tools


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "LAB", tmp_path / "lab")
    return runner.LAB


def score(mae):
    return runner.Result(val_mae=mae, val_rmse=mae+1, device="cpu",
                         free_mb=None, gpu=None, torch_version="mock")


def test_versions_recover_from_failure(lab, monkeypatch):
    main = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=runner.ROOT)
    stub = Mock(side_effect=[score(3), score(2), score(5),
                             subprocess.TimeoutExpired("train", 1), RuntimeError("failed")])
    monkeypatch.setattr(runner, "train", stub)
    base = runner.run_experiment()
    better = runner.run_experiment(hidden=32)
    assert better["parent"] == base["revision"] and better["status"] == "kept"
    worse = runner.run_experiment(hidden=8)
    assert worse["status"] == "reverted" and worse["val_mae"] == 5
    assert runner.run_experiment()["status"] == "timeout"
    failed = runner.run_experiment()
    assert failed["status"] == "failed" and failed["val_mae"] is None
    assert failed["config"]["hidden"] == 32 and len(runner.history()) == 5
    assert runner.git("rev-parse", "best") == better["revision"]
    assert json.loads(runner.git("show", "best:config.json"))["hidden"] == 32
    assert main == subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=runner.ROOT)


def test_direct_model_edit(lab, monkeypatch, tmp_path):
    import shutil
    template = tmp_path / "source"
    shutil.copytree(runner.SOURCE, template)
    monkeypatch.setattr(runner, "SOURCE", template)
    monkeypatch.setattr(runner, "train", Mock(side_effect=[score(3), score(4)]))
    before = runner.run_experiment()
    with (template / "model.py").open("a", encoding="utf-8") as stream:
        stream.write("\n# candidate\n")
    after = runner.run_experiment(use_template=True)
    assert after["status"] == "reverted"
    assert "# candidate" in runner.git("show", after["revision"] + ":model.py")
    assert runner.git("rev-parse", "best") == before["revision"]
    with (template / "evaluate.py").open("a", encoding="utf-8") as stream:
        stream.write("\n# changed\n")
    with pytest.raises(ValueError, match="协议"):
        runner.run_experiment(use_template=True)


def test_authorization(monkeypatch):
    fake = Mock(return_value={"status": "kept"})
    monkeypatch.setattr(lab_tools, "run_experiment", fake)
    assert "error" in dispatch("run_lstm", "{}")
    assert "error" in dispatch("run_lstm", '{"hidden":999}', lambda _: True)
    fake.assert_not_called()
    assert dispatch("run_lstm", '{"hidden":16}', lambda _: True)["result"]["status"] == "kept"
    fake.assert_called_once()


def test_busy(lab):
    lab.mkdir()
    with FileLock(str(lab / "runner.lock")):
        with pytest.raises(ValueError, match="已有训练"):
            runner.run_experiment()


def test_invalid_metric_and_missing_artifact(tmp_path, monkeypatch):
    result = score(2).model_dump()
    result["val_mae"] = float("nan")
    with pytest.raises(ValidationError):
        runner.Result.model_validate(result)
    monkeypatch.setattr(subprocess, "run", Mock(return_value=Mock(returncode=0)))
    with pytest.raises(FileNotFoundError):
        runner.train(tmp_path, "auto", 5)


@pytest.mark.parametrize("options", [{"timeout": 0}, {"timeout": 601}, {"device": "unknown"}])
def test_invalid_args(lab, options):
    with pytest.raises(ValueError):
        runner.run_experiment(**options)
