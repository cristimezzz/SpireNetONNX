from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
from test_release import upstream

from spirenet_onnx import pipeline
from spirenet_onnx.validation import compare, ranking


def test_near_tie_with_mask():
    ref = np.array([[1, 1.000001, -np.inf]])
    out = np.array([[1.000001, 1, -np.inf]])
    assert compare("logits", ref, out)["max_abs"] < 1e-5
    assert ranking(ref, out)["warning"]


@pytest.mark.parametrize(
    "out", [[1, 2, 0], [1, 2, np.nan], [1, 2, np.inf], [1, 2.001, -np.inf]]
)
def test_invalid_or_changed_mask(out):
    with pytest.raises(ValueError):
        compare("logits", np.array([1.0, 2.0, -np.inf]), np.asarray(out, dtype=float))


def test_no_infinity_in_value():
    with pytest.raises(ValueError):
        compare("value", np.array([-np.inf]), np.array([-np.inf]))


def test_restore_on_rename_failure(tmp_path, monkeypatch):
    stage = tmp_path / "work" / "new"
    stage.mkdir(parents=True)
    output = tmp_path / "v2.2"
    output.mkdir()
    old = output / "ironclad.onnx"
    old.write_text("saved")
    rename = Path.rename

    def fail(self, dest):
        if self == stage:
            raise PermissionError
        return rename(self, dest)

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(PermissionError):
        pipeline.publish(stage, output)
    assert old.read_text() == "saved"


def test_batch_failure_then_repeat(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline.release, "latest", upstream)
    monkeypatch.setattr(pipeline.download, "cached", lambda *args: args[1])
    monkeypatch.setattr(pipeline.advisor, "adapter", lambda cache: nullcontext(None))
    fail = False

    def convert(source, path, target, role):
        if fail and role == "defect":
            raise ValueError("unsupported checkpoint")
        target.write_text("new" if fail else "initial")

    monkeypatch.setattr(pipeline, "_export", convert)
    output = pipeline.run(tmp_path)
    assert pipeline.run(tmp_path) == output
    assert len(list(output.glob("*.onnx"))) == 6
    fail = True
    with pytest.raises(ValueError, match="unsupported checkpoint"):
        pipeline.run(tmp_path)
    assert (output / "ironclad.onnx").read_text() == "initial"
    assert list(output.parent.iterdir()) == [output]


def test_failed_single_conversion_preserves_file(monkeypatch, tmp_path):
    weights = tmp_path / "local.pt"
    weights.touch()
    output = tmp_path / "model.onnx"
    output.write_text("previous")
    monkeypatch.setattr(pipeline.advisor, "adapter", lambda cache: nullcontext(None))

    def fail(source, path, staged):
        staged.write_text("partial")
        raise ValueError("invalid weights")

    monkeypatch.setattr(pipeline, "_export", fail)
    with pytest.raises(ValueError, match="invalid weights"):
        pipeline.convert(weights, output)
    assert output.read_text() == "previous"
