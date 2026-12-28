"""Export a local checkpoint or a complete upstream release."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from . import download, release
from .adapters import advisor
from .adapters.samples import probe

log = logging.getLogger(__name__)


def _export(source, weights, target, role=None):
    import torch

    from . import exporter, validation

    torch.set_num_threads(2)
    log.info("Loading %s", weights)
    model = advisor.load(source, weights, role)
    exporter.export(model.net, probe(model, 3), target)
    error = validation.validate(model, target)
    log.info("%s passed validation (max absolute error %.7g)", model.character, error)


def convert(weights: Path, output: Path):
    if weights.suffix.lower() != ".pt" or not weights.is_file():
        raise ValueError(f"Expected a .pt checkpoint: {weights}")
    if output.suffix.lower() != ".onnx":
        raise ValueError(f"Expected an .onnx destination: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=output.parent) as work,
        advisor.adapter(Path.cwd() / "cache") as source,
    ):
        staged = Path(work) / output.name
        _export(source, weights, staged)
        staged.replace(output)


def run(root: Path, data=None):
    data = release.latest() if data is None else data
    assets = release.resolve(data)
    tag = data["tag_name"]
    cache = root / "cache"
    output = root / "output" / tag
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work, advisor.adapter(cache) as source:
        stage = Path(work) / "models"
        stage.mkdir()
        for asset in assets:
            weights = download.cached(
                asset.url, cache / tag / str(asset.id) / asset.name, asset.sha256
            )
            _export(source, weights, stage / f"{asset.role}.onnx", asset.role)
        publish(stage, output)
    return output


def publish(stage: Path, output: Path):
    previous = stage.parent / "previous"
    if output.exists():
        expected = {f"{role}.onnx" for role in release.ROLES}
        if output.is_symlink() or any(
            item.name not in expected or not item.is_file() for item in output.iterdir()
        ):
            raise FileExistsError(f"Unexpected files in {output}")
        output.rename(previous)
    try:
        stage.rename(output)
    except BaseException:
        if previous.exists():
            previous.rename(output)
        raise
