"""Pinned upstream source, extracted into a fresh private working directory."""

import sys
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

from ..download import cached

VERSION = "v1.7.4"
COMMIT = "5ee19efb6a881a64a13aa5c5f99d633559843925"
SHA256 = "88e283b26c6b8b1424bd7f91263566fb117aca7e2be2294e4f085ee68247b37b"
URL = f"https://codeload.github.com/YuuLuo/spire-advisor/zip/refs/tags/{VERSION}"


@contextmanager
def adapter(cache: Path):
    archive = cached(URL, cache / "advisor.zip", SHA256)
    with tempfile.TemporaryDirectory(dir=cache) as work:
        with zipfile.ZipFile(archive) as z:
            if z.comment != COMMIT.encode():
                raise ValueError("Unexpected SpireAdvisor commit")
            root = "spire-advisor-" + VERSION[1:] + "/"
            for item in z.namelist():
                if (
                    item.startswith((root + "server/", root + "vocab/"))
                    or item == root + "LICENSE"
                ):
                    z.extract(item, work)
        server = Path(work) / root / "server"
        sys.path.insert(0, str(server))
        try:
            import infer

            if Path(infer.__file__).resolve().parent != server.resolve():
                raise RuntimeError(
                    "Conflicting infer module. Start in a clean Python process."
                )
            yield infer, server.parent / "vocab"
        finally:
            sys.path.remove(str(server))
            for name, mod in list(sys.modules.items()):
                path = getattr(mod, "__file__", None)
                if isinstance(path, str) and path.startswith(str(server.resolve())):
                    sys.modules.pop(name, None)


def load(source, path, role):
    import torch

    infer, vocab_dir = source
    model = infer.load_model(
        path, device=torch.device("cpu"), vocab_dir=vocab_dir, weights="ema"
    )
    if role is not None and model.character != role.upper():
        raise ValueError(f"{role}: checkpoint identifies {model.character}")
    model.net.float().eval()
    return model
