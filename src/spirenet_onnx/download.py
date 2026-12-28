"""Stream and authenticate downloads before publishing a cache entry."""

import hashlib
import os
import tempfile
import time
from http.client import HTTPException
from pathlib import Path
from shutil import copyfileobj
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def digest(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def fetch(url, consume):
    headers = {"User-Agent": "SpireNetONNX/0.1"}
    if "/releases/assets/" in url:
        headers["Accept"] = "application/octet-stream"
    request = Request(url, headers=headers)
    for attempt in range(3):
        try:
            with urlopen(request, timeout=90) as response:
                return consume(response)
        except (OSError, HTTPException) as exc:
            if attempt == 2 or (
                isinstance(exc, HTTPError)
                and exc.code < 500
                and exc.code not in (408, 429)
            ):
                raise
            time.sleep(2**attempt)


def cached(url: str, path: Path, sha256: str) -> Path:
    if path.is_file() and digest(path) == sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)

    def save(response):
        with tempfile.NamedTemporaryFile(
            dir=path.parent, suffix=".part", delete=False
        ) as file:
            tmp = Path(file.name)
            try:
                copyfileobj(response, file, 1024 * 1024)
            except BaseException:
                file.close()
                tmp.unlink(missing_ok=True)
                raise
        try:
            if digest(tmp) != sha256:
                raise ValueError(f"SHA-256 mismatch: {path.name}")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return path

    return fetch(url, save)
