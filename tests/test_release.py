import hashlib
import io

import pytest

from spirenet_onnx import download, release


def upstream(label="v2.2", suffix="s48d12-h15-v104813"):
    data = {"tag_name": label, "id": 9, "assets": []}
    for i, role in enumerate(release.ROLES):
        name = f"{role.upper()}-{suffix}-ema.pt"
        data["assets"].append(
            {
                "name": name,
                "id": i,
                "digest": "sha256:" + "a" * 64,
                "browser_download_url": f"https://github.com/YuuLuo/spirenet/releases/download/{label}/{name}",
            }
        )
    return data


@pytest.mark.parametrize(
    ("tag", "suffix"), [("v2.1", "S49-v41954"), ("v2.2", "s48d12-h15-v104813")]
)
def test_resolves_complete_release(tag, suffix):
    data = upstream(tag, suffix)
    data["assets"].reverse()
    data["assets"].append({"name": "all-in-one.zip"})
    assert tuple(a.role for a in release.resolve(data)) == release.ROLES


def test_published_checksum_fallback_and_conflict():
    data = upstream()
    item = data["assets"][0]
    data["body"] = "~~~\n" + "c" * 64 + "  " + item["name"] + "\n~~~"
    with pytest.raises(ValueError, match="SHA-256"):
        release.resolve(data)
    del item["digest"]
    assert release.resolve(data)[0].sha256 == "c" * 64


@pytest.mark.parametrize(
    "case", ["absent", "duplicate", "url", "digest", "tag", "draft", "prerelease"]
)
def test_reject_bad_release(case):
    data = upstream()
    first = data["assets"][0]
    if case == "absent":
        data["assets"].pop()
    elif case == "duplicate":
        data["assets"].append(first)
    elif case == "url":
        first["browser_download_url"] = "file:///input"
    elif case == "digest":
        del first["digest"]
    elif case == "tag":
        data["tag_name"] = "../tmp"
    else:
        data[case] = True
    with pytest.raises(ValueError):
        release.resolve(data)


def test_cache_is_verified_and_partial_is_private(monkeypatch, tmp_path):
    path = tmp_path / "role.pt"
    sha = hashlib.sha256(b"ok").hexdigest()
    path.write_bytes(b"old")
    monkeypatch.setattr(download, "fetch", lambda url, save: save(io.BytesIO(b"bad")))
    with pytest.raises(ValueError, match="SHA-256"):
        download.cached("url", path, sha)
    assert path.read_bytes() == b"old" and not list(tmp_path.glob("*.part"))
    monkeypatch.setattr(download, "fetch", lambda url, save: save(io.BytesIO(b"ok")))
    assert download.cached("url", path, sha).read_bytes() == b"ok"
    monkeypatch.setattr(
        download, "fetch", lambda *a: pytest.fail("unexpected download")
    )
    assert download.cached("url", path, sha) == path


def test_transient_errors_retry_twice(monkeypatch):
    calls = []

    def fake(*args, **kwargs):
        calls.append(args)
        if len(calls) < 3:
            raise TimeoutError
        return io.BytesIO(b"ok")

    monkeypatch.setattr(download, "urlopen", fake)
    monkeypatch.setattr(download.time, "sleep", lambda t: None)
    assert download.fetch("https://example.org", lambda r: r.read()) == b"ok"
    assert len(calls) == 3
