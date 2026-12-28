from test_release import upstream

from spirenet_onnx import release, sync


def source(tag="v2.2", day=4):
    return dict(
        upstream(tag),
        draft=False,
        prerelease=False,
        published_at=f"2026-12-{day:02}T12:00:00Z",
    )


def mirrored(data, draft=False):
    digest = sync.fingerprint(release.resolve(data))
    files = [
        {"name": f"{role}.onnx", "digest": "sha256:" + "b" * 64, "state": "uploaded"}
        for role in release.ROLES
    ]
    body = f"<!-- spirenet {data['tag_name']} {data['published_at']} {digest} -->"
    for file in files:
        body += f"\n{file['digest']}  {file['name']}"
    return dict(data, assets=files, draft=draft, body=body)


def test_initial_then_no_change():
    latest = source()
    sources = [dict(source("v3", 7), prerelease=True), latest, source("v2.1", 2)]
    assert [u["target"] for u in sync.pending(sources, [])] == ["v2.2"]
    local = mirrored(latest)
    latest["body"] = "edited"
    latest["assets"].append({"name": "other.zip"})
    assert sync.pending(sources, [local]) == []
    local["assets"].pop()
    assert sync.pending(sources, [local])[0]["target"] == "v2.2-r2"


def test_changed_weight_and_multiple_new_tags():
    original = source()
    local = mirrored(original)
    original["assets"][0]["digest"] = "sha256:" + "c" * 64
    updates = sync.pending([source("v2.4", 8), original, source("v2.3", 7)], [local])
    assert [u["target"] for u in updates] == ["v2.2-r2", "v2.3", "v2.4"]
    assert [u["latest"] for u in updates] == [False, False, True]
    draft = dict(mirrored(original, draft=True), tag_name="v2.2-r2", id=33)
    retry = sync.pending([original], [local, draft])[0]
    assert retry["draft_id"] == 33 and retry["target"] == "v2.2-r2"
