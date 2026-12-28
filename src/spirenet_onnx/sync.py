"""GitHub Actions entry point. Checking for updates uses only the standard library."""

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

from . import download, release

PLAN = Path("updates.json")
MARKER = re.compile(r"<!-- spirenet (\S+) (\S+) ([0-9a-f]{64}) -->")


def api(endpoint, **fields):
    args = ["gh", "api", endpoint]
    payload = None
    if fields:
        args.extend(["--method", fields.pop("method", "POST"), "--input", "-"])
        payload = json.dumps(fields).encode()
    return json.loads(subprocess.check_output(args, input=payload))


def releases(repo):
    page = 1
    while True:
        items = api(f"repos/{repo}/releases?per_page=100&page={page}")
        yield from items
        if len(items) < 100:
            return
        page += 1


def fingerprint(assets):
    files = [(asset.name, asset.sha256) for asset in assets]
    return hashlib.sha256(json.dumps(sorted(files)).encode()).hexdigest()


def complete(item):
    expected = {f"{role}.onnx" for role in release.ROLES}
    files = item["assets"]
    return {a["name"] for a in files} == expected and all(
        a["state"] == "uploaded"
        and a.get("digest")
        and f"{a['digest']}  {a['name']}" in item["body"]
        for a in files
    )


def pending(upstream, local):
    # The first mirrored release sets a permanent lower bound for history.
    history = {}
    for item in local:
        marker = MARKER.search(item.get("body") or "")
        if marker:
            tag, date, digest = marker.groups()
            history.setdefault(tag, []).append((item, date, digest))
    stable = sorted(
        (
            r
            for r in upstream
            if not r["draft"]
            and not r["prerelease"]
            and any(a["name"].lower().endswith(".pt") for a in r["assets"])
        ),
        key=lambda r: r["published_at"],
    )
    if not stable:
        return []
    start = min(
        (date for group in history.values() for _, date, _ in group),
        default=stable[-1]["published_at"],
    )
    taken = {r["tag_name"] for r in local}
    updates = []
    for source in stable:
        tag = source["tag_name"]
        if source["published_at"] < start and tag not in history:
            continue
        digest = fingerprint(release.resolve(source))
        versions = history.get(tag, [])
        published = max(
            (v for v in versions if not v[0]["draft"]),
            key=lambda v: v[0]["published_at"],
            default=None,
        )
        if published and published[2] == digest and complete(published[0]):
            continue
        draft = next(
            (r for r, _, key in versions if r["draft"] and key == digest), None
        )
        target = tag
        if draft:
            target = draft["tag_name"]
        else:
            revision = 1
            while target in taken:
                revision += 1
                target = f"{tag}-r{revision}"
        taken.add(target)
        updates.append(
            {
                "source": source,
                "target": target,
                "draft_id": draft["id"] if draft else None,
                "latest": source is stable[-1],
            }
        )
    return updates


def check(repo):
    updates = pending(releases(release.UPSTREAM), list(releases(repo)))
    PLAN.write_text(json.dumps(updates), encoding="utf-8")
    print("Pending releases:", [u["target"] for u in updates])
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"count={len(updates)}", file=output)


def publish(repo, update):
    source, target = update["source"], update["target"]
    tag = source["tag_name"]
    assets = release.resolve(source)
    files = [Path("output") / tag / f"{a.role}.onnx" for a in assets]
    lines = [
        f"[SpireNet {tag}](https://github.com/{release.UPSTREAM}/releases/tag/{tag}) · FP32 · opset 18",
        "",
        "### SHA-256",
        "",
        "~~~",
    ]
    lines.extend(f"sha256:{a.sha256}  {a.name}" for a in assets)
    lines.extend(f"sha256:{download.digest(p)}  {p.name}" for p in files)
    lines.extend(
        [
            "~~~",
            "",
            f"<!-- spirenet {tag} {source['published_at']} {fingerprint(assets)} -->",
        ]
    )
    body = "\n".join(lines)
    endpoint = f"repos/{repo}/releases"
    draft_id = update["draft_id"]
    if draft_id:
        current = api(f"{endpoint}/{draft_id}")
        if not current["draft"] or current["tag_name"] != target:
            raise RuntimeError(f"Draft changed for {target}")
        api(f"{endpoint}/{draft_id}", method="PATCH", body=body)
    else:
        draft = api(
            endpoint,
            tag_name=target,
            target_commitish=os.environ["GITHUB_SHA"],
            name=f"SpireNet ONNX {target}",
            body=body,
            draft=True,
        )
        draft_id = draft["id"]
    subprocess.run(
        ["gh", "release", "upload", target, *files, "--repo", repo, "--clobber"],
        check=True,
    )
    if not complete(api(f"{endpoint}/{draft_id}")):
        raise RuntimeError(f"Incomplete or mismatched uploads for {target}")
    result = api(
        f"{endpoint}/{draft_id}",
        method="PATCH",
        draft=False,
        make_latest="true" if update["latest"] else "false",
    )
    print(result["html_url"])


def main(action):
    logging.basicConfig(level=logging.INFO)
    repo = os.environ["GITHUB_REPOSITORY"]
    if action == "check":
        check(repo)
        return
    for update in json.loads(PLAN.read_text(encoding="utf-8")):
        if action == "convert":
            from .pipeline import run

            run(Path.cwd(), update["source"])
        elif action == "publish":
            publish(repo, update)
        else:
            raise ValueError(action)


if __name__ == "__main__":
    main(sys.argv[1])
