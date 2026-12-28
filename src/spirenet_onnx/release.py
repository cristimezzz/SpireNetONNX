"""Resolve a single immutable set of six assets per invocation."""

import json
import re
from dataclasses import dataclass
from urllib.parse import quote

from .download import fetch

UPSTREAM = "YuuLuo/spirenet"
API = f"https://api.github.com/repos/{UPSTREAM}/releases"
ROLES = ("fool", "necrobinder", "ironclad", "silent", "defect", "regent")


@dataclass(frozen=True)
class Asset:
    role: str
    name: str
    id: int
    url: str
    sha256: str


def latest():
    return fetch(f"{API}/latest", json.load)


def resolve(data):
    tag = data["tag_name"]
    if (
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", tag)
        or tag.endswith(".")
        or data.get("draft")
        or data.get("prerelease")
    ):
        raise ValueError(f"Invalid release: {tag!r}")
    assets = []
    for role in ROLES:
        candidates = [
            a
            for a in data["assets"]
            if re.fullmatch(
                rf"{role}[-_][a-z0-9_.-]+[-_]ema\.pt", a["name"], re.IGNORECASE
            )
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"{tag} {role}: expected one EMA asset, found {[a['name'] for a in candidates]}"
            )
        a, name = candidates[0], candidates[0]["name"]
        url = f"https://github.com/YuuLuo/spirenet/releases/download/{quote(tag)}/{quote(name)}"
        if a["browser_download_url"] != url:
            raise ValueError(f"Unexpected asset URL: {name}")
        hashes = {
            v.lower()
            for v in re.findall(
                rf"(?i)\b([a-f0-9]{{64}})[ \t]+\*?{re.escape(name)}(?![\w.-])",
                data.get("body") or "",
            )
        }
        if a.get("digest"):
            hashes.add(a["digest"].removeprefix("sha256:").lower())
        if len(hashes) != 1 or not re.fullmatch("[0-9a-f]{64}", next(iter(hashes))):
            raise ValueError(f"{tag} {role}: missing or inconsistent SHA-256")
        asset_id = int(a["id"])
        assets.append(
            Asset(role, name, asset_id, f"{API}/assets/{asset_id}", hashes.pop())
        )
    selected = {a.name for a in assets}
    for item in data["assets"]:
        if item["name"].lower().endswith(".pt") and item["name"] not in selected:
            raise ValueError(f"{tag}: unrecognized checkpoint {item['name']}")
    return assets
