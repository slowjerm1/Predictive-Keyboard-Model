#!/usr/bin/env python3
"""Download the Sherlock Holmes corpus (The Adventures of Sherlock Holmes).

Primary source is the original sherlock-holm.es plain-text file; when that host
is unreachable (offline / firewalled sandboxes) the script falls back to
reassembling the same collection from the GitHub mirror of the sherlock-holm.es
per-story exports.

Usage:  python scripts/download_data.py [--out data/sherlock-holm.es_stories_plain-text_advs.txt]
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

PRIMARY_URL = "https://sherlock-holm.es/stories/plain-text/advs.txt"

MIRROR_REPO = "ChildishGiant/shlock"
MIRROR_DIR = "canon/The Adventures of Sherlock Holmes"
STORIES = [
    "A Scandal in Bohemia",
    "The Red-Headed League",
    "A Case of Identity",
    "The Boscombe Valley Mystery",
    "The Five Orange Pips",
    "The Man with the Twisted Lip",
    "The Adventure of the Blue Carbuncle",
    "The Adventure of the Speckled Band",
    "The Adventure of the Engineer's Thumb",
    "The Adventure of the Noble Bachelor",
    "The Adventure of the Beryl Coronet",
    "The Adventure of the Copper Beeches",
]

HEADER = """
                        THE ADVENTURES OF SHERLOCK HOLMES

                               Arthur Conan Doyle

                                Table of contents

               A Scandal in Bohemia
               The Red-Headed League
               A Case of Identity
               The Boscombe Valley Mystery
               The Five Orange Pips
               The Man with the Twisted Lip
               The Adventure of the Blue Carbuncle
               The Adventure of the Speckled Band
               The Adventure of the Engineer's Thumb
               The Adventure of the Noble Bachelor
               The Adventure of the Beryl Coronet
               The Adventure of the Copper Beeches

"""


def fetch_primary() -> str:
    print(f"trying primary source: {PRIMARY_URL}")
    with urllib.request.urlopen(PRIMARY_URL, timeout=30) as resp:
        return resp.read().decode("utf-8")


def _github_file(path: str) -> str:
    url = f"https://api.github.com/repos/{MIRROR_REPO}/contents/{urllib.parse.quote(path)}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        payload = json.load(resp)
    return base64.b64decode(payload["content"]).decode("utf-8")


def fetch_mirror() -> str:
    print(f"falling back to GitHub mirror: {MIRROR_REPO}")
    parts = []
    footer = None
    for name in STORIES:
        raw = _github_file(f"{MIRROR_DIR}/{name}.txt")
        match = re.search(r"^\s*----------\s*$", raw, re.M)
        body, foot = (raw[: match.start()], raw[match.start() :]) if match else (raw, "")
        footer = footer or foot
        body = body.replace("Arthur Conan Doyle\n", "", 1)
        parts.append(body.rstrip() + "\n")
        print(f"  fetched {name}")
    return HEADER + "\n".join(parts) + "\n" + footer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sherlock-holm.es_stories_plain-text_advs.txt")
    args = ap.parse_args()
    out = Path(args.out)

    text = None
    for fetch in (fetch_primary, fetch_mirror):
        try:
            text = fetch()
            break
        except Exception as exc:  # noqa: BLE001
            print(f"  failed: {exc}")
    if text is None:
        print("all sources failed", file=sys.stderr)
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text.encode('utf-8')):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
