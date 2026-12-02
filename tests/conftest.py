"""Shared fixtures: a tiny corpus and a sandboxed artifacts tree with two
registered model versions (control + candidate) for serving tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TINY_TEXT = (
    "holmes looked at the door . holmes looked at the window . "
    "i have a very good idea . i have a very small problem . "
    "it is a little thing . it is a very old case . "
    "we were at the house . we were at the station . "
    "so , are we really at the house ? no , i think not ."
) * 12


@pytest.fixture(scope="session")
def tiny_tokens():
    from predictive_keyboard.tokenizer import tokenize

    return tokenize(TINY_TEXT)


@pytest.fixture(scope="session")
def sandbox(tmp_path_factory):
    """Session-scoped artifacts dir with two tiny trained model versions."""
    root = tmp_path_factory.mktemp("artifacts")
    (root / "logs").mkdir()

    from predictive_keyboard.train import train

    data_file = root / "tiny.txt"
    data_file.write_text(TINY_TEXT, encoding="utf-8")

    v1 = train(
        data_path=data_file,
        epochs=2,
        batch_size=32,
        lr=0.01,
        registry_dir=root / "registry",
        feature_store_dir=root / "feature_store",
        log=lambda *a, **k: None,
    )
    v2 = train(
        data_path=data_file,
        epochs=1,
        batch_size=32,
        lr=0.01,
        registry_dir=root / "registry",
        feature_store_dir=root / "feature_store",
        log=lambda *a, **k: None,
    )
    return {"root": root, "v1": v1["version"], "v2": v2["version"]}
