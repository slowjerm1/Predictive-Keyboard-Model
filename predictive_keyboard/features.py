"""Feature Store: the single source of truth for text -> feature conversion.

Both the training pipeline and the inference service go through this class, so
the features the model sees at serving time are *identical* to the ones it was
trained on -- the classic fix for training/serving skew described in the ML
system design blueprint.

Persisted layout (``artifacts/feature_store/``)::

    features.json   vocabulary (word2idx), sequence config, training token
                    distribution (used for drift detection), corpus hash
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from .config import CONTEXT_LENGTH, SEQUENCE_LENGTH
from .tokenizer import tokenize

UNK_FALLBACK_WARN = "context contains out-of-vocabulary words"


class FeatureStore:
    def __init__(
        self,
        word2idx: dict[str, int],
        idx2word: dict[str, list] | None = None,
        sequence_length: int = SEQUENCE_LENGTH,
        train_distribution: dict[str, float] | None = None,
        data_hash: str = "",
        token_count: int = 0,
    ) -> None:
        self.word2idx = word2idx
        self.idx2word = {int(i): w for w, i in word2idx.items()} if idx2word is None else {int(i): w for i, w in idx2word.items()}
        self.sequence_length = sequence_length
        self.context_length = sequence_length - 1
        self.train_distribution = train_distribution or {}
        self.data_hash = data_hash
        self.token_count = token_count
        # most frequent word == index 0 (frequency-ranked vocabulary)
        self.pad_word = self.idx2word.get(0, "the")

    # ------------------------------------------------------------- build
    @classmethod
    def build(
        cls,
        tokens: list[str],
        sequence_length: int = SEQUENCE_LENGTH,
        data_hash: str = "",
    ) -> "FeatureStore":
        """Build a frequency-ranked vocabulary exactly as in the tutorial."""
        counts = Counter(tokens)
        vocab = sorted(counts, key=counts.get, reverse=True)  # most frequent -> index 0
        word2idx = {w: i for i, w in enumerate(vocab)}
        total = sum(counts.values())
        # keep the training distribution for drift detection (normalized counts)
        train_distribution = {w: c / total for w, c in counts.items()}
        return cls(
            word2idx=word2idx,
            sequence_length=sequence_length,
            train_distribution=train_distribution,
            data_hash=data_hash,
            token_count=len(tokens),
        )

    # ------------------------------------------------------------- features
    @property
    def vocab_size(self) -> int:
        return len(self.word2idx)

    def encode(self, seq: list[str]) -> list[int]:
        """Words -> indices (unknown words are dropped)."""
        return [self.word2idx[w] for w in seq if w in self.word2idx]

    def decode(self, idx: int) -> str:
        return self.idx2word[int(idx)]

    def context_features(self, text: str) -> list[int]:
        """The feature pipeline used by BOTH training and inference.

        Tokenizes free text and returns the last ``context_length`` word
        indices, left-padded with the most frequent training word when the
        text is short or contains out-of-vocabulary words.
        """
        tokens = tokenize(text)
        ids = [self.word2idx[w] for w in tokens if w in self.word2idx][-self.context_length :]
        if len(ids) < self.context_length:
            ids = [self.word2idx[self.pad_word]] * (self.context_length - len(ids)) + ids
        return ids

    def context_words(self, text: str) -> list[str]:
        return [self.decode(i) for i in self.context_features(text)]

    # ------------------------------------------------------------- persistence
    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "word2idx": self.word2idx,
            "sequence_length": self.sequence_length,
            "train_distribution": self.train_distribution,
            "data_hash": self.data_hash,
            "token_count": self.token_count,
        }
        path = directory / "features.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: str | Path) -> "FeatureStore":
        payload = json.loads((Path(directory) / "features.json").read_text(encoding="utf-8"))
        return cls(
            word2idx={w: int(i) for w, i in payload["word2idx"].items()},
            sequence_length=payload["sequence_length"],
            train_distribution=payload.get("train_distribution", {}),
            data_hash=payload.get("data_hash", ""),
            token_count=payload.get("token_count", 0),
        )


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def dataset_summary(store: FeatureStore) -> dict:
    """Small human-readable summary used in logs / registry metadata."""
    dist = store.train_distribution
    top = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)[:10]
    entropy = -sum(p * math.log(p) for p in dist.values() if p > 0)
    return {
        "vocab_size": store.vocab_size,
        "token_count": store.token_count,
        "data_hash": store.data_hash,
        "top_words": [w for w, _ in top],
        "unigram_entropy": round(entropy, 3),
    }
