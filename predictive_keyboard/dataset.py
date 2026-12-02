"""Sliding-window dataset construction and batching (tutorial steps 3 + 5)."""

from __future__ import annotations

import random

import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import CONTEXT_LENGTH, SEQUENCE_LENGTH, VAL_FRACTION


def build_sequences(tokens: list[str], sequence_length: int = SEQUENCE_LENGTH):
    """Sliding window: every 3 consecutive words predict the next word."""
    contexts, targets = [], []
    for i in range(len(tokens) - sequence_length + 1):
        contexts.append(tokens[i : i + sequence_length - 1])
        targets.append(tokens[i + sequence_length - 1])
    return contexts, targets


def encode_dataset(tokens: list[str], word2idx: dict[str, int], sequence_length: int = SEQUENCE_LENGTH):
    """Return (X, y) int64 tensors with X of shape (N, context_length)."""
    contexts, targets = build_sequences(tokens, sequence_length)
    X = torch.tensor([[word2idx[w] for w in c] for c in contexts], dtype=torch.long)
    y = torch.tensor([word2idx[t] for t in targets], dtype=torch.long)
    return X, y


def train_val_split(X: torch.Tensor, y: torch.Tensor, val_fraction: float = VAL_FRACTION, seed: int = 42):
    n = X.shape[0]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_val = max(1, int(n * val_fraction))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return (X[train_idx], y[train_idx]), (X[val_idx], y[val_idx])


def make_loaders(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    batch_size: int = 256,
    seed: int = 42,
):
    train_ds = TensorDataset(X_train, y_train)
    val_ds = TensorDataset(X_val, y_val)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def sample_eval_batch(X: torch.Tensor, y: torch.Tensor, k: int = 5, seed: int = 7):
    g = random.Random(seed)
    idx = g.sample(range(X.shape[0]), min(k, X.shape[0]))
    return X[idx], y[idx]
