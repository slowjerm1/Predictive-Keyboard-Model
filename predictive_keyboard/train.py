"""Training pipeline (tutorial steps 1-5, productionised).

Improvements over the raw tutorial loop, which *diverged* (loss rose every
epoch): mini-batched updates, a saner learning rate, gradient clipping and a
held-out validation split. The model architecture is unchanged.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import torch
import torch.nn as nn

from . import config
from .dataset import encode_dataset, make_loaders, train_val_split
from .features import FeatureStore, dataset_summary, hash_text
from .model import PredictiveKeyboard
from .registry import ModelRegistry
from .tokenizer import tokenize


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def load_tokens(data_path: Path | str = config.DATA_PATH) -> tuple[list[str], str]:
    text = Path(data_path).read_text(encoding="utf-8").lower()
    return tokenize(text), hash_text(text)


@torch.no_grad()
def evaluate(model: PredictiveKeyboard, loader, device="cpu") -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, total, top3_hits, top1_hits = 0.0, 0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        total_loss += criterion(logits, y).item()
        topk = torch.topk(logits, 3, dim=-1).indices
        top1_hits += (topk[:, 0] == y).sum().item()
        top3_hits += (topk == y.unsqueeze(1)).any(dim=1).sum().item()
        total += y.shape[0]
    loss = total_loss / max(total, 1)
    return {
        "val_loss": round(loss, 4),
        "val_perplexity": round(float(torch.exp(torch.tensor(loss))), 2),
        "top1_accuracy": round(top1_hits / max(total, 1), 4),
        "top3_accuracy": round(top3_hits / max(total, 1), 4),
        "eval_samples": total,
    }


@torch.no_grad()
def suggest(model: PredictiveKeyboard, store: FeatureStore, prompt: str, top_k: int = 3) -> list[tuple[str, float]]:
    ids = torch.tensor([store.context_features(prompt)], dtype=torch.long)
    top_idx, top_probs = model.predict_topk(ids, k=top_k)
    return [(store.decode(i), float(p)) for i, p in zip(top_idx[0], top_probs[0])]


def train(
    data_path: Path | str = config.DATA_PATH,
    epochs: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    registry_dir: Path | str = config.REGISTRY_DIR,
    feature_store_dir: Path | str = config.FEATURE_STORE_DIR,
    version_name: str | None = None,
    seed: int | None = None,
    registry: ModelRegistry | None = None,
    log=print,
) -> dict:
    """Run the full pipeline: features -> dataset -> train -> evaluate -> register."""
    set_seed(seed if seed is not None else config.SEED)
    epochs = epochs or config.EPOCHS
    batch_size = batch_size or config.BATCH_SIZE
    lr = lr or config.LEARNING_RATE

    t0 = time.time()
    log("[train] tokenizing corpus ...")
    tokens, data_hash = load_tokens(data_path)
    log(f"[train] total tokens: {len(tokens)}")

    store = FeatureStore.build(tokens, sequence_length=config.SEQUENCE_LENGTH, data_hash=data_hash)
    store.save(feature_store_dir)
    log(f"[train] feature store saved ({store.vocab_size} words) -> {feature_store_dir}")

    X, y = encode_dataset(tokens, store.word2idx, config.SEQUENCE_LENGTH)
    (X_tr, y_tr), (X_val, y_val) = train_val_split(X, y, config.VAL_FRACTION)
    train_loader, val_loader = make_loaders(X_tr, y_tr, X_val, y_val, batch_size)
    log(f"[train] sequences: {X.shape[0]} (train {X_tr.shape[0]} / val {X_val.shape[0]})")

    model = PredictiveKeyboard(store.vocab_size, config.EMBED_DIM, config.HIDDEN_DIM)
    log(f"[train] model parameters: {model.count_parameters():,}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss, seen = 0.0, 0
        ep_t0 = time.time()
        for Xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(Xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            optimizer.step()
            epoch_loss += loss.item() * yb.shape[0]
            seen += yb.shape[0]
        train_loss = epoch_loss / max(seen, 1)
        metrics = evaluate(model, val_loader)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), **metrics})
        log(
            f"[train] epoch {epoch}/{epochs}  train_loss {train_loss:.4f}  "
            f"val_loss {metrics['val_loss']:.4f}  top3_acc {metrics['top3_accuracy']:.3f}  "
            f"({time.time() - ep_t0:.1f}s)"
        )

    final_metrics = {**history[-1], "train_seconds": round(time.time() - t0, 1)}
    samples = {
        prompt: suggest(model, store, prompt)
        for prompt in ("so , are we really at", "i have a", "holmes looked at the", "it is a")
    }
    for prompt, sugg in samples.items():
        log(f"[train]   '{prompt}' -> {[w for w, _ in sugg]}")

    registry = registry or ModelRegistry(registry_dir)
    name = registry.save_version(
        model,
        meta={
            "metrics": final_metrics,
            "history": history,
            "hyperparams": {
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "embed_dim": config.EMBED_DIM,
                "hidden_dim": config.HIDDEN_DIM,
                "sequence_length": config.SEQUENCE_LENGTH,
            },
            "feature_store": dataset_summary(store),
            "samples": {p: [[w, round(p_, 4)] for w, p_ in s] for p, s in samples.items()},
        },
        name=version_name,
    )
    log(f"[train] registered model version '{name}' -> {registry.version_dir(name)}")
    log(f"[train] done in {final_metrics['train_seconds']}s")
    return {"version": name, "metrics": final_metrics, "history": history, "samples": samples}
