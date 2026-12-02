"""LSTM model (tutorial step 4) with helpers for saving and top-k inference."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PredictiveKeyboard(nn.Module):
    """Embedding -> LSTM -> linear head over the vocabulary.

    Identical architecture to the tutorial: the linear head reads the LSTM
    output at the last time step and scores every word in the vocabulary.
    """

    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)                 # (B, T) -> (B, T, E)
        output, _ = self.lstm(x)              # (B, T, H)
        return self.fc(output[:, -1, :])      # last time step -> (B, V)

    # ------------------------------------------------------------- helpers
    def config(self) -> dict:
        return {"vocab_size": self.vocab_size, "embed_dim": self.embed_dim, "hidden_dim": self.hidden_dim}

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def predict_topk(self, context_ids: torch.Tensor, k: int = 3):
        """context_ids: (B, T) -> (indices (B, k), probs (B, k))."""
        self.eval()
        logits = self(context_ids)
        probs = F.softmax(logits, dim=-1)
        top_probs, top_idx = torch.topk(probs, k, dim=-1)
        return top_idx, top_probs


def save_checkpoint(model: PredictiveKeyboard, path) -> None:
    torch.save({"state_dict": model.state_dict(), "model_config": model.config()}, path)


def load_checkpoint(path, map_location="cpu") -> PredictiveKeyboard:
    blob = torch.load(path, map_location=map_location, weights_only=True)
    model = PredictiveKeyboard(**blob["model_config"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model
