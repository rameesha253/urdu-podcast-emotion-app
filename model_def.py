"""Model classes, loading and prediction helpers for the Urdu podcast emotion app.

The classifier sits on top of a frozen multilingual sentence encoder. The files in
``model/`` follow a fixed contract:

* ``config.json``  - encoder name, pooling, max_len, arch ("linear" | "mlp" | "context"),
                     sizes, label list, and optional "standardize" {"mean": [...], "std": [...]}
* ``weights.pt``   - state_dict of exactly one of the classes below
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

MODEL_DIR = Path(__file__).resolve().parent / "model"


# --------------------------------------------------------------------------------------
# Classifier heads
# --------------------------------------------------------------------------------------
class LinearClf(nn.Module):
    """Single linear layer (multinomial logistic regression on embeddings)."""

    def __init__(self, in_dim: int, n_labels: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_labels)

    def forward(self, x):
        return self.fc(x)


class MLPClf(nn.Module):
    """Linear -> ReLU -> Dropout -> Linear."""

    def __init__(self, in_dim: int, hidden: int, n_labels: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_labels),
        )

    def forward(self, x):
        return self.net(x)


class ContextAttention(nn.Module):
    """Each clip attends to its neighbours (window k) with single-head scaled dot-product
    attention; output = classifier([x_i ; attended_i])."""
    def __init__(self, in_dim, hidden, n_labels, k, dropout=0.3):
        super().__init__()
        self.k = k
        self.proj = nn.Linear(in_dim, hidden)
        self.q = nn.Linear(hidden, hidden); self.kk = nn.Linear(hidden, hidden); self.v = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_labels))
    def forward(self, x, mask=None):          # x: (B, T, in_dim); mask: (B, T) True = real clip
        h = torch.relu(self.proj(x))
        q, k, v = self.q(h), self.kk(h), self.v(h)
        att = q @ k.transpose(1, 2) / (h.size(-1) ** 0.5)          # (B, T, T)
        T = x.size(1)
        idx = torch.arange(T, device=x.device)
        band = (idx[None, :] - idx[:, None]).abs() <= self.k        # local window
        allow = band[None].expand(x.size(0), T, T)
        if mask is not None:
            allow = allow & mask[:, None, :]
        allow = allow | torch.eye(T, dtype=torch.bool, device=x.device)[None]   # padded rows: no all -inf row
        att = att.masked_fill(~allow, float("-inf")).softmax(-1)
        ctx = self.drop(att) @ v
        return self.out(torch.cat([h, ctx], -1))                   # (B, T, n_labels)


def build_classifier(cfg: dict) -> nn.Module:
    """Instantiate the head described by ``cfg`` (weights not loaded)."""
    arch = cfg.get("arch", "mlp")
    in_dim = int(cfg.get("in_dim", 384))
    n_labels = len(cfg["labels"])
    hidden = int(cfg.get("hidden", 256))
    dropout = float(cfg.get("dropout", 0.3))
    if arch == "linear":
        return LinearClf(in_dim, n_labels)
    if arch == "mlp":
        return MLPClf(in_dim, hidden, n_labels, dropout)
    if arch == "context":
        return ContextAttention(in_dim, hidden, n_labels, int(cfg.get("context", 2)), dropout)
    raise ValueError(f"Unknown arch '{arch}' in config.json (expected linear, mlp or context)")


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_config(model_dir: Path | str = MODEL_DIR) -> dict:
    with open(Path(model_dir) / "config.json", encoding="utf-8") as f:
        return json.load(f)


def load_classifier(model_dir: Path | str = MODEL_DIR):
    """Return (config, classifier in eval mode)."""
    cfg = load_config(model_dir)
    clf = build_classifier(cfg)
    state = torch.load(Path(model_dir) / "weights.pt", map_location="cpu", weights_only=True)
    clf.load_state_dict(state)
    clf.eval()
    return cfg, clf


def load_encoder(name: str):
    """Return (tokenizer, encoder model) on CPU in eval mode."""
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    enc = AutoModel.from_pretrained(name)
    enc.eval()
    return tok, enc


def set_threads():
    """Use all available cores but never more than 4 (free cloud CPUs have 2)."""
    n = os.cpu_count() or 2
    torch.set_num_threads(max(1, min(4, n)))


# --------------------------------------------------------------------------------------
# Embedding and prediction
# --------------------------------------------------------------------------------------
def embed_texts(
    texts: Sequence[str],
    tok,
    enc,
    max_len: int = 128,
    batch_size: int = 32,
    progress: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """Mean-pooled last hidden state over non-padding tokens. Returns float32 (N, dim)."""
    texts = ["" if t is None else str(t) for t in texts]
    out: List[np.ndarray] = []
    n = len(texts)
    # Sorting by length reduces padding and speeds up CPU inference noticeably.
    order = np.argsort([len(t) for t in texts], kind="stable")
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            batch = [texts[i] for i in idx]
            enc_in = tok(batch, padding=True, truncation=True, max_length=max_len,
                         return_tensors="pt")
            hidden = enc(**enc_in).last_hidden_state                       # (b, L, d)
            m = enc_in["attention_mask"].unsqueeze(-1).to(hidden.dtype)    # (b, L, 1)
            pooled = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
            out.append(pooled.float().cpu().numpy())
            if progress is not None:
                progress(min(start + batch_size, n), n)
    if not out:
        return np.zeros((0, enc.config.hidden_size), dtype=np.float32)
    emb = np.concatenate(out, 0)
    result = np.empty_like(emb)
    result[order] = emb
    return result.astype(np.float32)


def standardize(x: np.ndarray, cfg: dict) -> np.ndarray:
    st = cfg.get("standardize")
    if not st:
        return x
    mean = np.asarray(st["mean"], dtype=np.float32)
    std = np.asarray(st["std"], dtype=np.float32)
    return (x - mean) / np.where(std == 0, 1.0, std)


def predict_proba(emb: np.ndarray, clf: nn.Module, cfg: dict) -> np.ndarray:
    """Class probabilities (N, n_labels). Clips must be in episode order for 'context'."""
    x = torch.from_numpy(standardize(emb, cfg).astype(np.float32))
    with torch.inference_mode():
        if cfg.get("arch") == "context":
            logits = clf(x.unsqueeze(0)).squeeze(0)    # whole episode as one sequence
        else:
            logits = clf(x)
    return logits.softmax(-1).cpu().numpy()


def predict_labels(emb: np.ndarray, clf: nn.Module, cfg: dict):
    """Return (list of label names, confidence array)."""
    p = predict_proba(emb, clf, cfg)
    idx = p.argmax(1) if len(p) else np.zeros(0, dtype=int)
    labels = [cfg["labels"][i] for i in idx]
    conf = p.max(1) if len(p) else np.zeros(0)
    return labels, conf
