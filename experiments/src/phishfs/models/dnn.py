"""Fixed (untuned) MLP for the downstream comparison. CPU, float32."""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def _build(d_in: int, hidden: list[int], dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = d_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def train_dnn(X_tr, y_tr, seed: int, cfg: dict) -> nn.Module:
    """Train the MLP and return it in eval mode with best-val-loss weights.

    A stratified val_frac slice of the training data (seeded) is held out for
    early stopping on validation loss (patience epochs). pos_weight = n_neg /
    n_pos is computed on the remaining training part and stored on the returned
    model as `model.pos_weight` (a 1-element tensor).
    """
    p = cfg["dnn"]
    torch.manual_seed(seed)
    X = np.asarray(X_tr, dtype=np.float32)
    y = np.asarray(y_tr).astype(np.float32)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=p["val_frac"], stratify=y, random_state=seed)
    n_pos = float(y_fit.sum())
    n_neg = float(len(y_fit) - n_pos)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = _build(X.shape[1], list(p["hidden"]), p["dropout"])
    model.pos_weight = pos_weight
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(y_fit)),
        batch_size=p["batch_size"], shuffle=True, generator=gen)
    Xv, yv = torch.from_numpy(X_val), torch.from_numpy(y_val)

    best_loss, best_state, bad = float("inf"), None, 0
    for _ in range(p["max_epochs"]):
        model.train()
        for xb, yb in loader:
            if len(xb) < 2:  # BatchNorm cannot train on a single row
                continue
            opt.zero_grad()
            loss_fn(model(xb).squeeze(1), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = float(loss_fn(model(Xv).squeeze(1), yv))
        if vloss < best_loss:
            best_loss, best_state, bad = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= p["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def predict_proba(model: nn.Module, X) -> np.ndarray:
    """P(class 1) = sigmoid(logit), eval mode, no grad."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(np.asarray(X, dtype=np.float32))).squeeze(1)
        return torch.sigmoid(logits).numpy().astype(np.float64)
