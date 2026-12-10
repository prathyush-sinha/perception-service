"""Calibration of detection scores (Phase 2, steps 6-7).

A detection counts as correct when it is a tp (errors.classify_detections,
IoU >= 0.5, same class). ECE compares score with the share of correct
detections, in 10 equal-width score bins.

Fixes (both monotone, so mAP does not change):
    temperature  s' = sigmoid(logit(s) / T)        (step 6: did not help B1)
    Platt        s' = sigmoid(a * logit(s) + b)    (step 7: also shifts scores down/up)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def apply_temperature(scores, T: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-_logit(np.asarray(scores, float)) / T))


def reliability_bins(scores, correct, n_bins: int = 10) -> pd.DataFrame:
    s, c = np.asarray(scores, float), np.asarray(correct, float)
    idx = np.minimum((s * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append({"bin_low": b / n_bins, "bin_high": (b + 1) / n_bins, "count": int(m.sum()),
                     "mean_score": float(s[m].mean()) if m.any() else np.nan,
                     "precision": float(c[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def ece(scores, correct, n_bins: int = 10) -> float:
    """Expected calibration error: sum over bins of |precision - mean score| x bin share."""
    bins = reliability_bins(scores, correct, n_bins)
    n = bins["count"].sum()
    if n == 0:
        return float("nan")
    gap = (bins["precision"] - bins["mean_score"]).abs().fillna(0)
    return float((gap * bins["count"]).sum() / n)


def _nll(T: float, z: np.ndarray, c: np.ndarray) -> float:
    p = np.clip(1.0 / (1.0 + np.exp(-z / T)), EPS, 1 - EPS)
    return float(-(c * np.log(p) + (1 - c) * np.log(1 - p)).mean())


def fit_temperature(scores, correct, lo: float = 0.05, hi: float = 20.0, iters: int = 100) -> float:
    """T minimising the log loss of sigmoid(logit(score) / T), by golden-section search on log T."""
    z, c = _logit(np.asarray(scores, float)), np.asarray(correct, float)
    a, b = np.log(lo), np.log(hi)
    g = (np.sqrt(5) - 1) / 2
    x1, x2 = b - g * (b - a), a + g * (b - a)
    f1, f2 = _nll(np.exp(x1), z, c), _nll(np.exp(x2), z, c)
    for _ in range(iters):
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - g * (b - a)
            f1 = _nll(np.exp(x1), z, c)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + g * (b - a)
            f2 = _nll(np.exp(x2), z, c)
    return float(np.exp((a + b) / 2))


def fit_platt(scores, correct, iters: int = 100) -> tuple[float, float]:
    """(a, b) minimising the log loss of sigmoid(a * logit(score) + b), by Newton's method.
    a is kept > 0 so the mapping stays monotone (ranking and mAP unchanged)."""
    z, c = _logit(np.asarray(scores, float)), np.asarray(correct, float)
    X = np.stack([z, np.ones_like(z)], axis=1)
    w = np.array([1.0, 0.0])
    for _ in range(iters):
        with np.errstate(over="ignore"):
            p = 1.0 / (1.0 + np.exp(-(X @ w)))
        grad = X.T @ (p - c) / len(c)
        hess = (X * (p * (1 - p))[:, None]).T @ X / len(c) + 1e-9 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        w = w - step
        if np.abs(step).max() < 1e-10:
            break
    a, b = float(w[0]), float(w[1])
    if a <= 0:
        raise ValueError(f"Platt slope {a:.3f} <= 0: scores carry no ranking signal")
    return a, b


def apply_platt(scores, a: float, b: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(a * _logit(np.asarray(scores, float)) + b)))


def split_names(names: list[str], seed: int = 42) -> tuple[list[str], list[str]]:
    """Seeded 50/50 split of image names: (fit half, report half)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(sorted(names))
    half = len(perm) // 2
    return sorted(perm[:half].tolist()), sorted(perm[half:].tolist())


def reliability_figure(before: pd.DataFrame, after: pd.DataFrame, title: str = "",
                       after_label: str = "after"):
    """Reliability diagram: precision vs mean score per bin, before and after scaling."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--", label="perfect calibration")
    for df, lab, col in [(before, "before", "#c0392b"), (after, after_label, "#2471a3")]:
        d = df[df["count"] > 0]
        ax.plot(d["mean_score"], d["precision"], marker="o", color=col, label=lab)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="mean score in bin", ylabel="share correct (IoU ≥ 0.5)",
           title=title)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
