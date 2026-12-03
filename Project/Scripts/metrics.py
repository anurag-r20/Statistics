"""
Accuracy, calibration and selective-answering metrics for multiple-choice probabilities.

Inputs are `probs`, an (n, K) array whose row i holds the probabilities of question i's choices
(padded with zeros when questions have fewer than K choices; each row sums to 1), and `labels`,
the (n,) indices of the correct choices. The prediction is the argmax and the confidence is the
largest probability. Ties in the argmax go to the lowest index (numpy's argmax).

Only numpy is needed, so these functions also run in the repository's CI.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

EPS = 1e-12


def _check(probs, labels):
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if probs.ndim != 2 or labels.shape != (probs.shape[0],):
        raise ValueError("probs must be (n, K) and labels (n,)")
    return probs, labels


def confidence(probs) -> np.ndarray:
    return np.asarray(probs, dtype=float).max(axis=1)


def correct(probs, labels) -> np.ndarray:
    probs, labels = _check(probs, labels)
    return probs.argmax(axis=1) == labels


def accuracy(probs, labels) -> float:
    return float(np.mean(correct(probs, labels)))


def nll(probs, labels) -> float:
    """Mean negative log probability of the correct choice (natural log)."""
    probs, labels = _check(probs, labels)
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], EPS, None))))


def brier(probs, labels) -> float:
    """Multiclass Brier score: mean over questions of sum_k (p_k - 1[k = y])^2."""
    probs, labels = _check(probs, labels)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def ece(probs, labels, n_bins: int = 15) -> float:
    """Expected calibration error of the top-label confidence with n_bins equal-width bins.
    A confidence c falls in bin b when b/n_bins < c <= (b+1)/n_bins (c = 0 goes in bin 0)."""
    probs, labels = _check(probs, labels)
    conf, hit = confidence(probs), correct(probs, labels)
    bins = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(total)


# ---------------------------------------------------------------- selective answering


def risk_coverage(probs, labels):
    """Answer the k most confident questions, k = 1..n. Returns (coverage, risk), where
    coverage[k-1] = k/n and risk[k-1] is the error rate among those k. Equal confidences keep
    their original order (stable sort)."""
    probs, labels = _check(probs, labels)
    order = np.argsort(-confidence(probs), kind="stable")
    errors = np.cumsum(~correct(probs, labels)[order])
    k = np.arange(1, len(labels) + 1)
    return k / len(labels), errors / k


def aurc(probs, labels) -> float:
    """Area under the risk-coverage curve: the mean of the risk over k = 1..n."""
    return float(np.mean(risk_coverage(probs, labels)[1]))


def selective_error_at_coverage(probs, labels, coverage: float) -> float:
    """Error rate among the ceil(coverage * n) most confident questions."""
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    _, risk = risk_coverage(probs, labels)
    return float(risk[int(np.ceil(coverage * len(risk) - 1e-9)) - 1])


def threshold_for_coverage(probs_val, coverage: float) -> float:
    """Confidence threshold tau that answers ceil(coverage * n) validation questions: the
    confidence of the k-th most confident one. Answer a question when its confidence >= tau."""
    conf = np.sort(confidence(probs_val))[::-1]
    return float(conf[int(np.ceil(coverage * len(conf) - 1e-9)) - 1])


def threshold_for_risk(probs_val, labels_val, target_risk: float) -> float:
    """Smallest confidence threshold whose validation error among answered questions is at most
    target_risk (largest coverage meeting the target). Returns +inf if no threshold does, which
    means abstaining on everything."""
    probs_val, labels_val = _check(probs_val, labels_val)
    conf = confidence(probs_val)
    hit = correct(probs_val, labels_val)
    best = np.inf
    for tau in np.unique(conf):
        m = conf >= tau
        if np.mean(~hit[m]) <= target_risk:
            best = min(best, float(tau))
    return best


def selective_at_threshold(probs, labels, tau: float) -> dict:
    """Answer when confidence >= tau. Returns the fraction answered, the number answered and the
    error among answered questions (nan if none are answered)."""
    probs, labels = _check(probs, labels)
    m = confidence(probs) >= tau
    n_ans = int(m.sum())
    err = float(np.mean(~correct(probs, labels)[m])) if n_ans else float("nan")
    return {"threshold": float(tau), "frac_answered": n_ans / len(labels), "n_answered": n_ans,
            "error_answered": err}


def high_confidence_errors(probs, labels, tau: float) -> dict:
    """Number of predictions with confidence >= tau and how many of them are wrong."""
    probs, labels = _check(probs, labels)
    m = confidence(probs) >= tau
    return {"threshold": float(tau), "n_confident": int(m.sum()),
            "n_confident_wrong": int(np.sum(m & ~correct(probs, labels)))}


# ---------------------------------------------------------------- summaries and comparisons


def summary(probs, labels, coverages=(0.8, 0.9), n_bins: int = 15) -> dict:
    """All headline metrics for one method on one test set."""
    out = {"n": int(len(labels)), "accuracy": accuracy(probs, labels), "nll": nll(probs, labels),
           "brier": brier(probs, labels), "ece": ece(probs, labels, n_bins),
           "aurc": aurc(probs, labels), "mean_confidence": float(confidence(probs).mean())}
    for c in coverages:
        out[f"selective_error@{c:g}"] = selective_error_at_coverage(probs, labels, c)
    return out


def paired_bootstrap(metric: Callable[[np.ndarray, np.ndarray], float], probs_a, probs_b, labels,
                     n_boot: int = 2000, level: float = 0.95, seed: int = 0) -> dict:
    """
    Paired question-level bootstrap of metric(A) - metric(B) on the same questions.

    Each replicate resamples question indices with replacement and evaluates both methods on the
    same resample, so the interval accounts for the questions being shared. Returns the observed
    difference, the bootstrap standard error and a percentile interval.
    """
    probs_a, labels = _check(probs_a, labels)
    probs_b, _ = _check(probs_b, labels)
    if probs_a.shape != probs_b.shape:
        raise ValueError("the two methods must score the same questions")
    rng = np.random.default_rng(seed)
    n = len(labels)
    diffs = np.empty(n_boot)
    for r in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[r] = metric(probs_a[idx], labels[idx]) - metric(probs_b[idx], labels[idx])
    alpha = (1 - level) / 2
    lo, hi = np.quantile(diffs, [alpha, 1 - alpha])
    return {"diff": float(metric(probs_a, labels) - metric(probs_b, labels)),
            "se": float(diffs.std(ddof=1)), "lo": float(lo), "hi": float(hi), "level": level,
            "n_boot": n_boot}


def pad_probs(rows: list) -> np.ndarray:
    """Stack variable-length probability rows into an (n, K) array padded with zeros."""
    k = max(len(r) for r in rows)
    out = np.zeros((len(rows), k))
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
    return out
