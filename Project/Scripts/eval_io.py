"""Read and write the evaluation files produced by eval_draws.py (numpy only)."""

from __future__ import annotations

from pathlib import Path

import common
import numpy as np

FIELDS = ("probs", "labels", "n_choices", "uids")


def load_eval(npz_path: Path) -> dict:
    """{'meta': json metadata, 'sets': {name: {'probs': (M, n, K), 'labels', 'n_choices', 'uids'}}}."""
    npz_path = Path(npz_path)
    with np.load(npz_path, allow_pickle=False) as z:
        sets = {}
        for key in z.files:
            name, field = key.split("__")
            sets.setdefault(name, {})[field] = z[key]
    meta = common.load_json(npz_path.with_suffix(".json"))
    return {"meta": meta, "sets": sets, "path": str(npz_path)}


def save_eval(npz_path: Path, sets: dict, meta: dict) -> Path:
    npz_path = Path(npz_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **{f"{name}__{f}": arr[f] for name, arr in sets.items() for f in FIELDS})
    common.save_json(meta, npz_path.with_suffix(".json"))
    return npz_path


def mean_probs(probs: np.ndarray, m: int | None = None) -> np.ndarray:
    """Posterior predictive from the first m states: the average of probabilities (not logits)."""
    probs = np.asarray(probs, dtype=float)
    return probs[: (m or probs.shape[0])].mean(axis=0)
