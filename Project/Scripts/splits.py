"""
Rebuild the saved partitions from a split manifest and define the fixed evaluation subsets.

The manifest (written by data.py) lists every partition by uid, choice permutation and content
hash. load_splits reloads the source datasets at the recorded revisions and rebuilds the items,
checking each hash, so every script sees exactly the same questions in the same choice order.

Evaluation sets are the tune and calibration partitions plus a fixed random subset of n_test
IDs (default 1,000, seed 546) of each test set, the same for every method. Their IDs are saved
once to Results/manifests/eval_subsets.json; later calls check against that file.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import common
from data import fixed_subset, item_hash, items_from_manifest, load_items

DEFAULT_MANIFEST = common.MANIFEST_DIR / "sciq_splits.json"
EVAL_MANIFEST = common.MANIFEST_DIR / "eval_subsets.json"
TEST_SETS = ("sciq", "arc_easy", "arc_challenge", "openbookqa")


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_pool(manifest: dict) -> dict:
    """{uid: item} for every source split recorded in the manifest, at its recorded revision."""
    pool = {}
    for key, info in manifest["sources"].items():
        name, split = key.split("/")
        items, _ = load_items(name, split, revision=info.get("revision"))
        pool.update({it.uid: it for it in items})
    return pool


def splits_from_manifest(manifest: dict, pool: dict) -> dict:
    return {
        "train": {int(s): items_from_manifest(e, pool) for s, e in manifest["train"].items()},
        "tune": items_from_manifest(manifest["tune"], pool),
        "calibration": items_from_manifest(manifest["calibration"], pool),
        "test": {name: items_from_manifest(e, pool) for name, e in manifest["test"].items()},
        "settings": manifest["settings"],
    }


def load_splits(path: Path = DEFAULT_MANIFEST) -> dict:
    manifest = common.load_json(path)
    splits = splits_from_manifest(manifest, load_pool(manifest))
    splits["manifest_sha"] = file_sha(path)
    splits["manifest_path"] = str(path)
    return splits


def train_subset(splits: dict, seed: int, size: int) -> list:
    """The first `size` items of seed's draw order, so subsets of one seed are nested."""
    items = splits["train"][int(seed)]
    if size > len(items):
        raise ValueError(f"size {size} exceeds the {len(items)} items stored for seed {seed}")
    return items[:size]


def eval_sets(splits: dict, sets=("tune", "calibration") + TEST_SETS, n_test: int | None = 1000,
              subset_seed: int = 546, record: Path | None = EVAL_MANIFEST, n_val: int | None = None) -> dict:
    """{set name: items}. Test sets are cut to the fixed subset of n_test IDs; tune and
    calibration are used whole unless n_val (smoke tests only) keeps their first n_val items. If
    `record` is given, the IDs are saved there the first time and checked against it afterwards."""
    out = {}
    for name in sets:
        if name in ("tune", "calibration"):
            out[name] = list(splits[name])[:n_val] if n_val else list(splits[name])
        else:
            out[name] = fixed_subset(splits["test"][name], n_test, subset_seed)
    if record is not None:
        ids = {name: [[it.uid, item_hash(it)] for it in items] for name, items in out.items()}
        key = f"n_test={n_test},seed={subset_seed}" + (f",n_val={n_val}" if n_val else "")
        saved = common.load_json(record) if Path(record).exists() else {}
        if key in saved:
            for name, entries in ids.items():
                if name in saved[key] and saved[key][name] != entries:
                    raise ValueError(f"evaluation subset {name!r} differs from {record}")
            missing = {n: e for n, e in ids.items() if n not in saved[key]}
            if missing:
                saved[key].update(missing)
                common.save_json(saved, record)
        else:
            saved[key] = ids
            common.save_json(saved, record)
    return out
