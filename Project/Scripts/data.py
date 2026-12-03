"""
Multiple-choice data: loading, normalisation, deterministic choice shuffling and splits.

Every question becomes an MCItem with its choices in a fixed shuffled order:

    choices[j] = original_choices[perm[j]],   label = position of the correct answer in choices,

where perm is a permutation seeded by (dataset, item id, shuffle seed), so the same item is
presented identically to every method and on every machine.

Supported datasets (Hugging Face): SciQ (allenai/sciq, without the support paragraph; choices
are the correct answer and its three distractors), ARC-Easy and ARC-Challenge
(allenai/ai2_arc) and OpenBookQA (allenai/openbookqa, "main" config).

The split builder is generic: a training pool, a validation pool (cut into disjoint tune and
calibration partitions) and any number of untouched test sets. Exact duplicates (same
normalised question and the same set of normalised choices) are removed from the
lower-priority partition, with priority test > calibration/tune > train, and every exclusion is
logged. Only load_items imports the datasets library, so the rest runs without it.

Run directly to build the SciQ splits and test-set manifests:
    python Project/Scripts/data.py
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np

LETTERS = "ABCDEFGH"

HF_SOURCES = {
    "sciq": ("allenai/sciq", None),
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy"),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge"),
    "openbookqa": ("allenai/openbookqa", "main"),
}

# Dataset commits used for the project (resolved 2 December 2026), so reruns see identical data.
PINNED_REVISIONS = {
    "allenai/sciq": "2c94ad3e1aafab77146f384e23536f97a4849815",
    "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
    "allenai/openbookqa": "388097ea7776314e93a529163e0fea805b8a6454",
}


@dataclass(frozen=True)
class MCItem:
    uid: str                    # "<dataset>/<item id>", unique within a dataset
    source: str                 # dataset name, a key of HF_SOURCES
    question: str
    choices: tuple[str, ...]    # in presented (shuffled) order
    label: int                  # index of the correct choice in `choices`
    perm: tuple[int, ...]       # choices[j] = original_choices[perm[j]]


# ---------------------------------------------------------------- normalisation and hashing


def normalize_text(s: str) -> str:
    """Case-folded text with runs of whitespace collapsed to one space."""
    return re.sub(r"\s+", " ", str(s)).strip().casefold()


def content_key(question: str, choices: Iterable[str]) -> str:
    """Duplicate-detection key: normalised question and the sorted normalised choices, so the
    key does not depend on choice order."""
    return normalize_text(question) + " || " + " | ".join(sorted(normalize_text(c) for c in choices))


def item_hash(item: MCItem) -> str:
    """Hash of the item exactly as presented (question, ordered choices, label)."""
    payload = "\x1f".join([item.question, *item.choices, str(item.label)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def choice_permutation(dataset: str, item_id: str, n: int, seed: int = 0) -> tuple[int, ...]:
    """Deterministic permutation of range(n) keyed on (dataset, item id, seed)."""
    digest = hashlib.sha256(f"{dataset}|{item_id}|{seed}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    return tuple(int(i) for i in rng.permutation(n))


def make_item(source: str, item_id: str, question: str, choices, correct: int,
              shuffle_seed: int = 0) -> MCItem:
    """Build an MCItem with deterministically shuffled choices."""
    choices = [str(c).strip() for c in choices]
    if not 0 <= correct < len(choices):
        raise ValueError(f"correct index {correct} out of range for {len(choices)} choices")
    if len(choices) > len(LETTERS):
        raise ValueError(f"at most {len(LETTERS)} choices are supported")
    perm = choice_permutation(source, item_id, len(choices), shuffle_seed)
    shuffled = tuple(choices[p] for p in perm)
    return MCItem(f"{source}/{item_id}", source, str(question).strip(), shuffled,
                  perm.index(correct), perm)


def clean_choices(question: str, choices: list[str], correct: int):
    """
    Validate one question's choices. Returns (choices, correct, note) for a usable item or
    (None, None, reason) for an excluded one.

    An item is excluded if the question or a choice is empty, or if the correct answer's text
    also appears as another choice (the question is then ambiguous). A wrong choice repeated
    verbatim (after normalisation) is a data-entry slip that leaves the question answerable, so
    the repeat is removed, the item kept with fewer choices and the removal returned as a note.
    """
    if not str(question).strip():
        return None, None, "empty question"
    if any(not str(c).strip() for c in choices):
        return None, None, "empty choice text"
    norm = [normalize_text(c) for c in choices]
    if norm.count(norm[correct]) > 1:
        return None, None, "correct answer repeated as another choice"
    keep, seen = [], set()
    for j, n in enumerate(norm):
        if n not in seen:
            seen.add(n)
            keep.append(j)
    if len(keep) < 2:
        return None, None, "fewer than two distinct choices"
    removed = len(choices) - len(keep)
    note = f"removed {removed} repeated wrong choice(s)" if removed else None
    return [choices[j] for j in keep], keep.index(correct), note


# ---------------------------------------------------------------- raw rows -> items
#
# Each converter returns (item, note): (None, reason) for an excluded row, (item, None) for a
# clean one and (item, note) for one kept after removing a repeated wrong choice.


def sciq_row_to_item(row: dict, split: str, index: int, shuffle_seed: int = 0):
    """SciQ has no item id, so the id is <split>-<row index>. The support paragraph is dropped."""
    choices = [row["correct_answer"], row["distractor1"], row["distractor2"], row["distractor3"]]
    choices, correct, note = clean_choices(row["question"], choices, 0)
    if choices is None:
        return None, note
    return make_item("sciq", f"{split}-{index}", row["question"], choices, correct, shuffle_seed), note


def _keyed_row_to_item(source: str, item_id: str, question: str, choice_texts, choice_labels,
                       answer_key, shuffle_seed: int):
    """ARC and OpenBookQA rows: choices carry labels (letters, or digits in some ARC rows) and the
    answer key names one of them."""
    labels = [str(l).strip() for l in choice_labels]
    texts = list(choice_texts)
    key = str(answer_key).strip()
    if key not in labels:
        return None, f"answer key {key!r} not among choice labels {labels}"
    if len(texts) > len(LETTERS):
        return None, f"{len(texts)} choices (more than {len(LETTERS)})"
    texts, correct, note = clean_choices(question, texts, labels.index(key))
    if texts is None:
        return None, note
    return make_item(source, item_id, question, texts, correct, shuffle_seed), note


def arc_row_to_item(row: dict, source: str, shuffle_seed: int = 0):
    return _keyed_row_to_item(source, row["id"], row["question"], row["choices"]["text"],
                              row["choices"]["label"], row["answerKey"], shuffle_seed)


def obqa_row_to_item(row: dict, shuffle_seed: int = 0):
    return _keyed_row_to_item("openbookqa", row["id"], row["question_stem"], row["choices"]["text"],
                              row["choices"]["label"], row["answerKey"], shuffle_seed)


def rows_to_items(name: str, split: str, rows: Iterable[dict], shuffle_seed: int = 0):
    """Convert raw rows of one dataset split. Returns (items, filtered, modified), where filtered
    lists {id, reason} for every excluded row and modified lists {id, note} for every row kept
    after removing a repeated wrong choice."""
    items, filtered, modified = [], [], []
    for i, row in enumerate(rows):
        if name == "sciq":
            item, note = sciq_row_to_item(row, split, i, shuffle_seed)
            rid = f"{split}-{i}"
        elif name in ("arc_easy", "arc_challenge"):
            item, note = arc_row_to_item(row, name, shuffle_seed)
            rid = row["id"]
        elif name == "openbookqa":
            item, note = obqa_row_to_item(row, shuffle_seed)
            rid = row["id"]
        else:
            raise ValueError(f"unknown dataset {name!r}; expected one of {sorted(HF_SOURCES)}")
        if item is None:
            filtered.append({"id": f"{name}/{rid}", "reason": note})
        else:
            items.append(item)
            if note:
                modified.append({"id": item.uid, "note": note})
    return items, filtered, modified


def load_items(name: str, split: str, shuffle_seed: int = 0, revision: str | None = "pinned"):
    """Download one split from Hugging Face and convert it. Returns (items, info), where info
    records the source, the dataset revision, row counts and the filtered rows. revision="pinned"
    uses PINNED_REVISIONS; None uses the latest commit."""
    import datasets  # imported here so the rest of this module does not need it

    repo, config = HF_SOURCES[name]
    if revision == "pinned":
        revision = PINNED_REVISIONS.get(repo)
    ds = datasets.load_dataset(repo, config, split=split, revision=revision)
    items, filtered, modified = rows_to_items(name, split, ds, shuffle_seed)
    info = {"dataset": name, "repo": repo, "config": config, "split": split, "revision": revision,
            "fingerprint": getattr(ds, "_fingerprint", None), "n_rows": len(ds),
            "n_items": len(items), "filtered": filtered, "modified": modified}
    return items, info


# ---------------------------------------------------------------- splits


def dedup_within(items: list[MCItem]):
    """Keep the first occurrence of each content key. Returns (kept, dropped), where dropped
    lists {uid, duplicate_of}."""
    seen, kept, dropped = {}, [], []
    for it in items:
        k = content_key(it.question, it.choices)
        if k in seen:
            dropped.append({"uid": it.uid, "duplicate_of": seen[k]})
        else:
            seen[k] = it.uid
            kept.append(it)
    return kept, dropped


def _content(it: MCItem) -> str:
    return content_key(it.question, it.choices)


def _question(it: MCItem) -> str:
    return normalize_text(it.question)


def drop_overlapping(items: list[MCItem], protected: dict[str, str], reason: str, key=_content):
    """Remove items whose key(item) is in `protected` (key -> uid of the protected copy)."""
    kept, dropped = [], []
    for it in items:
        k = key(it)
        if k in protected:
            dropped.append({"uid": it.uid, "duplicate_of": protected[k], "reason": reason})
        else:
            kept.append(it)
    return kept, dropped


def build_splits(train_pool: list[MCItem], val_pool: list[MCItem], test_sets: dict[str, list[MCItem]],
                 train_sizes=(256, 2048), seeds=(0, 1, 2), n_tune: int = 500, n_cal: int = 500,
                 split_seed: int = 546, drop_same_question: bool = True) -> dict:
    """
    Disjoint tune / calibration partitions from the validation pool, nested training subsets
    from the training pool, and untouched test sets.

    Exact duplicates are removed with priority test > tune/calibration > train: a test set is
    never changed (only its internal duplicates are logged), a validation item that duplicates
    any test item is dropped, and a training item that duplicates any test or validation item
    is dropped. With drop_same_question, an item whose normalised question text matches a
    higher-priority item is also dropped even if its choices differ, since it may share the
    correct answer. If the validation pool has fewer than n_tune + n_cal items, the shortfall is
    taken from the training pool before the training subsets are drawn, and logged.

    For each seed s the training pool is permuted with default_rng(s) and the subset of size m
    is the first m items, so subsets of one seed are nested.
    """
    sizes = sorted(int(m) for m in train_sizes)
    log = {"within_test_duplicates": {}, "dropped": [], "notes": []}

    def protected(items):
        content, question = {}, {}
        for it in items:
            content.setdefault(_content(it), it.uid)
            question.setdefault(_question(it), it.uid)
        return content, question

    def drop_against(items, keys, what, where):
        content, question = keys
        items, d = drop_overlapping(items, content, f"{what} item duplicates a {where} item")
        log["dropped"].extend(d)
        if drop_same_question:
            items, d = drop_overlapping(items, question, f"{what} item has the same question as a {where} item",
                                        key=_question)
            log["dropped"].extend(d)
        return items

    for name, items in test_sets.items():
        log["within_test_duplicates"][name] = dedup_within(items)[1]
    test_keys = protected([it for items in test_sets.values() for it in items])

    val, d = dedup_within(val_pool)
    log["dropped"] += [{**x, "reason": "duplicate within validation"} for x in d]
    val = drop_against(val, test_keys, "validation", "test")

    train, d = dedup_within(train_pool)
    log["dropped"] += [{**x, "reason": "duplicate within training pool"} for x in d]
    train = drop_against(train, test_keys, "training", "test")
    train = drop_against(train, protected(val), "training", "validation")

    rng = np.random.default_rng(split_seed)
    val = [val[i] for i in rng.permutation(len(val))]
    shortfall = max(0, n_tune + n_cal - len(val))
    if shortfall:
        train = [train[i] for i in rng.permutation(len(train))]
        val, train = val + train[:shortfall], train[shortfall:]
        log["notes"].append(f"validation pool short by {shortfall}; took them from the training pool")
    tune, cal = val[:n_tune], val[n_tune:n_tune + n_cal]

    if sizes and sizes[-1] > len(train):
        raise ValueError(f"largest training size {sizes[-1]} exceeds the {len(train)} available items")
    train_subsets = {}
    for s in seeds:
        order = np.random.default_rng(s).permutation(len(train))
        train_subsets[int(s)] = {m: [train[i] for i in order[:m]] for m in sizes}

    return {"train": train_subsets, "tune": tune, "calibration": cal, "test": dict(test_sets),
            "train_pool_size": len(train), "log": log,
            "settings": {"train_sizes": sizes, "seeds": [int(s) for s in seeds], "n_tune": n_tune,
                         "n_cal": n_cal, "split_seed": split_seed}}


def fixed_subset(items: list[MCItem], n: int | None, seed: int = 546) -> list[MCItem]:
    """A fixed random subset of n items (all items if n is None or n >= len(items)), returned in
    the original order, so the same IDs are used for every method."""
    if n is None or n >= len(items):
        return list(items)
    keep = np.sort(np.random.default_rng(seed).choice(len(items), size=n, replace=False))
    return [items[i] for i in keep]


def _entries(items: list[MCItem]) -> list[dict]:
    return [{"uid": it.uid, "perm": list(it.perm), "label": it.label, "hash": item_hash(it)}
            for it in items]


def manifest(splits: dict, sources: dict | None = None) -> dict:
    """JSON-ready record of every partition: uid, choice permutation, label and content hash.
    Training subsets are stored once per seed in draw order; the subset of size m is the first
    m entries."""
    largest = splits["settings"]["train_sizes"][-1]
    return {
        "settings": splits["settings"],
        "sources": sources or {},
        "train_pool_size": splits["train_pool_size"],
        "train": {str(s): _entries(sub[largest]) for s, sub in splits["train"].items()},
        "tune": _entries(splits["tune"]),
        "calibration": _entries(splits["calibration"]),
        "test": {name: _entries(items) for name, items in splits["test"].items()},
        "log": splits["log"],
    }


def items_from_manifest(entries: list[dict], pool: dict[str, MCItem]) -> list[MCItem]:
    """Rebuild items listed in a manifest from a {uid: item} pool, checking each content hash."""
    out = []
    for e in entries:
        it = pool[e["uid"]]
        if item_hash(it) != e["hash"]:
            raise ValueError(f"content hash mismatch for {e['uid']}: data changed since the manifest")
        out.append(it)
    return out


def prompt_text(item: MCItem) -> str:
    """User message: the question, lettered choices and an instruction to answer with the letter."""
    lines = [f"Question: {item.question}"]
    lines += [f"{LETTERS[j]}. {c}" for j, c in enumerate(item.choices)]
    letters = ", ".join(LETTERS[: len(item.choices)])
    return ("Answer the following multiple-choice question.\n\n" + "\n".join(lines)
            + f"\n\nRespond with only the letter of the correct answer ({letters}).")


if __name__ == "__main__":
    import common

    sources, items = {}, {}
    for name, split in [("sciq", "train"), ("sciq", "validation"), ("sciq", "test"),
                        ("arc_easy", "test"), ("arc_challenge", "test"), ("openbookqa", "test")]:
        items[(name, split)], info = load_items(name, split)
        sources[f"{name}/{split}"] = info
        print(f"{name:14s} {split:10s} rows {info['n_rows']:6d}  items {info['n_items']:6d}  "
              f"filtered {len(info['filtered'])}  kept after removing a repeated wrong choice "
              f"{len(info['modified'])}")

    tests = {n: items[(n, "test")] for n in ("sciq", "arc_easy", "arc_challenge", "openbookqa")}
    splits = build_splits(items[("sciq", "train")], items[("sciq", "validation")], tests)
    path = common.save_json(manifest(splits, sources), common.MANIFEST_DIR / "sciq_splits.json")

    log = splits["log"]
    print(f"training pool after de-duplication: {splits['train_pool_size']}")
    print(f"tune {len(splits['tune'])}, calibration {len(splits['calibration'])}")
    reasons = {}
    for x in log["dropped"]:
        reasons[x["reason"]] = reasons.get(x["reason"], 0) + 1
    for r, c in reasons.items():
        print(f"  dropped {c:4d}: {r}")
    for n, d in log["within_test_duplicates"].items():
        print(f"  within-test duplicates kept in {n}: {len(d)}")
    for note in log["notes"]:
        print(f"  note: {note}")
    print(f"saved {path}")
