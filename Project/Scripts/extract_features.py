"""
Frozen-model features for the Bayesian last-layer study.

For every question in the training subsets (the union over data seeds of the largest nested
subset), the tune and calibration splits and the fixed test subsets, saves the final-layer
hidden state h(x) at the last prompt token (after the final norm), together with the pretrained
output-layer rows W0 of the answer letters, so that the frozen model's choice logits are
z_k = h(x)' W0[k] (+ bias). The frozen probabilities are saved too, and the script checks that
h' W0 reproduces them.

Tied embeddings: in Qwen2.5-0.5B/1.5B the output layer shares its weights with the input
embedding. The last-layer model treats the letter rows as free output parameters while the
features stay those of the frozen model, i.e. it unties the output rows; the tie status is
recorded.

Output: <out-root>/last_layer/<model>/features.npz (+ .json).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import common
import numpy as np
import torch
from lora_utils import Timer, load_model, model_commit, model_tag, peak_memory_mb, reset_peak, run_metadata
from scoring import decoder_and_head, label_token_ids, score_items
from splits import TEST_SETS, eval_sets, load_splits


def union_train(splits: dict, max_per_seed: int | None = None):
    """Union of the seeds' training draw orders, and each seed's order as indices into the union."""
    items, pos, idx = [], {}, {}
    for s, seq in sorted(splits["train"].items()):
        seq = seq[:max_per_seed] if max_per_seed else seq
        order = []
        for it in seq:
            if it.uid not in pos:
                pos[it.uid] = len(items)
                items.append(it)
            order.append(pos[it.uid])
        idx[int(s)] = np.array(order)
    return items, idx


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--sets", nargs="+", default=["tune", "calibration", *TEST_SETS])
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--subset-seed", type=int, default=546)
    ap.add_argument("--n-val", type=int, default=None, help="smoke tests only: first n tune/calibration items")
    ap.add_argument("--max-train-per-seed", type=int, default=None, help="for smoke tests")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out-root", type=Path, default=common.RESULTS_DIR)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)

    out = Path(args.out_root) / "last_layer" / model_tag(args.model) / "features.npz"
    if out.exists() and out.with_suffix(".json").exists() and not args.force:
        print(f"skip (done): {out}")
        return out

    splits = load_splits(args.manifest) if args.manifest else load_splits()
    sets = eval_sets(splits, args.sets, args.n_test, args.subset_seed,
                     record=Path(args.out_root) / "manifests" / "eval_subsets.json", n_val=args.n_val)
    train_items, train_idx = union_train(splits, args.max_train_per_seed)
    sets = {"train": train_items, **sets}

    model, tok = load_model(args.model, args.revision, args.dtype, args.device)
    label_ids = label_token_ids(tok)
    _, head = decoder_and_head(model)
    W0 = head.weight[torch.as_tensor(label_ids, device=head.weight.device)].float().cpu().numpy()
    bias = (head.bias[torch.as_tensor(label_ids, device=head.bias.device)].float().cpu().numpy()
            if getattr(head, "bias", None) is not None else None)
    emb = model.get_input_embeddings()
    tied = bool(getattr(model.config, "tie_word_embeddings", False)) and head.weight.data_ptr() == emb.weight.data_ptr()

    arrays, check = {"W0": W0, "label_ids": np.array(label_ids)}, {}
    if bias is not None:
        arrays["bias"] = bias
    for s, idx in train_idx.items():
        arrays[f"train_seed{s}__order"] = idx
    reset_peak(args.device)
    timer = Timer(args.device).start()
    for name, items in sets.items():
        res = score_items(model, tok, items, label_ids, batch_size=args.batch_size, return_features=True)
        H, K = res["features"], res["probs"].shape[1]
        z = H.astype(np.float64) @ W0[:K].T.astype(np.float64) + (0 if bias is None else bias[:K])
        z = np.where(np.arange(K)[None] < res["n_choices"][:, None], z, -np.inf)
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        check[name] = float(np.abs(p - res["probs"]).max())
        arrays.update({f"{name}__features": H, f"{name}__probs": res["probs"].astype(np.float32),
                       f"{name}__labels": res["labels"], f"{name}__n_choices": res["n_choices"],
                       f"{name}__uids": np.array([it.uid for it in items])})
        print(f"{name:14s} n={len(items):5d}  d={H.shape[1]}  max |p(hW0) - p_model| = {check[name]:.2e}")
    seconds = timer.stop()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    meta = run_metadata(args, args.device, model, {
        "status": "done", "stage": "features", "model": args.model,
        "model_revision": model_commit(model, args.model, args.revision), "tied_embeddings": tied,
        "hidden_size": int(W0.shape[1]), "label_ids": label_ids, "has_bias": bias is not None,
        "sets": {k: len(v) for k, v in sets.items()}, "reconstruction_max_abs_error": check,
        "manifest_sha": splits["manifest_sha"], "seconds": seconds, "peak_memory_mb": peak_memory_mb(args.device),
    })
    common.save_json(meta, out.with_suffix(".json"))
    print(f"saved {out}  ({seconds:.1f}s, tied embeddings: {tied})")
    return out


if __name__ == "__main__":
    main()
