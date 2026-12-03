"""
Evaluate a frozen model, one or more LoRA adapters (a single fit or an ensemble), or the retained
draws of an SGLD run on the fixed evaluation sets: tune, calibration, and a fixed subset of
--n-test IDs of every test set (the same IDs for every method; see splits.eval_sets).

For each of the M adapter states the choice probabilities of every question are saved, so that
M-prefix posterior averages p_bar_M = (1/M) sum_m p_m (probabilities, not logits) can be formed
offline for M = 1, 2, 4, 8, 16, 32.

Sources:
    --kind frozen                       the base model without adapters (M = 1)
    --kind adapters --sources D1 [D2..] train_lora.py folders; M = number of folders
    --kind draws --sources D            an sgld_lora.py folder; M = retained draws (<= --max-draws)

Output: <out-root>/eval/<model>/<method>/<cell>.npz with arrays <set>__probs (M, n, K),
<set>__labels, <set>__n_choices and <set>__uids, and a .json with timings (per-state wall-clock
time, peak memory) and the source metadata.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import common
import numpy as np
import torch
from lora_utils import (Timer, add_lora, load_adapter_state, load_model, lora_config_of, model_tag,
                        peak_memory_mb, read_adapter, read_draws, reset_peak, run_metadata)
from scoring import label_token_ids, score_items
from splits import TEST_SETS, eval_sets, load_splits


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=["frozen", "adapters", "draws"])
    ap.add_argument("--sources", type=Path, nargs="*", default=[])
    ap.add_argument("--method", required=True, help="method name, e.g. lora, ensemble, sgld, csgld, frozen")
    ap.add_argument("--cell", default=None, help="output file stem (default: from the first source)")
    ap.add_argument("--model", default=None, help="required for --kind frozen; otherwise read from the source")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--max-draws", type=int, default=32)
    ap.add_argument("--sets", nargs="+", default=["tune", "calibration", *TEST_SETS])
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--subset-seed", type=int, default=546)
    ap.add_argument("--n-val", type=int, default=None, help="smoke tests only: first n tune/calibration items")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out-root", type=Path, default=common.RESULTS_DIR)
    ap.add_argument("--force", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    if args.threads:
        torch.set_num_threads(args.threads)

    source_meta = []
    if args.kind == "frozen":
        if not args.model:
            raise SystemExit("--model is required with --kind frozen")
        states = [None]
        cell = args.cell or "frozen"
    elif args.kind == "adapters":
        if not args.sources:
            raise SystemExit("--sources required")
        states = []
        for s in args.sources:
            st, meta = read_adapter(s)
            states.append(st)
            source_meta.append(meta)
        cell = args.cell or source_meta[0]["tag"]
    else:
        if len(args.sources) != 1:
            raise SystemExit("--kind draws takes exactly one sgld folder")
        states = read_draws(args.sources[0], args.max_draws)
        source_meta = [common.load_json(Path(args.sources[0]) / "meta.json")]
        cell = args.cell or source_meta[0]["tag"]
    if source_meta:
        args.model = source_meta[0]["model"]
        args.revision = args.revision or source_meta[0].get("model_revision")
        cfgs = {str(lora_config_of(m)) for m in source_meta}
        if len(cfgs) != 1:
            raise SystemExit("sources have different LoRA configurations")

    out_npz = Path(args.out_root) / "eval" / model_tag(args.model) / args.method / f"{cell}.npz"
    out_json = out_npz.with_suffix(".json")
    if out_npz.exists() and out_json.exists() and is_done_json(out_json) and not args.force:
        print(f"skip (done): {out_npz}")
        return out_npz

    splits = load_splits(args.manifest) if args.manifest else load_splits()
    sets = eval_sets(splits, args.sets, args.n_test, args.subset_seed,
                     record=Path(args.out_root) / "manifests" / "eval_subsets.json", n_val=args.n_val)
    model, tok = load_model(args.model, args.revision, args.dtype, args.device)
    if source_meta:
        cfg = lora_config_of(source_meta[0])
        model = add_lora(model, cfg["rank"], cfg["alpha"], cfg["targets"])
    label_ids = label_token_ids(tok)

    arrays = {}
    for name, items in sets.items():
        arrays[f"{name}__labels"] = np.array([it.label for it in items])
        arrays[f"{name}__n_choices"] = np.array([len(it.choices) for it in items])
        arrays[f"{name}__uids"] = np.array([it.uid for it in items])
    probs = {name: [] for name in sets}
    per_state_seconds = []
    reset_peak(args.device)
    total = Timer(args.device).start()
    for m, state in enumerate(states):
        timer = Timer(args.device).start()
        if state is not None:
            load_adapter_state(model, state)
        for name, items in sets.items():
            probs[name].append(score_items(model, tok, items, label_ids, batch_size=args.batch_size)["probs"])
        per_state_seconds.append(timer.stop())
        print(f"state {m + 1}/{len(states)} scored in {per_state_seconds[-1]:.1f}s")
    seconds = total.stop()
    for name in sets:
        arrays[f"{name}__probs"] = np.array(probs[name], dtype=np.float32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **arrays)
    first = source_meta[0] if source_meta else {}
    meta = run_metadata(args, args.device, model if not source_meta else None, {
        "status": "done", "stage": "eval", "method": args.method, "cell": cell, "kind": args.kind,
        "model": args.model, **({"model_revision": first.get("model_revision")} if source_meta else {}),
        "n_states": len(states), "sets": {k: len(v) for k, v in sets.items()},
        "n_test": args.n_test, "subset_seed": args.subset_seed, "manifest_sha": splits["manifest_sha"],
        "train_size": first.get("train_size"), "seed": first.get("seed"), "chain": first.get("chain", 0),
        "member": first.get("member"), "sigma0": first.get("sigma0"), "temperature": first.get("temperature"),
        "schedule": first.get("schedule"), "eps": first.get("eps"),
        "sources": [str(s) for s in args.sources], "source_tags": [m.get("tag") for m in source_meta],
        "source_status": [m.get("status") for m in source_meta],
        "eval_seconds": seconds, "seconds_per_state": per_state_seconds,
        "peak_memory_mb": peak_memory_mb(args.device),
        "source_train_seconds": [m.get("train_seconds", m.get("sampling_seconds")) for m in source_meta],
    })
    common.save_json(meta, out_json)
    print(f"saved {out_npz}  ({seconds:.1f}s for {len(states)} state(s))")
    return out_npz


def is_done_json(path: Path) -> bool:
    try:
        return common.load_json(path).get("status") == "done"
    except Exception:
        return False


if __name__ == "__main__":
    main()
