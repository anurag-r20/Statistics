"""
Evaluate a frozen (not fine-tuned) chat model on multiple-choice test sets.

For each dataset, scores every question (or a fixed random subset of IDs), and saves the
per-question choice probabilities, summary metrics and run metadata to
Project/Results/frozen/<model>__<dataset>-<split>[_n<subset>].json.

Examples:
    python Project/Scripts/eval_frozen.py --model Qwen/Qwen2.5-0.5B-Instruct --subset 100
    python Project/Scripts/eval_frozen.py --model Qwen/Qwen2.5-1.5B-Instruct --device cuda \
        --dtype bfloat16 --datasets sciq arc_easy arc_challenge openbookqa
"""

from __future__ import annotations

import argparse
import platform
import resource
import time

import common  # noqa: F401  (puts the repository root and Scripts on sys.path)
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import metrics
from data import HF_SOURCES, fixed_subset, item_hash, load_items
from scoring import (build_prompt, check_label_tokenization_in_context, label_token_ids,
                     score_items, template_fingerprint)

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def model_commit(model, name: str, revision):
    """Commit of the model weights: from the loaded config, else from the hub, else None."""
    sha = getattr(model.config, "_commit_hash", None)
    if sha:
        return sha
    try:
        from huggingface_hub import model_info
        return model_info(name, revision=revision).sha
    except Exception:
        return None


def peak_memory_mb(device: str) -> float:
    if device.startswith("cuda"):
        return torch.cuda.max_memory_allocated() / 2**20
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024   # Linux reports KiB


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--revision", default=None, help="model commit to pin (default: latest)")
    ap.add_argument("--datasets", nargs="+", default=["sciq", "arc_easy", "arc_challenge", "openbookqa"],
                    choices=sorted(HF_SOURCES))
    ap.add_argument("--split", default="test")
    ap.add_argument("--subset", type=int, default=None, help="fixed random subset of this many IDs")
    ap.add_argument("--subset-seed", type=int, default=546)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", choices=sorted(DTYPES))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for torch")
    args = ap.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                                 dtype=DTYPES[args.dtype]).to(args.device)
    model.eval()
    label_ids = label_token_ids(tokenizer)
    model_tag = args.model.split("/")[-1]

    for name in args.datasets:
        items, info = load_items(name, args.split)
        items = fixed_subset(items, args.subset, args.subset_seed)
        for it in items[:20]:
            check_label_tokenization_in_context(tokenizer, it, label_ids)
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()
        res = score_items(model, tokenizer, items, label_ids, batch_size=args.batch_size)
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        wall = time.perf_counter() - start

        summ = metrics.summary(res["probs"], res["labels"])
        suffix = f"_n{args.subset}" if args.subset else ""
        out = {
            "meta": {
                "model": args.model, "model_revision": model_commit(model, args.model, args.revision),
                "dtype": args.dtype, "device": args.device,
                "device_name": torch.cuda.get_device_name() if args.device.startswith("cuda") else platform.processor(),
                "torch": torch.__version__, "transformers": transformers.__version__,
                "dataset": info,
                "subset": args.subset, "subset_seed": args.subset_seed,
                "label_token_ids": label_ids, "chat_template_sha": template_fingerprint(tokenizer),
                "example_prompt": build_prompt(tokenizer, items[0]),
                "max_prompt_tokens": int(res["n_tokens"].max()),
                "mean_prompt_tokens": float(res["n_tokens"].mean()),
                "batch_size": args.batch_size, "wall_seconds": wall,
                "peak_memory_mb": peak_memory_mb(args.device),
            },
            "summary": summ,
            "per_question": [
                {"uid": it.uid, "hash": item_hash(it), "label": int(it.label), "n_choices": len(it.choices),
                 "probs": [round(float(p), 7) for p in res["probs"][i, : len(it.choices)]]}
                for i, it in enumerate(items)
            ],
        }
        path = common.save_json(out, common.RESULTS_DIR / "frozen" / f"{model_tag}__{name}-{args.split}{suffix}.json")
        print(f"{name:14s} n={summ['n']:5d}  acc {summ['accuracy']:.3f}  nll {summ['nll']:.3f}  "
              f"brier {summ['brier']:.3f}  ece {summ['ece']:.3f}  "
              f"err@0.8 {summ['selective_error@0.8']:.3f}  {wall:.1f}s  -> {path.name}")


if __name__ == "__main__":
    main()
