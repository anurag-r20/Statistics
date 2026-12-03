"""
Ordinary LoRA fine-tuning: the MAP estimate under the Gaussian adapter prior.

Trains rank-r LoRA adapters on the q_proj and v_proj matrices (dropout 0) on the nested training
subset of size N for data seed s, minimising per minibatch

    mean NLL + w_t ||theta||^2 / (2 sigma0^2 N),

with AdamW (weight_decay = 0, because the prior term is explicit). During a warm-up of
`warmup_steps` the learning rate and the prior weight w_t both rise linearly from 0 to 1: with
B = 0 at initialisation the only gradient on A is the prior's, and Adam's per-coordinate
normalisation would otherwise shrink A at the full learning rate before B has moved. After the
warm-up the objective is exactly the MAP objective. The tune split's NLL is evaluated after every
epoch and the best epoch's adapter is kept (patience `patience` epochs).

Ensemble members: member 0 is the replicate fit (torch seed = data seed); members 1, 2, ... use
the same training subset with torch seeds from lora_utils.member_seed, so they differ only in the
initialisation of A and the minibatch order.

Budget-matched continuation (--continue-from DIR --continue-steps K): loads a fitted adapter and
takes K further AdamW steps on the full MAP objective, with minibatches drawn uniformly with
replacement as in SGLD, so ordinary LoRA can receive the same number of gradient evaluations as
a sampling run.

Output: <out-root>/lora/<model>/<tag>/{adapter.safetensors, meta.json}; finished runs are
skipped unless --force.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import common
import metrics
import torch
from lora_utils import (Timer, add_lora, adapter_sq_norm, adapter_state, fmt, is_done, load_adapter_state,
                        load_model, lora_params, mean_nll, member_seed, model_tag, n_adapter_params,
                        peak_memory_mb, read_adapter, reset_peak, run_metadata, save_adapter, steps_per_epoch)
from scoring import label_token_ids, score_items
from splits import load_splits, train_subset


def lora_tag(size: int, seed: int, member: int, sigma0: float) -> str:
    return f"n{size}_s{seed}_m{member}_sig{fmt(sigma0)}"


def evaluate(model, tok, items, label_ids, batch_size) -> dict:
    res = score_items(model, tok, items, label_ids, batch_size=batch_size)
    return {"nll": metrics.nll(res["probs"], res["labels"]), "accuracy": metrics.accuracy(res["probs"], res["labels"])}


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--train-size", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0, help="data seed (selects the nested training subset)")
    ap.add_argument("--member", type=int, default=0, help="ensemble member index (0 = replicate fit)")
    ap.add_argument("--sigma0", type=float, default=0.05, help="prior SD of every adapter entry")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--targets", nargs="+", default=["q_proj", "v_proj"])
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--max-epochs", type=int, default=None,
                    help="default: enough epochs for about --target-steps steps (3 to 30)")
    ap.add_argument("--target-steps", type=int, default=800)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--warmup-steps", type=int, default=None, help="default: min(100, steps per epoch)")
    ap.add_argument("--tune-subset", type=int, default=None, help="evaluate only the first n tune items per epoch")
    ap.add_argument("--continue-from", type=Path, default=None)
    ap.add_argument("--continue-steps", type=int, default=0)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out-root", type=Path, default=common.RESULTS_DIR)
    ap.add_argument("--force", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    tag = lora_tag(args.train_size, args.seed, args.member, args.sigma0)
    if args.continue_from is not None:
        tag = f"{tag}_cont{args.continue_steps}"
    out = Path(args.out_root) / "lora" / model_tag(args.model) / tag
    if is_done(out) and not args.force:
        print(f"skip (done): {out}")
        return out

    splits = load_splits(args.manifest) if args.manifest else load_splits()
    train = train_subset(splits, args.seed, args.train_size)
    tune = splits["tune"][: args.tune_subset] if args.tune_subset else splits["tune"]
    n = len(train)
    tseed = member_seed(args.seed, args.member)

    model, tok = load_model(args.model, args.revision, args.dtype, args.device)
    model = add_lora(model, args.rank, args.alpha, args.targets, seed=tseed)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    label_ids = label_token_ids(tok)
    params = lora_params(model)
    gen = torch.Generator().manual_seed(tseed)

    if args.continue_from is not None:
        state, src_meta = read_adapter(args.continue_from)
        load_adapter_state(model, state)
        if abs(src_meta["sigma0"] - args.sigma0) > 1e-12:
            raise ValueError("--sigma0 differs from the adapter being continued")

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    spe = steps_per_epoch(n, args.batch_size)
    warmup = args.warmup_steps if args.warmup_steps is not None else min(100, spe)
    max_epochs = args.max_epochs or min(30, max(3, math.ceil(args.target_steps / spe)))

    def take_step(step, idx, prior_ramp: bool):
        w = min(1.0, (step + 1) / warmup) if warmup > 0 else 1.0
        for g in opt.param_groups:
            g["lr"] = args.lr * w
        loss_nll = mean_nll(model, tok, [train[i] for i in idx], label_ids, args.device)
        prior = sum((p ** 2).sum() for p in params) / (2.0 * args.sigma0 ** 2 * n)
        loss = loss_nll + (w if prior_ramp else 1.0) * prior
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        return loss_nll.detach().item(), prior.detach().item()

    reset_peak(args.device)
    timer = Timer(args.device).start()
    curve, log = [], []
    status = "done"
    if args.continue_from is None:
        best = {"nll": float("inf")}
        best_state, bad, step = adapter_state(model), 0, 0
        for epoch in range(1, max_epochs + 1):
            model.train()
            perm = torch.randperm(n, generator=gen).tolist()
            for b in range(spe):
                nll_b, prior_b = take_step(step, perm[b * args.batch_size:(b + 1) * args.batch_size], True)
                if step % 25 == 0:
                    log.append({"step": step, "nll": nll_b, "prior_term": prior_b})
                step += 1
            ev = evaluate(model, tok, tune, label_ids, args.eval_batch_size)
            ev.update({"epoch": epoch, "step": step, "adapter_norm": float(adapter_sq_norm(model) ** 0.5)})
            curve.append(ev)
            print(f"epoch {epoch:2d}  step {step:5d}  tune nll {ev['nll']:.4f}  acc {ev['accuracy']:.3f}")
            if ev["nll"] < best["nll"]:
                best, best_state, bad = ev, adapter_state(model), 0
            else:
                bad += 1
                if bad >= args.patience:
                    break
        load_adapter_state(model, best_state)
        total_steps, best_epoch = step, best["epoch"]
    else:
        model.train()
        for step in range(args.continue_steps):
            idx = torch.randint(0, n, (args.batch_size,), generator=gen).tolist()
            nll_b, prior_b = take_step(step, idx, False)
            if step % 25 == 0:
                log.append({"step": step, "nll": nll_b, "prior_term": prior_b})
        ev = evaluate(model, tok, tune, label_ids, args.eval_batch_size)
        curve.append({**ev, "step": args.continue_steps})
        total_steps, best_epoch = args.continue_steps, None
    seconds = timer.stop()

    meta = run_metadata(args, args.device, model, {
        "status": status, "stage": "lora", "tag": tag, "model": args.model,
        "train_size": n, "seed": args.seed, "member": args.member, "torch_seed": tseed,
        "sigma0": args.sigma0, "lora": {"rank": args.rank, "alpha": args.alpha, "targets": args.targets},
        "n_adapter_params": n_adapter_params(model),
        "manifest_sha": splits["manifest_sha"], "train_uids_head": [it.uid for it in train[:5]],
        "objective": "mean NLL + ||theta||^2 / (2 sigma0^2 N)", "lr": args.lr, "batch_size": args.batch_size,
        "warmup_steps": warmup, "max_epochs": max_epochs, "steps_per_epoch": spe,
        "best_epoch": best_epoch, "total_steps": total_steps, "tune_curve": curve, "train_log": log,
        "continued_from": str(args.continue_from) if args.continue_from else None,
        "gradient_evaluations": total_steps * args.batch_size,
        "train_seconds": seconds, "seconds_per_step": seconds / max(total_steps, 1),
        "peak_memory_mb": peak_memory_mb(args.device),
    })
    save_adapter(out, adapter_state(model), meta)
    print(f"saved {out}  ({seconds:.1f}s, best epoch {best_epoch})")
    return out


if __name__ == "__main__":
    main()
