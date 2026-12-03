"""
SGLD over LoRA adapter parameters, warm-started from a train_lora.py fit.

Each iteration draws b training questions uniformly with replacement, computes the gradient
g_mean of their mean NLL, and applies (samplers.SGLD)

    theta <- theta - (eps_t / 2) (N * g_mean + theta / sigma0^2) + sqrt(eps_t * T) * xi,

targeting p(theta | D)^(1/T) with the same Gaussian prior as the warm start. Step sizes, noise
and retained draws follow a schedules.Plan: a constant step with burn-in, or the cyclical cosine
schedule of Zhang et al. (2020) with a noise-free exploration stage at the start of each cycle.
Retained draws (LoRA tensors only, float32) are saved stacked in draws.safetensors.

Predictive-space diagnostics on a fixed subset of the tune split are recorded for every retained
draw: NLL and accuracy of that draw, the fraction of questions whose predicted answer differs
from the warm start and from the previous draw, the mean total-variation distance to both, and
the adapter norm. The per-draw tune probabilities are saved for autocorrelation and ESS.

Divergence (non-finite loss or adapter norm above --max-norm) stops the run with status
"diverged"; the draws retained so far are kept.

Output: <out-root>/sgld/<model>/<tag>/{draws.safetensors, diag_probs.npz, meta.json}.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import common
import numpy as np
import torch
from lora_utils import (Timer, adapter_sq_norm, adapter_state, add_lora, fmt, is_done, load_adapter_state,
                        load_model, lora_config_of, lora_params, mean_nll, model_tag, peak_memory_mb,
                        read_adapter, reset_peak, run_metadata, save_draws)
from samplers import SAMPLERS
from schedules import make_plan
from scoring import label_token_ids, score_items
from splits import load_splits, train_subset


def sgld_tag(prefix: str, schedule: str, size: int, seed: int, chain: int, sigma0: float, eps: float, T: float) -> str:
    return f"{prefix}{schedule}_n{size}_s{seed}_c{chain}_sig{fmt(sigma0)}_eps{fmt(eps)}_T{fmt(T)}"


def chain_seed(seed: int, chain: int, schedule: str, temperature: float) -> int:
    return 10_000 + 1000 * int(seed) + 10 * int(chain) + (5 if schedule == "cyclical" else 0) + int(temperature != 1.0)


def predictive_compare(p: np.ndarray, q: np.ndarray) -> dict:
    return {"disagree": float(np.mean(p.argmax(1) != q.argmax(1))),
            "tv": float(np.mean(0.5 * np.abs(p - q).sum(1)))}


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--warm-start", type=Path, required=True, help="train_lora.py output folder")
    ap.add_argument("--sampler", default="sgld", choices=sorted(SAMPLERS))
    ap.add_argument("--schedule", default="constant", choices=["constant", "cyclical"])
    ap.add_argument("--eps", type=float, required=True, help="step size (constant) or eps0 (cyclical)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--n-steps", type=int, default=4000)
    ap.add_argument("--burn-in", type=int, default=1000, help="constant schedule only")
    ap.add_argument("--n-draws", type=int, default=32)
    ap.add_argument("--n-cycles", type=int, default=4, help="cyclical schedule only")
    ap.add_argument("--explore-frac", type=float, default=0.25, help="cyclical schedule only")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--chain", type=int, default=0)
    ap.add_argument("--diag-subset", type=int, default=200, help="first n tune items for diagnostics")
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-norm", type=float, default=1e4)
    ap.add_argument("--tag-prefix", default="")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out-root", type=Path, default=common.RESULTS_DIR)
    ap.add_argument("--force", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    warm_state, warm_meta = read_adapter(args.warm_start)
    args.model, args.revision = warm_meta["model"], warm_meta.get("model_revision")
    sigma0, size, seed = warm_meta["sigma0"], warm_meta["train_size"], warm_meta["seed"]
    tag = sgld_tag(args.tag_prefix, args.schedule, size, seed, args.chain, sigma0, args.eps, args.temperature)
    out = Path(args.out_root) / "sgld" / model_tag(args.model) / tag
    if is_done(out) and not args.force:
        print(f"skip (done): {out}")
        return out

    plan = make_plan(args.schedule, args.n_steps, args.eps, args.n_draws, burn_in=args.burn_in,
                     n_cycles=args.n_cycles, explore_frac=args.explore_frac)
    splits = load_splits(args.manifest) if args.manifest else load_splits()
    train = train_subset(splits, seed, size)
    diag_items = splits["tune"][: args.diag_subset]
    n = len(train)

    model, tok = load_model(args.model, args.revision, args.dtype, args.device)
    cfg = lora_config_of(warm_meta)
    model = add_lora(model, cfg["rank"], cfg["alpha"], cfg["targets"])
    load_adapter_state(model, warm_state)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    label_ids = label_token_ids(tok)
    params = lora_params(model)

    cseed = chain_seed(seed, args.chain, args.schedule, args.temperature)
    noise_gen = torch.Generator(device=params[0].device).manual_seed(cseed)
    batch_gen = torch.Generator().manual_seed(cseed + 1)
    sampler = SAMPLERS[args.sampler](params, n_data=n, sigma0=sigma0, temperature=args.temperature,
                                     generator=noise_gen)

    def diag_probs():
        res = score_items(model, tok, diag_items, label_ids, batch_size=args.eval_batch_size)
        return res["probs"], res["labels"]

    p_warm, diag_labels = diag_probs()
    keep = set(int(k) for k in plan.keep)
    draws, draw_probs, draw_diag, trace = [], [], [], []
    status, p_prev = "done", p_warm

    reset_peak(args.device)
    timer, eval_timer = Timer(args.device), Timer(args.device)
    timer.start()
    for t in range(plan.n_steps):
        model.train()
        idx = torch.randint(0, n, (args.batch_size,), generator=batch_gen).tolist()
        loss = mean_nll(model, tok, [train[i] for i in idx], label_ids, args.device)
        loss.backward()
        sampler.step(float(plan.eps[t]), add_noise=bool(plan.noise[t]))
        for p in params:
            p.grad = None
        loss_v = loss.detach().item()
        norm = float(adapter_sq_norm(model) ** 0.5)
        if not np.isfinite(loss_v) or not np.isfinite(norm) or norm > args.max_norm:
            status = "diverged"
            trace.append({"t": t, "eps": float(plan.eps[t]), "nll": loss_v, "norm": norm})
            print(f"diverged at step {t}: loss {loss_v}, adapter norm {norm}")
            break
        if t % args.log_every == 0:
            trace.append({"t": t, "eps": float(plan.eps[t]), "noise": bool(plan.noise[t]), "nll": loss_v,
                          "energy": sampler.energy(loss_v), "norm": norm, "cycle": int(plan.cycle[t])})
        if t in keep:
            draws.append(adapter_state(model))
            timer.stop()
            eval_timer.start()
            p, _ = diag_probs()
            eval_timer.stop()
            timer.start()
            lp = np.log(np.clip(p[np.arange(len(diag_labels)), diag_labels], 1e-12, None))
            rec = {"draw": len(draws) - 1, "t": t, "cycle": int(plan.cycle[t]), "norm": norm,
                   "nll": float(-lp.mean()), "accuracy": float(np.mean(p.argmax(1) == diag_labels))}
            rec.update({f"{k}_vs_warm": v for k, v in predictive_compare(p, p_warm).items()})
            rec.update({f"{k}_vs_prev": v for k, v in predictive_compare(p, p_prev).items()})
            draw_diag.append(rec)
            draw_probs.append(p)
            p_prev = p
            print(f"draw {rec['draw']:2d} t={t:5d}  diag nll {rec['nll']:.4f} acc {rec['accuracy']:.3f}  "
                  f"disagree warm {rec['disagree_vs_warm']:.3f} prev {rec['disagree_vs_prev']:.3f}  norm {norm:.3f}")
    seconds = timer.stop()

    out.mkdir(parents=True, exist_ok=True)
    if draws:
        save_draws(out, draws)
        avg = np.mean(draw_probs, axis=0)
        avg_nll = float(-np.mean(np.log(np.clip(avg[np.arange(len(diag_labels)), diag_labels], 1e-12, None))))
        np.savez_compressed(out / "diag_probs.npz", probs=np.array(draw_probs, dtype=np.float32),
                            warm=p_warm.astype(np.float32), labels=diag_labels,
                            uids=np.array([it.uid for it in diag_items]))
    else:
        avg_nll = float("nan")
    warm_nll = float(-np.mean(np.log(np.clip(p_warm[np.arange(len(diag_labels)), diag_labels], 1e-12, None))))
    meta = run_metadata(args, args.device, None, {
        "status": status, "stage": "sgld", "tag": tag, "model": args.model,
        "model_revision": warm_meta.get("model_revision"), "warm_start": str(args.warm_start),
        "warm_start_tag": warm_meta["tag"], "train_size": n, "seed": seed, "chain": args.chain,
        "chain_seed": cseed, "sigma0": sigma0, "temperature": args.temperature, "sampler": args.sampler,
        "schedule": args.schedule, "eps": args.eps, "plan": plan.describe(), "lora": warm_meta["lora"],
        "update": "theta <- theta - (eps/2)(N g_mean + theta/sigma0^2) + sqrt(eps T) xi",
        "manifest_sha": splits["manifest_sha"], "batch_size": args.batch_size,
        "n_draws_saved": len(draws), "diag_subset": len(diag_items), "diag_warm_nll": warm_nll,
        "diag_avg_nll": avg_nll, "draw_diagnostics": draw_diag, "trace": trace,
        "gradient_evaluations": (trace[-1]["t"] + 1 if status == "diverged" else plan.n_steps) * args.batch_size,
        "sampling_seconds": seconds, "diag_eval_seconds": eval_timer.seconds,
        "seconds_per_step": seconds / plan.n_steps, "peak_memory_mb": peak_memory_mb(args.device),
    })
    common.save_json(meta, out / "meta.json")
    print(f"saved {out}  status {status}  draws {len(draws)}  diag NLL warm {warm_nll:.4f} -> avg {avg_nll:.4f}")
    return out


if __name__ == "__main__":
    main()
