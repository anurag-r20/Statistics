"""
Bayesian last layer: exact reference posterior versus SGLD and SGHMC (CPU, numpy).

Model (last_layer.py): choice logits z_ik = h_i' w_k on frozen features, prior W ~ N(W0, sigma0^2 I)
centred at the pretrained letter rows, trained on the nested subset of size N for data seed s.
The posterior is log-concave, so a long Metropolis-corrected sampler gives a trustworthy
reference against which the stochastic-gradient samplers' bias can be measured, as in HW7 Q1.

Steps
 1. sigma0: a given value, or "auto": the value in --sigma-grid whose MAP has the lowest tune NLL.
 2. MAP by L-BFGS; Hessian H of -log pi at the MAP and its eigen-decomposition.
 3. Reference: --ref-chains whitened-MALA chains (overdispersed starts, step adapted during
    burn-in only), via the repository's metropolis_hastings. Convergence: split-R-hat and ESS of
    every whitened coordinate and of the test log-probabilities of the correct answers.
 4. Sweep of the repository's sgld and sghmc (Stochastic_Gradient_MCMC.py) started at the MAP,
    with step eps = c / lambda_max(H) for c in --eps-c and minibatch sizes --batches, plus SGHMC
    at the matching learning rate eta = alpha eps / 2. For each run, against the reference:
      mean error  sqrt(mean_j ((m_hat_j - m_j) / s_j)^2)  (coordinates, reference SD units),
      SD ratio    mean_j s_hat_j / s_j, also per decile of the Hessian eigenvalues (whitened
                  directions; high curvature = determined by data, low = by the prior),
      predictive  NLL, accuracy, ECE and selective error of the averaged predictive on each
                  test set, and the mean total-variation distance to the reference predictive.

Output: <out-root>/last_layer/<model>/study_n<N>_s<s>.json and reference_n<N>_s<s>.npz.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import common
import metrics
import numpy as np
from diagnostics import ess, split_rhat
from last_layer import (choice_probs, find_map, grad_log_post, hessian, log_post, make_data, predictive_probs,
                        reference_chains, sgmcmc_gradients, whitening_from_hessian)
from Stochastic_Gradient_MCMC import sghmc, sgld

TEST_SETS = ("sciq", "arc_easy", "arc_challenge", "openbookqa")


def load_features(path: Path, seed: int, size: int):
    z = np.load(path, allow_pickle=False)
    meta = common.load_json(Path(path).with_suffix(".json"))
    H_all = lambda name: z[f"{name}__features"].astype(np.float64)
    W0 = z["W0"].astype(np.float64)
    extra = "bias" in z.files
    names = [k.split("__")[0] for k in z.files if k.endswith("__features")]
    sets = {}
    for name in names:
        H = H_all(name)
        if extra:
            H = np.hstack([H, np.ones((len(H), 1))])
        sets[name] = {"H": H, "y": z[f"{name}__labels"], "n_choices": z[f"{name}__n_choices"],
                      "frozen_probs": z[f"{name}__probs"]}
    if extra:
        W0 = np.hstack([W0, z["bias"][:, None]])
    order = z[f"train_seed{seed}__order"][:size]
    if len(order) < size:
        raise ValueError(f"features hold only {len(order)} training items for seed {seed}")
    tr = sets.pop("train")
    sets["train"] = {k: v[order] for k, v in tr.items()}
    return sets, W0, meta


def pad(p, K: int) -> np.ndarray:
    """Probabilities padded with zero columns (or cut) to K columns and renormalised."""
    out = np.zeros((p.shape[0], K))
    k = min(K, p.shape[1])
    out[:, :k] = p[:, :k]
    return out / out.sum(1, keepdims=True)


def summarize_predictive(p, data, ref_p=None) -> dict:
    out = {"accuracy": metrics.accuracy(p, data.y), "nll": metrics.nll(p, data.y), "ece": metrics.ece(p, data.y),
           "brier": metrics.brier(p, data.y), "selective_error@0.8": metrics.selective_error_at_coverage(p, data.y, 0.8)}
    if ref_p is not None:
        out["tv_to_reference"] = float(np.mean(0.5 * np.abs(p - ref_p).sum(1)))
    return out


def compare(samples_theta, ref, wh, evals, ref_pred) -> dict:
    m_hat, s_hat = samples_theta.mean(0), samples_theta.std(0)
    u = wh.to_u(samples_theta)
    su_ratio = u.std(0) / ref["u_sd"]
    dec = np.array_split(np.argsort(wh.eigvals)[::-1], 10)
    out = {"mean_error": float(np.sqrt(np.mean(((m_hat - ref["mean"]) / ref["sd"]) ** 2))),
           "sd_ratio": float(np.mean(s_hat / ref["sd"])),
           "sd_ratio_by_curvature_decile": [float(np.mean(su_ratio[d])) for d in dec],
           "predictive": {}}
    for name, data in evals.items():
        out["predictive"][name] = summarize_predictive(predictive_probs(samples_theta, data), data, ref_pred[name])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--train-size", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma0", default="auto")
    ap.add_argument("--sigma-grid", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    ap.add_argument("--ref-chains", type=int, default=4)
    ap.add_argument("--ref-samples", type=int, default=1000)
    ap.add_argument("--ref-thin", type=int, default=10)
    ap.add_argument("--ref-burn", type=int, default=2000)
    ap.add_argument("--sgld-iters", type=int, default=20000)
    ap.add_argument("--sgld-thin", type=int, default=20)
    ap.add_argument("--eps-c", type=float, nargs="+", default=[0.03, 0.3, 1.0])
    ap.add_argument("--batches", nargs="+", default=["32", "256", "full"])
    ap.add_argument("--sghmc-friction", type=float, nargs="+", default=[0.1])
    ap.add_argument("--mcmc-seed", type=int, default=546)
    ap.add_argument("--out-root", type=Path, default=common.RESULTS_DIR)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_root) / "last_layer" / Path(args.features).parent.name
    stem = f"n{args.train_size}_s{args.seed}"
    if (out_dir / f"study_{stem}.json").exists() and not args.force:
        print(f"skip (done): {out_dir / f'study_{stem}.json'}")
        return out_dir / f"study_{stem}.json"
    sets, W0full, fmeta = load_features(args.features, args.seed, args.train_size)
    K = int(max(s["n_choices"].max() for s in sets.values()))
    W0 = W0full[:K]
    theta0 = W0.ravel()
    data = {name: make_data(s["H"], s["y"], s["n_choices"], K) for name, s in sets.items()}
    train, tune = data["train"], data["tune"]
    evals = {n: data[n] for n in TEST_SETS if n in data}
    D = theta0.size
    print(f"N={len(train.y)}  K={K}  d={W0.shape[1]}  D={D}  tied={fmeta.get('tied_embeddings')}")

    # 1. prior scale
    grid_rows = []
    if args.sigma0 == "auto":
        for s0 in args.sigma_grid:
            mp = find_map(train, theta0, s0)
            p = choice_probs(mp["theta"], tune)
            grid_rows.append({"sigma0": s0, "tune_nll": metrics.nll(p, tune.y), "tune_acc": metrics.accuracy(p, tune.y),
                              "map_converged": mp["success"]})
            print(f"sigma0 {s0:g}: MAP tune NLL {grid_rows[-1]['tune_nll']:.4f}")
        sigma0 = min(grid_rows, key=lambda r: r["tune_nll"])["sigma0"]
    else:
        sigma0 = float(args.sigma0)

    # 2. MAP and curvature
    t0 = time.process_time()
    mp = find_map(train, theta0, sigma0)
    Hm = hessian(mp["theta"], train, sigma0)
    wh = whitening_from_hessian(mp["theta"], Hm)
    del Hm
    lam_max, lam_min = float(wh.eigvals.max()), float(wh.eigvals.min())
    print(f"sigma0 {sigma0:g}  MAP grad norm {mp['grad_norm']:.2e}  lambda max {lam_max:.3e} min {lam_min:.3e}")

    # 3. reference
    lt = lambda th: log_post(th, train, theta0, sigma0)
    gl = lambda th: grad_log_post(th, train, theta0, sigma0)
    t_ref = time.process_time()
    ref = reference_chains(lt, gl, wh, args.ref_chains, args.ref_samples, args.ref_thin, args.ref_burn,
                           seed=args.mcmc_seed)
    ref_cpu = time.process_time() - t_ref
    u = ref["u"]                                              # (C, S, D)
    theta_ref = wh.to_theta(u.reshape(-1, D))
    rh_u, ess_u = split_rhat(u), ess(u)
    ref_stats = {"mean": theta_ref.mean(0), "sd": theta_ref.std(0), "u_sd": u.reshape(-1, D).std(0)}
    ref_pred, ref_pred_diag = {}, {}
    for name, d in evals.items():
        ref_pred[name] = predictive_probs(theta_ref, d)
        per_chain = np.stack([np.log(np.clip(np.stack([choice_probs(t, d)[np.arange(len(d.y)), d.y]
                                                       for t in wh.to_theta(u[c][:: max(1, u.shape[1] // 200)])]), 1e-300, None))
                              for c in range(u.shape[0])])     # (C, <=200, n) predictive log-prob traces
        rq = split_rhat(per_chain)
        ref_pred_diag[name] = {"rhat_max": float(np.nanmax(rq)), "rhat_median": float(np.nanmedian(rq))}
    reference = {"chains": args.ref_chains, "samples_per_chain": args.ref_samples, "thin": args.ref_thin,
                 "burn_in": args.ref_burn, "step": ref["step"], "acceptance": ref["acceptance"],
                 "burn_in_acceptance": ref["burn_in_acceptance"], "cpu_seconds": ref_cpu,
                 "rhat_coord_max": float(np.nanmax(rh_u)), "rhat_coord_median": float(np.nanmedian(rh_u)),
                 "ess_coord_min": float(np.nanmin(ess_u)), "ess_coord_median": float(np.nanmedian(ess_u)),
                 "predictive_rhat": ref_pred_diag,
                 "predictive": {n: summarize_predictive(ref_pred[n], evals[n]) for n in evals},
                 "map_predictive": {n: summarize_predictive(choice_probs(mp["theta"], evals[n]), evals[n], ref_pred[n])
                                    for n in evals},
                 "frozen_predictive": {n: summarize_predictive(pad(sets[n]["frozen_probs"], K), evals[n], ref_pred[n])
                                       for n in evals},
                 # In whitened coordinates the Laplace approximation has SD 1 in every direction.
                 "laplace_sd_over_reference_sd_mean": float(np.mean(1.0 / ref_stats["u_sd"])),
                 "laplace_sd_over_reference_sd_range": [float(np.min(1.0 / ref_stats["u_sd"])),
                                                        float(np.max(1.0 / ref_stats["u_sd"]))]}
    print(f"reference: acceptance {np.round(ref['acceptance'], 3)}  R-hat max {reference['rhat_coord_max']:.3f}  "
          f"ESS min {reference['ess_coord_min']:.0f}  ({ref_cpu:.0f}s CPU)")

    # 4. SG-MCMC sweep from the MAP
    glp, gll = sgmcmc_gradients(train, theta0, sigma0)
    n = len(train.y)
    runs = []
    for c in args.eps_c:
        eps = c / lam_max
        for b in args.batches:
            bs = n if b == "full" else min(int(b), n)
            r = sgld(glp, gll, n, mp["theta"], args.sgld_iters, bs, eps, burn_in=args.sgld_iters // 10,
                     thin=args.sgld_thin, seed=args.mcmc_seed + len(runs))
            row = {"sampler": "sgld", "eps_c": c, "eps": eps, "batch": bs, "cpu_seconds": r.cpu_time,
                   **compare(r.samples, ref_stats, wh, evals, ref_pred)}
            runs.append(row)
            print(f"SGLD  c={c:<5g} b={bs:<5d} mean err {row['mean_error']:.3f}  SD ratio {row['sd_ratio']:.3f}  "
                  f"({r.cpu_time:.0f}s)")
    mid_c = args.eps_c[len(args.eps_c) // 2]
    for alpha in args.sghmc_friction:
        eta = alpha * (mid_c / lam_max) / 2
        for b in args.batches:
            bs = n if b == "full" else min(int(b), n)
            r = sghmc(glp, gll, n, mp["theta"], args.sgld_iters, bs, eta, alpha, burn_in=args.sgld_iters // 10,
                      thin=args.sgld_thin, seed=args.mcmc_seed + 100 + len(runs))
            row = {"sampler": "sghmc", "eps_c": mid_c, "eta": eta, "friction": alpha, "batch": bs,
                   "cpu_seconds": r.cpu_time, **compare(r.samples, ref_stats, wh, evals, ref_pred)}
            runs.append(row)
            print(f"SGHMC a={alpha:<5g} b={bs:<5d} mean err {row['mean_error']:.3f}  SD ratio {row['sd_ratio']:.3f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"reference_{stem}.npz", **{f"{k}__ref_probs": v for k, v in ref_pred.items()},
                        ref_mean=ref_stats["mean"], ref_sd=ref_stats["sd"], eigvals=wh.eigvals, map=mp["theta"])
    result = {"features": str(args.features), "features_meta": {k: fmeta.get(k) for k in
                                                               ("model", "model_revision", "tied_embeddings", "hidden_size")},
              "train_size": n, "seed": args.seed, "K": K, "D": D, "sigma0": sigma0, "sigma_grid": grid_rows,
              "map": {k: v for k, v in mp.items() if k != "theta"}, "lambda_max": lam_max, "lambda_min": lam_min,
              "condition_number": lam_max / lam_min, "reference": reference, "sgmcmc": runs,
              "total_cpu_seconds": time.process_time() - t0}
    path = common.save_json(result, out_dir / f"study_{stem}.json")
    print(f"saved {path}")
    return path


if __name__ == "__main__":
    main()
