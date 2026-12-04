"""
The simulation study shared by Q1 (regression) and Q2 (classification).

For each of the 10 datasets four methods are run:

  anneal   Algorithm II of the lecture (prior annealing; Sun, Xiong and Liang, 2021). A wide
           10-1000-100-10-1 tanh network is trained without the prior, then the prior weight eta
           is ramped from 0 to 1, the spike variance is lowered from var0_start to var0_end, and
           SGHMC noise at temperature `temp` is injected and finally cooled. Weights below the
           final threshold are pruned and the kept weights are refined without the prior.
  bic      Algorithm I (Sun, Song and Liang, 2022). A small 10-6-4-3-1 network is trained under a
           fixed prior from 10 random starts; each is pruned and refined (prior kept), and the
           network with the smallest BIC is chosen.
  dense    The wide network trained for the same number of epochs with no prior.
  lasso    The L1-penalised linear (Q1) or logistic (Q2) model, penalty chosen by 5-fold CV.

The epoch fractions of the annealing schedule follow the authors' code: plain training for the
first 1/16, the prior weight reaching 1 at 1/4, the spike variance reaching its end value at 3/4,
then cooling. Settings were chosen on a pilot dataset (k = 0) that is not part of the study.
"""

import time

import numpy as np

import common  # noqa: F401  (puts the project root on sys.path)
from Sparse_Deep_Learning import (MixturePrior, error_rate, init_network, mixture_threshold, mse, n_nonzero,
                                  prune, ramp, selected_inputs, train, bic)

Q1_SETTINGS = dict(
    question="q1", family="gaussian", relevant=[0, 1, 2, 3, 4],
    anneal=dict(sizes=[10, 1000, 100, 10, 1], lam=1e-9, var1=0.01, var0_start=5e-5, var0_end=1e-6, temp=0.1,
                lr=0.002, momentum=0.9, epochs=2000, refine_epochs=1000, batch=100),
    bic=dict(sizes=[10, 6, 4, 3, 1], lam=1e-5, var0=1e-4, var1=0.1, lr=0.005, momentum=0.9, epochs=2000,
             refine_epochs=1000, batch=100, restarts=10),
)
# Q2: a Bernoulli observation carries at most log 2 nats, so the prior is relatively much stronger
# than in Q1. Algorithm I switches the prior on gradually (without this the small network collapsed
# into the spike on all 16 pilot starts), and the slab variance of Algorithm II was chosen on pilot
# datasets 0 and 11: 0.03 and 0.035 dropped x2, 0.04 kept x1-x4 and two or three noise inputs, and
# 0.05 kept all ten inputs.
Q2_SETTINGS = dict(
    question="q2", family="bernoulli", relevant=[0, 1, 2, 3],
    anneal=dict(sizes=[10, 1000, 100, 10, 1], lam=1e-6, var1=0.04, var0_start=5e-5, var0_end=1e-6, temp=0.1,
                lr=0.002, momentum=0.9, epochs=2000, refine_epochs=1000, batch=100),
    bic=dict(sizes=[10, 6, 4, 3, 1], lam=1e-5, var0=1e-4, var1=1.0, lr=0.005, momentum=0.9, epochs=2000,
             refine_epochs=1000, batch=100, restarts=10, warm=500),
)
N_RECORDS = 40   # points recorded along each annealing / dense path


def dataset(settings, k):
    import data
    return (data.q1_dataset if settings["question"] == "q1" else data.q2_dataset)(k)


def metric(net, X, y):
    """Mean squared error (regression) or misclassification rate (classification)."""
    return mse(net, X, y) if net.family == "gaussian" else error_rate(net, X, y)


def selection_at(net, t):
    """Inputs that would be selected, and the number of parameters kept, if net were pruned at t."""
    trial = net.copy()
    prune(trial, t)
    return selected_inputs(trial), n_nonzero(trial)


def summary(net, X, y, Xt, yt):
    return dict(selected=np.flatnonzero(selected_inputs(net)).tolist(), n_nonzero=n_nonzero(net),
                train=metric(net, X, y), test=metric(net, Xt, yt))


def run_anneal(settings, k):
    s = settings["anneal"]
    X, y, Xt, yt = dataset(settings, k)
    start = time.process_time()
    E = s["epochs"]
    a0, a1, s1 = E // 16, E // 4, 3 * E // 4
    prior = MixturePrior(s["lam"], s["var0_start"], s["var1"])
    var0 = ramp(s["var0_start"], s["var0_end"], a1, s1)

    def temperature(e):
        return 0.0 if e < a0 else (s["temp"] if e < s1 else s["temp"] / (1 + e - s1))

    def record(e, n):
        sel, kept = selection_at(n, mixture_threshold(s["lam"], var0(e), s["var1"]))
        return dict(train=metric(n, X, y), test=metric(n, Xt, yt), n_selected=int(sel.sum()), n_kept=kept)

    net = init_network(s["sizes"], family=settings["family"], seed=[546, k, 0])
    hist = train(net, X, y, E, s["batch"], lr=s["lr"], momentum=s["momentum"], prior=prior,
                 prior_weight=ramp(0.0, 1.0, a0, a1), var0=var0, temperature=temperature, seed=[546, k, 1],
                 callback=record, record_every=E // N_RECORDS)
    masks = prune(net, mixture_threshold(s["lam"], s["var0_end"], s["var1"]))
    pruned = summary(net, X, y, Xt, yt)
    train(net, X, y, s["refine_epochs"], s["batch"], lr=s["lr"], momentum=s["momentum"], masks=masks,
          seed=[546, k, 2])
    out = summary(net, X, y, Xt, yt)
    out.update(pruned=pruned, cpu_time=time.process_time() - start,
               path=dict(epochs=hist.epochs, **{key: [r[key] for r in hist.records] for key in hist.records[0]}))
    return out


def run_dense(settings, k):
    s = settings["anneal"]
    X, y, Xt, yt = dataset(settings, k)
    start = time.process_time()
    net = init_network(s["sizes"], family=settings["family"], seed=[546, k, 0])
    hist = train(net, X, y, s["epochs"], s["batch"], lr=s["lr"], momentum=s["momentum"], seed=[546, k, 1],
                 callback=lambda e, n: dict(train=metric(n, X, y), test=metric(n, Xt, yt)),
                 record_every=s["epochs"] // N_RECORDS)
    out = summary(net, X, y, Xt, yt)
    out.update(cpu_time=time.process_time() - start,
               path=dict(epochs=hist.epochs, train=[r["train"] for r in hist.records],
                         test=[r["test"] for r in hist.records]))
    return out


def run_bic_restart(settings, k, restart):
    s = settings["bic"]
    X, y, Xt, yt = dataset(settings, k)
    start = time.process_time()
    prior = MixturePrior(s["lam"], s["var0"], s["var1"])
    net = init_network(s["sizes"], family=settings["family"], seed=[546, k, 100 + restart])
    # Optional warm-up: no prior for the first warm / 2 epochs, then eta rises linearly to 1 at epoch warm.
    eta = ramp(0.0, 1.0, s["warm"] // 2, s["warm"]) if s.get("warm") else 1.0
    train(net, X, y, s["epochs"], s["batch"], lr=s["lr"], momentum=s["momentum"], prior=prior, prior_weight=eta,
          seed=[546, k, 200 + restart])
    masks = prune(net, mixture_threshold(s["lam"], s["var0"], s["var1"]))
    train(net, X, y, s["refine_epochs"], s["batch"], lr=s["lr"], momentum=s["momentum"], prior=prior, masks=masks,
          seed=[546, k, 300 + restart])
    out = summary(net, X, y, Xt, yt)
    out.update(restart=restart, bic=bic(net, X, y), cpu_time=time.process_time() - start)
    return out


def run_lasso(settings, k):
    import warnings

    from sklearn.linear_model import LassoCV, LogisticRegressionCV

    # scikit-learn 1.9 warns that `penalty` will be replaced by `l1_ratios`; the fit is unchanged.
    warnings.simplefilter("ignore", FutureWarning)

    X, y, Xt, yt = dataset(settings, k)
    if settings["family"] == "gaussian":
        model = LassoCV(cv=5, random_state=0).fit(X, y)
        coef = model.coef_
        train_m, test_m = np.mean((model.predict(X) - y) ** 2), np.mean((model.predict(Xt) - yt) ** 2)
    else:
        model = LogisticRegressionCV(Cs=20, cv=5, penalty="l1", solver="liblinear", random_state=0).fit(X, y)
        coef = model.coef_[0]
        train_m, test_m = np.mean(model.predict(X) != y), np.mean(model.predict(Xt) != yt)
    return dict(selected=np.flatnonzero(coef != 0).tolist(), n_nonzero=int(np.count_nonzero(coef)) + 1,
                train=float(train_m), test=float(test_m))


def run_job(job):
    settings, kind, k, restart = job
    if kind == "anneal":
        return run_anneal(settings, k)
    if kind == "dense":
        return run_dense(settings, k)
    if kind == "bic":
        return run_bic_restart(settings, k, restart)
    return run_lasso(settings, k)


def run_lambda_sensitivity(settings, lams, datasets=range(1, 11)):
    """Algorithm II on every dataset for each prior slab probability in lams: {lam: [results]}."""
    import copy

    from common import parallel_map

    jobs, labels = [], []
    for lam in lams:
        s = copy.deepcopy(settings)
        s["anneal"]["lam"] = lam
        for k in datasets:
            jobs.append((s, "anneal", k, None))
            labels.append((lam, k))
    out = {lam: [] for lam in lams}
    for (lam, k), r in zip(labels, parallel_map(run_job, jobs)):
        out[lam].append(dict(r, dataset=k))
    return out


def run_study(settings, datasets=range(1, 11)):
    """All jobs in parallel; returns {method: [result for each dataset]} with the BIC restarts kept."""
    from common import parallel_map

    jobs = []
    for k in datasets:
        jobs += [(settings, "anneal", k, None), (settings, "dense", k, None), (settings, "lasso", k, None)]
        jobs += [(settings, "bic", k, r) for r in range(settings["bic"]["restarts"])]
    # Longest jobs first, so the pool finishes together.
    order = sorted(range(len(jobs)), key=lambda i: ["anneal", "dense", "bic", "lasso"].index(jobs[i][1]))
    results = dict(zip(order, parallel_map(run_job, [jobs[i] for i in order])))
    out = {"anneal": [], "dense": [], "lasso": [], "bic": [], "bic_restarts": []}
    for i, (_, kind, k, restart) in enumerate(jobs):
        r = dict(results[i], dataset=k)
        (out["bic_restarts"] if kind == "bic" else out[kind]).append(r)
    for k in datasets:
        runs = [r for r in out["bic_restarts"] if r["dataset"] == k]
        out["bic"].append(min(runs, key=lambda r: r["bic"]))
    return out


def selection_rates(runs, relevant, p=10):
    """Mean |S|, its SD, FSR = sum |S \\ S*| / sum |S| and NSR = sum |S* \\ S| / sum |S*| over datasets."""
    relevant = set(relevant)
    sizes = [len(r["selected"]) for r in runs]
    false = sum(len(set(r["selected"]) - relevant) for r in runs)
    missed = sum(len(relevant - set(r["selected"])) for r in runs)
    exact = sum(set(r["selected"]) == relevant for r in runs)
    freq = np.zeros(p)
    for r in runs:
        freq[r["selected"]] += 1
    return dict(size_mean=float(np.mean(sizes)), size_sd=float(np.std(sizes, ddof=1)),
                fsr=false / max(sum(sizes), 1), nsr=missed / (len(relevant) * len(runs)), exact=int(exact),
                frequency=freq.tolist())


# ---------------------------------------------------------------- summary and figure

METHODS = [("anneal", "Prior annealing (Alg. II)"), ("bic", "BIC over 10 starts (Alg. I)"),
           ("lasso", "LASSO"), ("dense", "Dense DNN")]


def summarise(out, settings):
    """Selection rates and train/test measures per method, plus the Algorithm I restart diagnostics."""
    table = {}
    for key, _ in METHODS:
        runs = out[key]
        row = selection_rates(runs, settings["relevant"])
        row.update(n_nonzero=float(np.mean([r["n_nonzero"] for r in runs])),
                   train_mean=float(np.mean([r["train"] for r in runs])),
                   train_sd=float(np.std([r["train"] for r in runs], ddof=1)),
                   test_mean=float(np.mean([r["test"] for r in runs])),
                   test_sd=float(np.std([r["test"] for r in runs], ddof=1)))
        if "cpu_time" in runs[0]:
            row["cpu_time"] = float(np.mean([r["cpu_time"] for r in runs]))
        table[key] = row
    relevant = set(settings["relevant"])
    restarts = []
    for k in sorted({r["dataset"] for r in out["bic_restarts"]}):
        runs = sorted((r for r in out["bic_restarts"] if r["dataset"] == k), key=lambda r: r["bic"])
        restarts.append(dict(dataset=k, exact=sum(set(r["selected"]) == relevant for r in runs),
                             best_is_exact=set(runs[0]["selected"]) == relevant,
                             train=[r["train"] for r in runs], bic=[r["bic"] for r in runs]))
    table["bic_restart_diagnostics"] = restarts
    return table


def print_table(table, label):
    print(f"\n{'method':28s} {'|S|':>11s} {'FSR':>6s} {'NSR':>6s} {'exact':>5s} {'kept':>7s} "
          f"{'train ' + label:>16s} {'test ' + label:>16s}")
    for key, name in METHODS:
        r = table[key]
        print(f"{name:28s} {r['size_mean']:5.1f} ({r['size_sd']:.2f}) {r['fsr']:6.3f} {r['nsr']:6.3f} {r['exact']:5d} "
              f"{r['n_nonzero']:7.0f} {r['train_mean']:9.3f} ({r['train_sd']:.3f}) {r['test_mean']:9.3f} ({r['test_sd']:.3f})")
    d = table["bic_restart_diagnostics"]
    print("Algorithm I: restarts selecting exactly the true set, per dataset:", [x["exact"] for x in d],
          " smallest-BIC restart exact:", sum(x["best_is_exact"] for x in d), "of", len(d))


def plot_study(out, table, settings, name, metric_label):
    from common import LINESTYLES, SERIES, TEXT_2, plt, save_fig

    colour = {key: SERIES[i] for i, (key, _) in enumerate(METHODS)}
    s = settings["anneal"]
    E = s["epochs"]
    phases = [(E // 16, "prior on"), (E // 4, r"$\eta=1$"), (3 * E // 4, r"$\sigma_0^2$ final")]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.0), gridspec_kw={"wspace": 0.25, "hspace": 0.42})

    ax = axes[0, 0]
    x = np.arange(1, 11)
    for i, key in enumerate(["anneal", "bic", "lasso"]):
        ax.bar(x + (i - 1) * 0.27, table[key]["frequency"], width=0.25, color=colour[key],
               label=dict(METHODS)[key], edgecolor="white", linewidth=0.5)
    ax.set_xticks(x, [f"$x_{{{j}}}$" for j in x])
    ax.set_ylim(0, 10.8)
    ax.set_ylabel("datasets selecting the variable (of 10)")
    ax.set_title("(a) Variables selected", loc="left")
    ax.legend(loc="upper right", ncol=1)
    ax.axvline(len(settings["relevant"]) + 0.5, color=TEXT_2, lw=0.8, ls=":")

    def phase_lines(ax):
        for e, text in phases:
            ax.axvline(e, color=TEXT_2, lw=0.7, ls=":")
            ax.text(e, 1.01, text, transform=ax.get_xaxis_transform(), fontsize=7, color=TEXT_2, ha="center")

    ax = axes[0, 1]
    for r in out["anneal"]:
        ax.plot(r["path"]["epochs"], r["path"]["n_kept"], color=colour["anneal"], lw=0.9, alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("parameters above the threshold")
    ax.set_title("(b) Prior annealing: network size", loc="left", pad=14)
    phase_lines(ax)

    ax = axes[1, 0]
    for r in out["anneal"]:
        ax.plot(r["path"]["epochs"], r["path"]["n_selected"], color=colour["anneal"], lw=0.9, alpha=0.6)
    ax.axhline(len(settings["relevant"]), color=TEXT_2, lw=0.8, ls="--")
    ax.set_ylim(0, 10.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("input variables selected")
    ax.set_title("(c) Prior annealing: variables (one line per dataset)", loc="left", pad=14)
    phase_lines(ax)

    ax = axes[1, 1]
    epochs = out["anneal"][0]["path"]["epochs"]
    for key in ("anneal", "dense"):
        for part, ls in (("train", LINESTYLES[0]), ("test", LINESTYLES[1])):
            mean = np.mean([r["path"][part] for r in out[key]], axis=0)
            label = f"{'Annealed' if key == 'anneal' else 'Dense'} DNN, {part}"
            ax.plot(epochs, mean, color=colour[key], ls=ls, label=label)
    end = E + s["refine_epochs"]
    for part, marker in (("train", "o"), ("test", "s")):
        ax.plot([end], [table["anneal"][f"{part}_mean"]], marker=marker, ms=6, color=colour["anneal"], ls="none",
                label=f"Sparse DNN after refining, {part}")
    ax.set_xlabel("epoch")
    ax.set_ylabel(metric_label + " (mean over the 10 datasets)")
    ax.set_title("(d) Training and test " + ("MSE" if metric_label == "MSE" else "error"), loc="left", pad=14)
    if settings["family"] == "gaussian":
        ax.set_yscale("log")
        ax.set_ylim(top=ax.get_ylim()[1] * 40)          # room for the legend above the curves
    else:
        ax.set_ylim(top=ax.get_ylim()[1] * 1.45)
    phase_lines(ax)
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    save_fig(fig, name)


def report(out, settings, name, metric_label):
    from common import save_results

    table = summarise(out, settings)
    print_table(table, metric_label.split()[0])
    save_results(name, dict(settings=settings, summary=table, runs=out))
    plot_study(out, table, settings, name, metric_label)
    return table


def replot(settings, name, metric_label):
    """Redraw the figure from Results/<name>.json without rerunning the study."""
    import json

    from common import RESULTS_DIR

    with open(RESULTS_DIR / f"{name}.json") as f:
        saved = json.load(f)
    plot_study(saved["runs"], saved["summary"], settings, name, metric_label)
