"""
The real-data study shared by Q3 (Landsat) and Q4 (MNIST): a dense DNN and a sparse DNN learned by
prior annealing (Algorithm II of the lecture), each from several random starts.

dense   SGD with momentum and weight decay for `epochs + fine_tune` epochs, with the learning rate
        divided by 10 at each epoch in `lr_drops` (both runs use the same schedule).
sparse  The same network and schedule, but from `anneal_start` on the weight decay is replaced by
        the mixture prior: its weight eta rises linearly to 1 by `prior_full`, the spike variance
        falls linearly from var0_start to var0_end between `prior_full` and `prior_end`, and SGHMC
        noise at temperature `temp` is injected from `anneal_start` to `prior_end` and then cooled
        as temp / (1 + epoch - prior_end). This follows the epoch schedule of the authors' CIFAR
        code (Sun, Xiong and Liang, 2021). Weights below the final threshold are then pruned, and
        the kept weights are fine-tuned for `fine_tune` epochs without the prior.
"""

import time

import numpy as np

import common  # noqa: F401  (puts the project root on sys.path)
from Sparse_Deep_Learning import (MixturePrior, error_rate, init_network, mixture_threshold, n_nonzero, prune, ramp,
                                  train)


def step_lr(s):
    """The learning rate, divided by 10 at each epoch in s["lr_drops"]."""
    drops = s["lr_drops"]
    return lambda e: s["lr"] * 0.1 ** sum(e >= d for d in drops)


def kept_at(net, t):
    return int(sum(np.count_nonzero(np.abs(p) > t) for p in net.params()))


def run(job):
    settings, kind, seed = job
    s = settings
    Xtr, ytr, Xte, yte = s["loader"]()
    start = time.process_time()
    net = init_network(s["sizes"], activation="relu", family="softmax", seed=[546, seed], dtype=s["dtype"])
    n_params = sum(p.size for p in net.params())
    lr = step_lr(s)
    total = s["epochs"] + s["fine_tune"]
    records = []

    def record(e, n, threshold=None):
        r = dict(epoch=e + 1, train=error_rate(n, Xtr, ytr), test=error_rate(n, Xte, yte))
        if threshold is not None:
            r["kept"] = kept_at(n, threshold) / n_params
        records.append(r)
        return r

    if kind == "dense":
        train(net, Xtr, ytr, total, s["batch"], lr=lr, momentum=0.9, weight_decay=s["weight_decay"],
              seed=[546, seed, 1], callback=record)
        return dict(kind=kind, seed=seed, train=records[-1]["train"], test=records[-1]["test"], kept=1.0,
                    n_params=n_params, cpu_time=time.process_time() - start, path=records)

    a0, a1, a2 = s["anneal_start"], s["prior_full"], s["prior_end"]
    prior = MixturePrior(s["lam"], s["var0_start"], s["var1"])
    var0 = ramp(s["var0_start"], s["var0_end"], a1, a2)

    def temperature(e):
        return 0.0 if e < a0 else (s["temp"] if e < a2 else s["temp"] / (1 + e - a2))

    train(net, Xtr, ytr, s["epochs"], s["batch"], lr=lr, momentum=0.9, prior=prior,
          prior_weight=ramp(0.0, 1.0, a0, a1), var0=var0, temperature=temperature,
          weight_decay=lambda e: s["weight_decay"] if e < a0 else 0.0, seed=[546, seed, 1],
          callback=lambda e, n: record(e, n, mixture_threshold(s["lam"], var0(e), s["var1"])))
    masks = prune(net, mixture_threshold(s["lam"], s["var0_end"], s["var1"]))
    pruned = dict(train=error_rate(net, Xtr, ytr), test=error_rate(net, Xte, yte))
    offset = s["epochs"]
    train(net, Xtr, ytr, s["fine_tune"], s["batch"], lr=lambda e: lr(offset + e), momentum=0.9, masks=masks,
          seed=[546, seed, 2], callback=lambda e, n: record(offset + e, n, 0.0))
    return dict(kind=kind, seed=seed, train=records[-1]["train"], test=records[-1]["test"],
                kept=n_nonzero(net) / n_params, n_params=n_params, pruned=pruned,
                cpu_time=time.process_time() - start, path=records)


def run_study(settings, seeds, workers=None):
    from common import parallel_map

    jobs = [(settings, kind, seed) for kind in ("sparse", "dense") for seed in seeds]
    results = parallel_map(run, jobs, workers=workers or len(jobs))
    return {kind: [r for r in results if r["kind"] == kind] for kind in ("dense", "sparse")}


def summarise(out):
    table = {}
    for kind, runs in out.items():
        row = {}
        for key in ("train", "test", "kept", "cpu_time"):
            v = np.array([r[key] for r in runs])
            row[key] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0)
        if kind == "sparse":
            for key in ("train", "test"):
                v = np.array([r["pruned"][key] for r in runs])
                row["pruned_" + key] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)))
        table[kind] = row
    return table


def print_table(table):
    print(f"\n{'model':8s} {'train error':>17s} {'test error':>17s} {'kept':>17s} {'CPU s':>8s}")
    for kind, r in table.items():
        f = lambda k: f"{r[k]['mean']:.4f} ({r[k]['sd']:.4f})"
        print(f"{kind:8s} {f('train'):>17s} {f('test'):>17s} {f('kept'):>17s} {r['cpu_time']['mean']:8.0f}")
        if kind == "sparse":
            print(f"{'  pruned, before fine-tuning':30s} train {r['pruned_train']['mean']:.4f} "
                  f"test {r['pruned_test']['mean']:.4f}")


def plot(out, settings, name, title):
    from common import LINESTYLES, SERIES, TEXT_2, plt, save_fig

    colour = {"sparse": SERIES[0], "dense": SERIES[3]}
    label = {"sparse": "Sparse DNN (prior annealing)", "dense": "Dense DNN"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"wspace": 0.25})
    ax = axes[0]
    for kind in ("sparse", "dense"):
        epochs = [r["epoch"] for r in out[kind][0]["path"]]
        for part, ls in (("train", LINESTYLES[0]), ("test", LINESTYLES[1])):
            mean = np.mean([[r[part] for r in run["path"]] for run in out[kind]], axis=0)
            ax.plot(epochs, mean, color=colour[kind], ls=ls, label=f"{label[kind]}, {part}")
    ax.set_yscale("log")
    ax.set_ylim(bottom=ax.get_ylim()[0] / 6)            # a clear band for the legend under the curves
    ax.set_xlabel("epoch")
    ax.set_ylabel("error rate (mean over starts)")
    ax.set_title(f"(a) {title}, training and test error", loc="left", pad=27)
    ax.legend(loc="lower left", fontsize=7, ncol=2)

    ax = axes[1]
    for run in out["sparse"]:
        epochs = [r["epoch"] for r in run["path"]]
        ax.plot(epochs, [100 * r["kept"] for r in run["path"]], color=colour["sparse"], lw=0.9, alpha=0.7)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("epoch")
    ax.set_ylabel("parameters above the threshold (%)")
    ax.set_title("(b) Sparse DNN, size along the annealing path", loc="left", pad=27)
    for a in (axes[0], axes[1]):
        marks = ((settings["anneal_start"], "prior on"), (settings["prior_full"], r"$\eta=1$"),
                 (settings["prior_end"], r"$\sigma_0^2$ final"), (settings["epochs"], "prune"))
        for i, (e, text) in enumerate(marks):
            a.axvline(e, color=TEXT_2, lw=0.7, ls=":")
            a.text(e, 1.01 + 0.055 * (i % 2), text, transform=a.get_xaxis_transform(), fontsize=7, color=TEXT_2,
                   ha="center")
    save_fig(fig, name)


def report(out, settings, name, title):
    from common import save_results

    table = summarise(out)
    print_table(table)
    saved = {k: v for k, v in settings.items() if k not in ("loader", "dtype")}
    save_results(name, dict(settings=saved, summary=table, runs=out))
    plot(out, settings, name, title)
    return table


def replot(settings, name, title):
    """Redraw the figure from Results/<name>.json without rerunning the study."""
    import json

    from common import RESULTS_DIR

    with open(RESULTS_DIR / f"{name}.json") as f:
        plot(json.load(f)["runs"], settings, name, title)
