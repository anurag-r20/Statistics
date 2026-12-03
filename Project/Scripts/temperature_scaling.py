"""
Temperature scaling of saved evaluation outputs.

For an eval_draws.py file, averages the M states' probabilities (a single state for ordinary
LoRA), fits one temperature T on the calibration split by minimising the NLL (calibration.py),
and applies it to every evaluation set. The result is saved as method "<method>_ts" with M = 1,
next to the source: <out-root>/eval/<model>/<method>_ts/<cell>.npz.

Example:
    python Project/Scripts/temperature_scaling.py Project/Results/eval/Qwen2.5-1.5B-Instruct/lora/*.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import common  # noqa: F401
from calibration import apply_temperature, fit_temperature
from eval_io import load_eval, mean_probs, save_eval


def scale_file(path: Path, calib_set: str = "calibration", force: bool = False) -> Path:
    ev = load_eval(path)
    path = Path(path)
    out = path.parent.parent / f"{ev['meta']['method']}_ts" / path.name
    if out.exists() and out.with_suffix(".json").exists() and not force:
        print(f"skip (done): {out}")
        return out
    cal = ev["sets"][calib_set]
    fit = fit_temperature(mean_probs(cal["probs"]), cal["labels"], cal["n_choices"])
    sets = {}
    for name, s in ev["sets"].items():
        q = apply_temperature(mean_probs(s["probs"]), fit["temperature"], s["n_choices"])
        sets[name] = {**s, "probs": q[None].astype("float32")}
    meta = {**ev["meta"], "method": f"{ev['meta']['method']}_ts", "temperature_fit": fit,
            "calibration_set": calib_set, "ts_source": str(path), "n_states_source": ev["meta"].get("n_states"),
            "n_states": 1}
    save_eval(out, sets, meta)
    print(f"{path.name}: T = {fit['temperature']:.3f}  calibration NLL {fit['nll_before']:.4f} -> "
          f"{fit['nll_after']:.4f}  -> {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("evals", type=Path, nargs="+")
    ap.add_argument("--calibration-set", default="calibration")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    for p in args.evals:
        scale_file(p, args.calibration_set, args.force)


if __name__ == "__main__":
    main()
