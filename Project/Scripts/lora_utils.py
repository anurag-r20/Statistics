"""
Shared torch utilities for the LoRA scripts: model loading, adapters, the minibatch objective,
adapter files, timing and run metadata.

Adapter parameters theta (all LoRA A and B entries) are kept in float32 whatever the base
model's dtype, so small SGLD updates and noise are not rounded away. The Gaussian prior
theta ~ N(0, sigma0^2 I) is applied to every adapter entry; with N training questions the
per-question (mean) objective whose minimiser is the MAP estimate is

    mean NLL + ||theta||^2 / (2 sigma0^2 N).
"""

from __future__ import annotations

import json
import math
import platform
import socket
import subprocess
import time
from pathlib import Path

import common
import torch

from scoring import encode_items, forward_choice_logprobs

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
LORA_DEFAULTS = {"rank": 4, "alpha": 8.0, "targets": ["q_proj", "v_proj"]}


# ---------------------------------------------------------------- models and adapters


def load_model(name: str, revision=None, dtype: str = "float32", device: str = "cpu"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=DTYPES[dtype]).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def model_commit(model, name: str, revision=None):
    sha = getattr(model.config, "_commit_hash", None)
    if sha:
        return sha
    try:
        from huggingface_hub import model_info
        return model_info(name, revision=revision).sha
    except Exception:
        return None


def add_lora(model, rank: int = 4, alpha: float = 8.0, targets=("q_proj", "v_proj"), seed: int = 0):
    """Wrap a frozen model with LoRA adapters (dropout 0, no bias). B starts at 0, so the wrapped
    model initially equals the base model; A is initialised by PEFT from the torch seed."""
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    cfg = LoraConfig(r=rank, lora_alpha=alpha, target_modules=list(targets), lora_dropout=0.0, bias="none")
    peft_model = get_peft_model(model, cfg)
    for p in lora_params(peft_model):
        p.data = p.data.float()
    return peft_model


def lora_named_params(model) -> list:
    return sorted([(n, p) for n, p in model.named_parameters() if "lora_" in n], key=lambda x: x[0])


def lora_params(model) -> list:
    return [p for _, p in lora_named_params(model)]


def n_adapter_params(model) -> int:
    return sum(p.numel() for p in lora_params(model))


def adapter_state(model) -> dict:
    return {n: p.detach().float().cpu().clone() for n, p in lora_named_params(model)}


@torch.no_grad()
def load_adapter_state(model, state: dict) -> None:
    named = dict(lora_named_params(model))
    if set(named) != set(state):
        raise ValueError("adapter tensors do not match the model's LoRA parameters")
    for n, p in named.items():
        p.copy_(state[n].to(device=p.device, dtype=p.dtype))


@torch.no_grad()
def adapter_sq_norm(model) -> torch.Tensor:
    return sum((p.float() ** 2).sum() for p in lora_params(model))


def save_adapter(folder: Path, state: dict, meta: dict) -> None:
    from safetensors.torch import save_file

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(folder / "adapter.safetensors"))
    common.save_json(meta, folder / "meta.json")


def read_adapter(folder: Path):
    from safetensors.torch import load_file

    folder = Path(folder)
    return load_file(str(folder / "adapter.safetensors")), common.load_json(folder / "meta.json")


def save_draws(folder: Path, draws: list) -> None:
    """Stack M adapter states into one file: each tensor gets a leading draw dimension."""
    from safetensors.torch import save_file

    stacked = {k: torch.stack([d[k] for d in draws]).contiguous() for k in draws[0]}
    save_file(stacked, str(Path(folder) / "draws.safetensors"))


def read_draws(folder: Path, max_draws: int | None = None) -> list:
    from safetensors.torch import load_file

    stacked = load_file(str(Path(folder) / "draws.safetensors"))
    m = next(iter(stacked.values())).shape[0]
    m = m if max_draws is None else min(m, max_draws)
    return [{k: v[i] for k, v in stacked.items()} for i in range(m)]


def lora_config_of(meta: dict) -> dict:
    return {k: meta["lora"][k] for k in ("rank", "alpha", "targets")}


# ---------------------------------------------------------------- objective


def mean_nll(model, tokenizer, items, label_ids, device) -> torch.Tensor:
    """Differentiable mean negative log-probability of the correct choices of a minibatch."""
    batch = encode_items(tokenizer, items, device)
    lp = forward_choice_logprobs(model, batch, label_ids)
    return -lp[torch.arange(len(items), device=lp.device), batch["labels"]].mean()


# ---------------------------------------------------------------- seeds, timing and metadata


def member_seed(seed: int, member: int) -> int:
    """Torch seed of ensemble member `member` of replicate `seed`. Member 0 is the replicate fit
    itself (torch seed = seed); members >= 1 get seeds >= 1001 that never collide with the
    replicate seeds or with another replicate's members."""
    if member < 0 or member > 99:
        raise ValueError("member must be in 0..99")
    return int(seed) if member == 0 else 1000 + 100 * int(seed) + int(member)


def sync(device: str) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def reset_peak(device: str) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()


def peak_memory_mb(device: str) -> float:
    if str(device).startswith("cuda"):
        return torch.cuda.max_memory_allocated() / 2 ** 20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class Timer:
    """Wall-clock seconds between start() and stop(), synchronising the GPU at both ends."""

    def __init__(self, device: str):
        self.device, self.t0, self.seconds = device, None, 0.0

    def start(self):
        sync(self.device)
        self.t0 = time.perf_counter()
        return self

    def stop(self) -> float:
        sync(self.device)
        self.seconds += time.perf_counter() - self.t0
        return self.seconds


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(common.REPO_ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", str(common.REPO_ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "") if out.returncode == 0 else None
    except Exception:
        return None


def _jsonable(v):
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def run_metadata(args, device: str, model=None, extra: dict | None = None) -> dict:
    import peft
    import transformers

    meta = {
        "args": {k: _jsonable(v) for k, v in vars(args).items()},
        "host": socket.gethostname(), "platform": platform.platform(),
        "device": device,
        "device_name": torch.cuda.get_device_name() if str(device).startswith("cuda") else platform.processor(),
        "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
        "git_commit": git_commit(), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if model is not None:
        meta["model_revision"] = model_commit(model, args.model, getattr(args, "revision", None))
    meta.update(extra or {})
    return meta


def model_tag(name: str) -> str:
    return name.rstrip("/").split("/")[-1]


def is_done(folder: Path) -> bool:
    f = Path(folder) / "meta.json"
    if not f.exists():
        return False
    try:
        return json.loads(f.read_text()).get("status") in ("done", "diverged")
    except Exception:
        return False


def fmt(x: float) -> str:
    """Compact, path-safe number format for run tags (0.05 -> 0.05, 1e-06 -> 1e-06)."""
    return f"{x:g}"


def steps_per_epoch(n: int, batch_size: int) -> int:
    return int(math.ceil(n / batch_size))
