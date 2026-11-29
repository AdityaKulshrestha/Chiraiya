"""Shared helpers: seeding, config loading with CLI overrides, logging, text metrics, scheduler."""
import copy
import logging
import math
import os
import random
import re
import sys

import numpy as np
import torch
import yaml


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _set_nested(d: dict, dotted: str, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def load_config(path: str, overrides=()) -> dict:
    """Load YAML and apply `a.b.c=value` overrides (values parsed as YAML, e.g. `train.max_steps=20`)."""
    cfg = yaml.safe_load(open(path))
    for ov in overrides:
        if "=" not in ov:
            raise ValueError(f"override must look like key.sub=value, got {ov!r}")
        k, v = ov.split("=", 1)
        _set_nested(cfg, k, yaml.safe_load(v))
    os.environ.setdefault("HF_HOME", cfg["paths"]["hf_home"])
    return cfg


def setup_logging(log_file: str = None, level=logging.INFO):
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        root.addHandler(fh)
    for noisy in ("httpx", "httpcore", "urllib3", "filelock", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def count_params(components: dict) -> dict:
    return {name: sum(p.numel() for p in ps) for name, ps in components.items()}


_PUNCT = re.compile(r"[।॥,.?!;:\"'()\[\]{}\-–—…|]")


def normalize_text(s: str) -> str:
    """Light normalisation for scoring: drop punctuation/danda, collapse whitespace."""
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", s)).strip()


def _edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def compute_wer_cer(refs, hyps):
    """Corpus-level WER (words) and CER (characters, spaces included) in [0, inf)."""
    we = wn = ce = cn = 0
    for r, h in zip(refs, hyps):
        r, h = normalize_text(r), normalize_text(h)
        rw, hw = r.split(), h.split()
        we += _edit_distance(rw, hw)
        wn += len(rw)
        ce += _edit_distance(r, h)
        cn += len(r)
    return we / max(wn, 1), ce / max(cn, 1)


def build_scheduler(optimizer, kind: str, warmup: int, total: int, min_ratio: float):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        if kind == "linear":
            return min_ratio + (1 - min_ratio) * (1 - p)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def resolved_config_str(cfg: dict) -> str:
    return yaml.safe_dump(copy.deepcopy(cfg), sort_keys=False, allow_unicode=True)
