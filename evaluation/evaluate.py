"""Evaluate a trained checkpoint on the (locally cached) benchmark.

    uv run --no-project --python .venv/bin/python evaluation/evaluate.py [--config evaluation/config.yaml] [key=value ...]

Writes <output_dir>/<run_name>/<benchmark>/<language>_<which>[_ctx]/{predictions.jsonl, metrics.json, eval.log}
and a combined <output_dir>/<run_name>/<benchmark>/summary_<which>[_ctx].json.
"""
import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict

import numpy as np
import soundfile as sf
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "training"))
from normalize import aggregate, normalize, sample_errors  # noqa: E402
from prepare_benchmark import manifest_path, prepare_language  # noqa: E402
from utils import load_config, resolved_config_str, seed_everything, setup_logging  # noqa: E402

log = logging.getLogger("evaluate")
INSTRUCTION_MARK = "Context of the the conversation so far:"


def load_manifest(path, max_samples):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return rows[:max_samples] if max_samples else rows


def read_wav(path, sr):
    wav, in_sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if in_sr != sr:
        import torchaudio.functional as AF
        wav = AF.resample(torch.from_numpy(wav), in_sr, sr).numpy()
    return wav


def make_segments(rows, acfg):
    """Apply short/long-audio policies -> list of (row_idx, chunk_idx, wav). Returns also policy counters."""
    sr, lo, hi = acfg["sample_rate"], acfg["min_duration_s"], acfg["max_duration_s"]
    segs, stats = [], {"padded": 0, "truncated": 0, "chunked": 0, "shorter_than_min": 0, "longer_than_max": 0}
    for i, r in enumerate(rows):
        wav = read_wav(r["audio_filepath"], sr)
        n = len(wav)
        if n < lo * sr:
            stats["shorter_than_min"] += 1
            if acfg["short_policy"] == "pad":
                wav = np.pad(wav, (0, int(lo * sr) - n))
                stats["padded"] += 1
        if n > hi * sr:
            stats["longer_than_max"] += 1
            if acfg["long_policy"] == "truncate":
                wav = wav[:int(hi * sr)]
                stats["truncated"] += 1
            elif acfg["long_policy"] == "chunk":
                k = int(np.ceil(n / (hi * sr)))
                size = int(np.ceil(n / k))  # equal-sized chunks, each <= hi
                pieces = [wav[j * size:(j + 1) * size] for j in range(k)]
                segs += [(i, j, p) for j, p in enumerate(pieces)]
                stats["chunked"] += 1
                continue
            elif acfg["long_policy"] != "none":
                raise ValueError(f"unknown long_policy {acfg['long_policy']}")
        segs.append((i, 0, wav))
    return segs, stats


def build_context_ids(model, ctx_cfg, context: str):
    """Prompt ids with the benchmark context inserted after the user tag (EXPERIMENTAL; never seen in training)."""
    tok = model.decoder.tokenizer
    text = model.cfg["prompt"]["text"]
    tag = "<|user|>"
    head, tail = (tag, text[len(tag):]) if text.startswith(tag) else ("", text)
    ctx = context or ""
    if ctx_cfg.get("strip_instruction", True) and INSTRUCTION_MARK in ctx:
        ctx = ctx[ctx.index(INSTRUCTION_MARK):]
    ctx_ids = tok(ctx.strip() + "\n", add_special_tokens=False).input_ids[-ctx_cfg["max_context_tokens"]:]
    ids = (tok(head, add_special_tokens=False).input_ids if head else []) + ctx_ids \
        + tok(tail, add_special_tokens=False).input_ids
    return torch.tensor(ids)


def load_model(cfg, dev):
    from model import ASRModel, load_checkpoint
    ck = cfg["checkpoint"]
    run_dir = os.path.join(ck["root"], ck["run_name"])
    mcfg_path = ck.get("model_config") or os.path.join(run_dir, "config_resolved.yaml")
    if not os.path.exists(mcfg_path):
        mcfg_path = os.path.join(ROOT, cfg["paths"]["training_dir"], "config.yaml")
    log.info("model config: %s", mcfg_path)
    mcfg = yaml.safe_load(open(mcfg_path))
    mcfg["train"]["gradient_checkpointing"] = False
    mcfg["audio"]["sample_rate"] = cfg["audio"]["sample_rate"]
    model = ASRModel(mcfg, token=os.environ.get("HF_TOKEN"))
    state = {}
    if ck["which"] == "none":
        log.warning("checkpoint.which=none: using UNTRAINED projector/LoRA; numbers are meaningless")
    else:
        path = ck.get("path") or os.path.join(run_dir, ck["which"])
        log.info("loading checkpoint %s", path)
        state = load_checkpoint(model, path)
        log.info("checkpoint trainer state: %s", {k: v for k, v in state.items() if k != "scheduler"})
    return model.to(dev).eval(), state


@torch.no_grad()
def transcribe_segments(model, segs, rows, cfg, dev):
    ctx_on = cfg["context"]["enabled"]
    bs = 1 if ctx_on else cfg["batch_size"]
    if ctx_on and cfg["batch_size"] != 1:
        log.info("context enabled -> batch size forced to 1")
    order = sorted(range(len(segs)), key=lambda k: len(segs[k][2]))  # length-sorted batches
    out = [None] * len(segs)
    t0, orig_prompt = time.time(), model.prompt_ids
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        wavs = [segs[k][2] for k in idx]
        lens = torch.tensor([len(w) for w in wavs])
        batch = torch.zeros(len(wavs), int(lens.max()))
        for j, w in enumerate(wavs):
            batch[j, :len(w)] = torch.from_numpy(w)
        if ctx_on:
            model.prompt_ids = build_context_ids(model, cfg["context"], rows[segs[idx[0]][0]].get("context")).to(dev)
        hyps = model.transcribe(batch.to(dev), lens.to(dev), cfg["max_new_tokens"])
        for k, h in zip(idx, hyps):
            out[k] = h
        done = b + len(idx)
        if (b // bs) % 5 == 0 or done == len(order):
            el = time.time() - t0
            log.info("decoded %d/%d segments (%.1fs elapsed, ETA %.0fs)", done, len(order), el,
                     el / done * (len(order) - done))
    model.prompt_ids = orig_prompt
    return out


def breakdown(rows, key_fn):
    groups = defaultdict(list)
    for r in rows:
        groups[key_fn(r)].append(r)
    return {k: {kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in aggregate(g).items()}
            for k, g in groups.items()}


def bucket_name(d, edges):
    for lo, hi in zip(edges, edges[1:] + [None]):
        if d >= lo and (hi is None or d < hi):
            return f"[{lo},{hi})s" if hi is not None else f">={lo}s"
    return f"<{edges[0]}s"


def evaluate_language(model, cfg, lang, out_dir, dev, state):
    man = manifest_path(cfg, lang)
    if not os.path.exists(man):
        prepare_language(cfg, lang)
    rows = load_manifest(man, cfg["max_samples"])
    log.info("[%s] %d samples (%.3f h)", lang, len(rows), sum(r["duration"] for r in rows) / 3600)
    segs, stats = make_segments(rows, cfg["audio"])
    log.info("[%s] audio policy stats (min %.1fs, max %.1fs; short=%s long=%s): %s", lang,
             cfg["audio"]["min_duration_s"], cfg["audio"]["max_duration_s"], cfg["audio"]["short_policy"],
             cfg["audio"]["long_policy"], stats)
    t0 = time.time()
    seg_hyps = transcribe_segments(model, segs, rows, cfg, dev)
    infer_s = time.time() - t0
    pieces = defaultdict(list)
    for (i, j, _), h in zip(segs, seg_hyps):
        pieces[i].append((j, h))
    scored = []
    for i, r in enumerate(rows):
        hyp = " ".join(h for _, h in sorted(pieces[i]) if h)
        ref_n, hyp_n = normalize(r["text"], cfg["normalize"]), normalize(hyp, cfg["normalize"])
        we, wn, ce, cn = sample_errors(ref_n, hyp_n)
        scored.append({"id": r["id"], "duration": r["duration"], "reference": r["text"], "hypothesis": hyp,
                       "reference_norm": ref_n, "hypothesis_norm": hyp_n, "we": we, "wn": wn, "ce": ce, "cn": cn,
                       "wer": we / max(wn, 1), "cer": ce / max(cn, 1),
                       **{c: r.get(c) for c in cfg["benchmark"]["category_columns"]}})
    with open(os.path.join(out_dir, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for s in scored:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    r4 = lambda d: {k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()}  # noqa: E731
    edges = cfg["duration_buckets_s"]
    metrics = {
        "language": lang, "benchmark": cfg["benchmark"]["name"], "split": cfg["benchmark"]["split"],
        "run_name": cfg["checkpoint"]["run_name"], "checkpoint": cfg["checkpoint"]["which"],
        "checkpoint_step": state.get("step"), "context_enabled": cfg["context"]["enabled"],
        "overall": r4(aggregate(scored)),
        "mean_sample_wer": round(float(np.mean([s["wer"] for s in scored])), 5),
        "empty_hypotheses": sum(1 for s in scored if not s["hypothesis_norm"]),
        "audio_policy": {**stats, "long_policy": cfg["audio"]["long_policy"], "short_policy": cfg["audio"]["short_policy"]},
        "by_duration": breakdown(scored, lambda s: bucket_name(s["duration"], edges)),
        "inference_seconds": round(infer_s, 1), "audio_hours": round(sum(s["duration"] for s in scored) / 3600, 4),
        "rtf": round(infer_s / max(sum(s["duration"] for s in scored), 1e-9), 4),
        "normalize": cfg["normalize"], "max_samples": cfg["max_samples"],
    }
    for c in cfg["benchmark"]["category_columns"]:
        metrics[f"by_{c}"] = breakdown(scored, lambda s, c=c: s.get(c))
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    o = metrics["overall"]
    log.info("[%s] WER %.2f%%  CER %.2f%%  (n=%d, empty hyps=%d, RTF %.3f)", lang, 100 * o["wer"], 100 * o["cer"],
             o["n"], metrics["empty_hypotheses"], metrics["rtf"])
    for k, v in metrics["by_duration"].items():
        log.info("[%s]   %-10s n=%-4d WER %.2f%% CER %.2f%%", lang, k, v["n"], 100 * v["wer"], 100 * v["cer"])
    worst = sorted(scored, key=lambda s: -s["wer"])[:3]
    for s in worst:
        log.info("[%s] worst: REF=%s | HYP=%s", lang, s["reference"], s["hypothesis"])
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    args, overrides = ap.parse_known_args()
    cfg = load_config(args.config, overrides)
    ck, ctx = cfg["checkpoint"], cfg["context"]
    suffix = f"{ck['which']}" + ("_ctx" if ctx["enabled"] else "")
    bench_dir = os.path.join(cfg["paths"]["output_dir"], ck["run_name"], cfg["benchmark"]["name"])
    os.makedirs(bench_dir, exist_ok=True)
    setup_logging(os.path.join(bench_dir, f"eval_{suffix}.log"))
    log.info("resolved config:\n%s", resolved_config_str(cfg))
    if ctx["enabled"]:
        log.warning("EXPERIMENTAL: context prompting enabled; the model was not trained with context")
    if cfg["decoding"]["num_beams"] != 1:
        raise NotImplementedError("only greedy decoding (decoding.num_beams=1) is implemented")
    seed_everything(cfg["seed"])
    dev = torch.device(cfg["device"])
    if dev.type == "cuda":
        assert torch.cuda.is_available(), "CUDA not available (set CUDA_VISIBLE_DEVICES or device=cpu)"
    model, state = load_model(cfg, dev)
    summary = {}
    for lang in cfg["benchmark"]["languages"]:
        out_dir = os.path.join(bench_dir, f"{lang}_{suffix}")
        os.makedirs(out_dir, exist_ok=True)
        m = evaluate_language(model, cfg, lang, out_dir, dev, state)
        summary[lang] = {"wer": m["overall"]["wer"], "cer": m["overall"]["cer"], "n": m["overall"]["n"]}
        log.info("[%s] outputs in %s", lang, out_dir)
    with open(os.path.join(bench_dir, f"summary_{suffix}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log.info("summary: %s", summary)


if __name__ == "__main__":
    main()
