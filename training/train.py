"""Train the Conformer -> projector -> Nandi(+LoRA) Hindi ASR model.

    ./training/launch.sh [--smoke] [key=value ...]
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (build_scheduler, compute_wer_cer, count_params, load_config, resolved_config_str,  # noqa: E402
                   seed_everything, setup_logging)

SMOKE = ["run_name=smoke", "train.max_steps=20", "train.max_train_samples=64", "eval.max_samples=16",
         "eval.max_new_tokens=100", "train.batch_size=4", "train.grad_accum=2", "train.log_every=2",
         "train.eval_every=10", "train.save_every=10", "optim.warmup_steps=5", "train.num_workers=2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml"))
    ap.add_argument("--smoke", action="store_true", help="tiny run (20 steps, 64 clips) into run_name=smoke")
    args, overrides = ap.parse_known_args()
    cfg = load_config(args.config, (SMOKE if args.smoke else []) + overrides)
    tr, op, ev = cfg["train"], cfg["optim"], cfg["eval"]

    run = cfg["run_name"]
    run_dir = os.path.join(cfg["paths"]["output_dir"], run)
    log_dir = os.path.join(cfg["paths"]["log_dir"], run)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    setup_logging(os.path.join(log_dir, "train.log"))
    import logging
    log = logging.getLogger("train")
    log.info("resolved config:\n%s", resolved_config_str(cfg))
    seed_everything(cfg["seed"])

    from dataset import ASRDataset, collate
    from model import ASRModel, load_checkpoint, save_checkpoint

    assert torch.cuda.is_available(), "CUDA GPU required (set CUDA_VISIBLE_DEVICES)"
    dev = torch.device("cuda")
    log.info("GPU: %s (CUDA_VISIBLE_DEVICES=%s)", torch.cuda.get_device_name(0), os.environ.get("CUDA_VISIBLE_DEVICES"))
    model = ASRModel(cfg, token=os.environ.get("HF_TOKEN")).to(dev)
    comps = model.component_params()
    for name, n in count_params(comps).items():
        log.info("trainable params %-10s %8.2fM", name, n / 1e6)
    log.info("total params %.1fM, trainable %.1fM", sum(p.numel() for p in model.parameters()) / 1e6,
             sum(sum(p.numel() for p in ps) for ps in comps.values()) / 1e6)

    tok, sr, a = model.decoder.tokenizer, cfg["audio"]["sample_rate"], cfg["audio"]
    train_ds = ASRDataset(cfg["paths"]["train_manifest"], tok, model.eos_id, sr, a["min_duration_s"],
                          a["max_duration_s"], tr.get("max_train_samples"))
    val_ds = ASRDataset(cfg["paths"]["val_manifest"], tok, model.eos_id, sr, a["min_duration_s"],
                        a["max_duration_s"], ev.get("max_samples"))

    # parameter groups with per-component LR; no weight decay on biases/norms/LoRA
    lrs = {"encoder": op["lr_encoder"], "projector": op["lr_projector"], "lora": op["lr_lora"]}
    groups = []
    for name, ps in comps.items():
        if not ps:
            continue
        decay = [p for p in ps if p.ndim >= 2 and name != "lora"]
        nodecay = [p for p in ps if not (p.ndim >= 2 and name != "lora")]
        if decay:
            groups.append({"params": decay, "lr": lrs[name], "weight_decay": op["weight_decay"], "name": name})
        if nodecay:
            groups.append({"params": nodecay, "lr": lrs[name], "weight_decay": 0.0, "name": name + "_nd"})
    optimizer = torch.optim.AdamW(groups, betas=tuple(op["betas"]), eps=op["eps"], fused=True)

    bs, accum = tr["batch_size"], tr["grad_accum"]
    micro_per_epoch = len(train_ds) // bs
    steps_per_epoch = max(1, micro_per_epoch // accum)
    total_steps = tr["max_steps"] or tr["epochs"] * steps_per_epoch
    scheduler = build_scheduler(optimizer, op["scheduler"], op["warmup_steps"], total_steps, op["min_lr_ratio"])
    log.info("train clips %d, val clips %d | micro-batch %d x accum %d = %d | %d opt steps/epoch, %d total",
             len(train_ds), len(val_ds), bs, accum, bs * accum, steps_per_epoch, total_steps)

    import numpy as np
    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(log_dir)
    metrics_f = open(os.path.join(log_dir, "metrics.jsonl"), "a")

    def write_metrics(d):
        metrics_f.write(json.dumps(d, ensure_ascii=False) + "\n")
        metrics_f.flush()
        for k, v in d.items():
            if isinstance(v, (int, float)) and k not in ("step", "epoch"):
                tb.add_scalar(k, v, d["step"])

    state = {"step": 0, "best": float("inf"), "best_step": -1}
    resume = tr.get("resume")
    if resume == "auto":
        resume = os.path.join(run_dir, "latest")
        resume = resume if os.path.isdir(resume) else None
    if resume:
        st = load_checkpoint(model, resume, optimizer, scheduler)
        state.update({k: st[k] for k in ("step", "best", "best_step")})
        log.info("resumed from %s at step %d (best %s=%.4f @ %d)", resume, state["step"], tr["best_metric"],
                 state["best"], state["best_step"])
    # Encoder warm-up freeze: encoder params stay in the optimizer but get no grads (AdamW skips grad=None)
    # until `freeze.encoder_warmup_steps`, so the projector/LoRA align first.
    enc_warmup = int(cfg["freeze"].get("encoder_warmup_steps", 0) or 0) if comps["encoder"] else 0

    def set_encoder_grad(flag):
        for p in comps["encoder"]:
            p.requires_grad_(flag)

    if enc_warmup and state["step"] < enc_warmup:
        set_encoder_grad(False)
        log.info("encoder frozen until step %d (freeze.encoder_warmup_steps)", enc_warmup)
    with open(os.path.join(run_dir, "config_resolved.yaml"), "w") as f:
        f.write(resolved_config_str(cfg))

    def make_loader(ds, batches, workers):
        return DataLoader(ds, batch_sampler=batches, collate_fn=collate, num_workers=workers,
                          pin_memory=True, prefetch_factor=2 if workers else None)

    def to_dev(b):
        return b["wavs"].to(dev, non_blocking=True), b["wav_lens"].to(dev, non_blocking=True)

    @torch.no_grad()
    def evaluate(step):
        model.eval()
        t0 = time.time()
        idx = list(range(len(val_ds)))
        batches = [idx[i:i + ev["batch_size"]] for i in range(0, len(idx), ev["batch_size"])]
        loss_sum = n_tok = 0
        refs, hyps = [], []
        for b in make_loader(val_ds, batches, tr["num_workers"]):
            w, wl = to_dev(b)
            out = model(w, wl, b["target_ids"])
            loss_sum += out["loss"].item() * out["n_tokens"]
            n_tok += out["n_tokens"]
            hyps += model.transcribe(w, wl, ev["max_new_tokens"])
            refs += b["texts"]
        wer, cer = compute_wer_cer(refs, hyps)
        res = {"step": step, "val/loss": loss_sum / max(n_tok, 1), "val/wer": wer, "val/cer": cer}
        log.info("EVAL step %d | val_loss %.4f | WER %.4f | CER %.4f | %d clips in %.1fs", step, res["val/loss"], wer,
                 cer, len(refs), time.time() - t0)
        for i in range(min(ev["num_examples"], len(refs))):
            log.info("  REF: %s\n  HYP: %s", refs[i], hyps[i])
        write_metrics(res)
        model.train()
        return res

    def save(tag, with_opt):
        t0 = time.time()
        save_checkpoint(model, os.path.join(run_dir, tag), optimizer if with_opt else None,
                        scheduler if with_opt else None, dict(state))
        log.info("saved checkpoint %s (step %d) in %.1fs", tag, state["step"], time.time() - t0)

    model.train()
    step = state["step"]
    epoch = step // steps_per_epoch
    skip_micro = (step % steps_per_epoch) * accum
    t_log, samples, audio_s, loss_acc, gn_acc, n_acc = time.time(), 0, 0.0, 0.0, 0.0, 0
    t_start, step_start = time.time(), step
    log.info("starting training at step %d / %d (epoch %d)", step, total_steps, epoch)

    while step < total_steps:
        order = list(range(len(train_ds)))
        random.Random(cfg["seed"] + epoch).shuffle(order)
        batches = [order[i * bs:(i + 1) * bs] for i in range(micro_per_epoch)][skip_micro:]
        skip_micro = 0
        micro = 0
        for b in make_loader(train_ds, batches, tr["num_workers"]):
            w, wl = to_dev(b)
            out = model(w, wl, b["target_ids"])
            (out["loss"] / accum).backward()
            loss_acc += out["loss"].item()
            samples += len(b["texts"])
            audio_s += wl.sum().item() / sr
            micro += 1
            if micro % accum:
                continue
            params = [p for ps in comps.values() for p in ps]
            gn = torch.nn.utils.clip_grad_norm_(params, op["grad_clip"]).item()
            if not math.isfinite(gn):
                log.warning("non-finite grad norm at step %d; skipping update", step)
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            state["step"] = step
            if enc_warmup and step == enc_warmup:
                set_encoder_grad(True)
                log.info("step %d: encoder unfrozen", step)
            gn_acc += gn
            n_acc += 1

            if step % tr["log_every"] == 0 or step == total_steps:
                dt = time.time() - t_log
                eta = (time.time() - t_start) / max(step - step_start, 1) * (total_steps - step)
                lr_s = " ".join(f"lr_{g['name']}={g['lr']:.2e}" for g in optimizer.param_groups if not g["name"].endswith("_nd"))
                loss = loss_acc / (n_acc * accum)
                log.info("step %d/%d ep %d | loss %.4f | gnorm %.2f | %s | %.1f samp/s %.0f audio-s/s | mem %.1f/%.1fG | ETA %s",
                         step, total_steps, epoch, loss, gn_acc / n_acc, lr_s, samples / dt, audio_s / dt,
                         torch.cuda.max_memory_allocated() / 2**30, torch.cuda.get_device_properties(0).total_memory / 2**30,
                         time.strftime("%H:%M:%S", time.gmtime(eta)))
                write_metrics({"step": step, "epoch": epoch, "train/loss": loss, "train/grad_norm": gn_acc / n_acc,
                               "train/samples_per_s": samples / dt,
                               **{f"lr/{g['name']}": g["lr"] for g in optimizer.param_groups if not g["name"].endswith("_nd")}})
                t_log, samples, audio_s, loss_acc, gn_acc, n_acc = time.time(), 0, 0.0, 0.0, 0.0, 0

            if step % tr["eval_every"] == 0 or step == total_steps:
                res = evaluate(step)
                m = res["val/" + tr["best_metric"]]
                if m < state["best"]:
                    state["best"], state["best_step"] = m, step
                    log.info("new best val %s %.4f", tr["best_metric"], m)
                    save("best", with_opt=False)
            if step % tr["save_every"] == 0 or step == total_steps:
                save("latest", with_opt=tr["keep_optimizer_in_latest"])
            if step >= total_steps:
                break
        epoch += 1

    log.info("done. best val %s %.4f at step %d", tr["best_metric"], state["best"], state["best_step"])
    tb.close()


if __name__ == "__main__":
    main()
