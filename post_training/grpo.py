"""GRPO post-training of the Hindi ASR model (Conformer -> projector -> Nandi + LoRA) with reward = -WER.

    ./post_training/launch.sh [key=value ...]

Per optimizer step: sample `prompts_per_micro * grad_accum` audio clips, draw G completions each (pure temperature
sampling, no repetition guards), reward = -WER (see rewards.py), group-normalised advantages, then a PPO-style clipped
policy-gradient update plus a k3 KL penalty to a frozen reference policy (DeepSeekMath GRPO, arXiv 2402.03300).

Reference policy: the SFT checkpoint itself. A frozen snapshot of exactly the parameters being trained (LoRA and/or
projector and/or encoder, as loaded from the SFT checkpoint) is kept on the GPU; reference log-probs are computed under
no_grad by swapping the snapshot tensors into the parameters (`reference_policy()`), so frozen components are shared
and no extra model copy is needed. Using "LoRA disabled" instead would give the bare LLM, which is NOT the SFT policy.

Teacher-forced log-probs use the exact SFT sequence construction (`ASRModel._build_training_inputs`:
[BOS][audio][prompt][transcript+EOS]) and the rollout prefix mirrors `ASRModel.transcribe`; every step logs
`logp_gap_mean/max` = |rollout logp - teacher-forced logp| as a consistency check.
"""
import argparse
import contextlib
import copy
import json
import logging
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "training"))
sys.path.insert(0, HERE)
from utils import (build_scheduler, count_params, load_config, resolved_config_str,  # noqa: E402
                   seed_everything, setup_logging)
from rewards import compute_rewards  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "..", "evaluation"))
from normalize import aggregate, normalize, sample_errors  # noqa: E402

log = logging.getLogger("grpo")
COMPONENTS = ("lora", "projector", "encoder")


def parse_trainable(spec):
    names = [spec] if isinstance(spec, str) else list(spec)
    if names == ["all"]:
        return list(COMPONENTS)
    bad = [n for n in names if n not in COMPONENTS]
    if bad or not names:
        raise ValueError(f"grpo.trainable must be a subset of {COMPONENTS} or 'all', got {spec!r}")
    return names


def apply_trainable(model, trainable):
    for q in model.encoder.parameters():
        q.requires_grad_("encoder" in trainable)
    for q in model.projector.parameters():
        q.requires_grad_("projector" in trainable)
    for n, q in model.decoder.peft.named_parameters():
        if "lora_" in n:
            q.requires_grad_("lora" in trainable)  # base LLM weights stay frozen


def top_p_filter(logits, p):
    sl, si = logits.sort(descending=True)
    pr = sl.softmax(-1)
    sl = sl.masked_fill((pr.cumsum(-1) - pr) > p, float("-inf"))  # always keeps the top-1 token
    return torch.full_like(logits, float("-inf")).scatter(1, si, sl)


@torch.no_grad()
def rollout(model, audio, audio_lens, G, gcfg):
    """Sample G completions per clip. audio (B,T,d) -> N=B*G sequences (clip-major: row i*G+g is clip i).

    Returns gen ids (N,L), lengths incl. EOS (N,), has_eos (N,) and the rollout log-prob of each sampled token under
    the temperature-scaled full distribution (N,L).
    """
    from transformers import DynamicCache

    dec, dev = model.decoder, audio.device
    audio, audio_lens = audio.repeat_interleave(G, 0), audio_lens.repeat_interleave(G, 0)
    N, T, L = audio.shape[0], gcfg["temperature"], gcfg["max_new_tokens"]
    bos = dec.embed_tokens(model.bos_ids.to(dev)).to(audio.dtype)
    prompt = dec.embed_tokens(model.prompt_ids.to(dev)).to(audio.dtype)
    pre = [torch.cat([bos, audio[i, :audio_lens[i]], prompt]) for i in range(N)]
    P = max(p.shape[0] for p in pre)
    emb = audio.new_zeros(N, P, audio.shape[-1])
    mask = torch.zeros(N, P, dtype=torch.long, device=dev)
    for i, p in enumerate(pre):  # left padding
        emb[i, P - len(p):], mask[i, P - len(p):] = p, 1
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    cache = DynamicCache()
    out = dec.hidden(emb, mask, pos, cache, use_cache=True)
    eos = model.eos_id
    gen = torch.full((N, L), eos, dtype=torch.long, device=dev)
    lps = torch.zeros(N, L, device=dev)
    lens = torch.zeros(N, dtype=torch.long, device=dev)
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    has_eos = torch.zeros(N, dtype=torch.bool, device=dev)
    last_pos = pos[:, -1]
    for t in range(L):
        logits = dec.logits(out.last_hidden_state[:, -1]).float() / T
        lp_full = logits.log_softmax(-1)
        samp = top_p_filter(logits, gcfg["top_p"]) if gcfg["top_p"] < 1.0 else logits
        nxt = torch.multinomial(samp.softmax(-1), 1).squeeze(1)
        nxt = torch.where(alive, nxt, torch.full_like(nxt, eos))
        gen[:, t] = nxt
        lps[:, t] = lp_full.gather(1, nxt[:, None]).squeeze(1) * alive
        lens += alive
        is_eos = alive & (nxt == eos)
        has_eos |= is_eos
        alive &= ~is_eos
        if not alive.any():
            break
        mask = torch.cat([mask, torch.ones(N, 1, dtype=torch.long, device=dev)], 1)
        last_pos = last_pos + 1
        out = dec.hidden(dec.embed_tokens(nxt[:, None]).to(audio.dtype), mask, last_pos[:, None], cache, use_cache=True)
    return gen, lens, has_eos, lps


def token_logps(model, audio, audio_lens, target_ids, T):
    """Teacher-forced per-token log-probs of the targets under the SFT input layout -> (N,Lt), valid mask (N,Lt)."""
    emb, mask, labels = model._build_training_inputs(audio, audio_lens, target_ids)
    h = model.decoder.hidden(emb, mask).last_hidden_state
    shift = labels[:, 1:]
    sel = shift != -100
    logits = model.decoder.logits(h[:, :-1][sel]).float() / T  # only transcript positions
    lp = -F.cross_entropy(logits, shift[sel], reduction="none")
    tl = torch.tensor([len(t) for t in target_ids], device=lp.device)
    tm = torch.arange(int(tl.max()), device=lp.device)[None] < tl[:, None]
    out = lp.new_zeros(tm.shape)
    out[tm] = lp  # selected positions are ordered sequence-major, token order within a sequence
    return out, tm


class Trainer:
    def __init__(self, cfg, token):
        from model import ASRModel, load_checkpoint
        self.cfg, g = cfg, cfg["grpo"]
        self.g, self.op, self.rcfg, self.ev = g, cfg["optim"], cfg["reward"], cfg["eval"]
        self.trainable = parse_trainable(g["trainable"])
        init = cfg["init"]["checkpoint"]
        mpath = cfg["init"].get("model_config") or os.path.join(os.path.dirname(init.rstrip("/")), "config_resolved.yaml")
        log.info("model config: %s | init checkpoint: %s", mpath, init)
        mcfg = yaml.safe_load(open(mpath))
        mcfg["audio"]["sample_rate"] = cfg["audio"]["sample_rate"]
        self.base_cfg = copy.deepcopy(mcfg)  # what evaluation/evaluate.py needs (written as config_resolved.yaml)
        self.base_cfg["eval"] = {**mcfg.get("eval", {}), **{k: self.ev[k] for k in
                                 ("max_new_tokens", "repetition_penalty", "no_repeat_ngram_size")}}
        mcfg["train"]["gradient_checkpointing"] = g["gradient_checkpointing"]
        mcfg["train"]["precision"] = g["precision"]
        mcfg["decoder"]["lora"]["dropout"] = g["lora_dropout"]
        mcfg["eval"] = self.base_cfg["eval"]
        self.dev = torch.device("cuda")
        self.model = ASRModel(mcfg, token=token).to(self.dev)
        load_checkpoint(self.model, init)
        apply_trainable(self.model, self.trainable)
        self.comps = self.model.component_params()
        self.tparams = [p for ps in self.comps.values() for p in ps]
        assert self.tparams, "nothing is trainable"
        # frozen SFT snapshot of exactly the trainable tensors (reference policy for the KL term)
        self.ref = [p.detach().clone() for p in self.tparams] if g["beta"] > 0 else None
        self.audio_trainable = bool({"encoder", "projector"} & set(self.trainable))

    @contextlib.contextmanager
    def reference_policy(self):
        cur = [p.data for p in self.tparams]
        for p, r in zip(self.tparams, self.ref):
            p.data = r
        try:
            yield
        finally:
            for p, c in zip(self.tparams, cur):
                p.data = c

    def encode(self, wavs, wav_lens):
        return self.model.encode_audio(wavs, wav_lens)


def make_groups(trainer):
    op, lrs = trainer.op, {"encoder": trainer.op["lr_encoder"], "projector": trainer.op["lr_projector"],
                           "lora": trainer.op["lr_lora"]}
    groups = []
    for name, ps in trainer.comps.items():
        if not ps:
            continue
        decay = [p for p in ps if p.ndim >= 2 and name != "lora"]
        nodecay = [p for p in ps if not (p.ndim >= 2 and name != "lora")]
        if decay:
            groups.append({"params": decay, "lr": lrs[name], "weight_decay": op["weight_decay"], "name": name})
        if nodecay:
            groups.append({"params": nodecay, "lr": lrs[name], "weight_decay": 0.0, "name": name + "_nd"})
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    args, overrides = ap.parse_known_args()
    cfg = load_config(args.config, overrides)
    run_dir = os.path.join(cfg["paths"]["output_dir"], cfg["run_name"])
    log_dir = os.path.join(cfg["paths"]["log_dir"], cfg["run_name"])
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    setup_logging(os.path.join(log_dir, "train.log"))
    log.info("resolved config:\n%s", resolved_config_str(cfg))
    seed_everything(cfg["seed"])
    assert torch.cuda.is_available(), "CUDA GPU required (set CUDA_VISIBLE_DEVICES)"
    log.info("GPU: %s (CUDA_VISIBLE_DEVICES=%s)", torch.cuda.get_device_name(0), os.environ.get("CUDA_VISIBLE_DEVICES"))

    from dataset import ASRDataset, collate
    from model import load_checkpoint, save_checkpoint
    from torch.utils.tensorboard import SummaryWriter

    tr = Trainer(cfg, os.environ.get("HF_TOKEN"))
    model, g, op, ev, rcfg, dev = tr.model, tr.g, tr.op, tr.ev, tr.rcfg, tr.dev
    for name, n in count_params(tr.comps).items():
        log.info("trainable params %-10s %8.2fM", name, n / 1e6)
    log.info("trainable components: %s | reference snapshot: %s", tr.trainable,
             "yes (beta=%g)" % g["beta"] if tr.ref is not None else "no (beta=0)")

    tok, sr, a = model.decoder.tokenizer, cfg["audio"]["sample_rate"], cfg["audio"]
    train_ds = ASRDataset(cfg["paths"]["train_manifest"], tok, model.eos_id, sr, a["min_duration_s"], a["max_duration_s"])
    val_ds = ASRDataset(cfg["paths"]["val_manifest"], tok, model.eos_id, sr, a["min_duration_s"], a["max_duration_s"],
                        ev.get("max_samples"))
    optimizer = torch.optim.AdamW(make_groups(tr), betas=tuple(op["betas"]), eps=op["eps"], fused=True)
    ppm, accum, G = g["prompts_per_micro"], g["grad_accum"], g["group_size"]
    spe = max(1, len(train_ds) // ppm // accum)
    total_steps = g["max_steps"] or g["epochs"] * spe
    n_iter = g["num_iterations"]
    scheduler = build_scheduler(optimizer, op["scheduler"], op["warmup_steps"], total_steps * n_iter, op["min_lr_ratio"])
    log.info("train clips %d, val clips %d | %d clips/step x G=%d = %d sequences/step | %d steps/epoch, %d total",
             len(train_ds), len(val_ds), ppm * accum, G, ppm * accum * G, spe, total_steps)

    tb = SummaryWriter(log_dir)
    metrics_f = open(os.path.join(log_dir, "metrics.jsonl"), "a")

    def write_metrics(d):
        metrics_f.write(json.dumps(d, ensure_ascii=False) + "\n")
        metrics_f.flush()
        for k, v in d.items():
            if isinstance(v, (int, float)) and k not in ("step",):
                tb.add_scalar(k, v, d["step"])

    state = {"step": 0, "best": float("inf"), "best_step": -1}
    resume = cfg["logging"].get("resume")
    if resume == "auto":
        resume = os.path.join(run_dir, "latest")
        resume = resume if os.path.isdir(resume) else None
    if resume:  # the reference snapshot was taken from the init checkpoint before this load
        st = load_checkpoint(model, resume, optimizer, scheduler)
        state.update({k: st[k] for k in ("step", "best", "best_step")})
        log.info("resumed from %s at step %d (best val WER %.4f @ %d)", resume, state["step"], state["best"],
                 state["best_step"])
    out_cfg = copy.deepcopy(tr.base_cfg)  # evaluation/evaluate.py reads the model config from here
    out_cfg["run_name"] = cfg["run_name"]
    out_cfg["post_training"] = cfg
    with open(os.path.join(run_dir, "config_resolved.yaml"), "w") as f:
        f.write(resolved_config_str(out_cfg))

    def autocast():
        return model._autocast()

    @torch.no_grad()
    def evaluate(step):
        model.eval()
        t0 = time.time()
        rows, refs, hyps = [], [], []
        idx = list(range(len(val_ds)))
        bs = ev["batch_size"]
        batches = [idx[i:i + bs] for i in range(0, len(idx), bs)]
        loader = DataLoader(val_ds, batch_sampler=batches, collate_fn=collate, num_workers=g["num_workers"])
        for b in loader:
            w, wl = b["wavs"].to(dev), b["wav_lens"].to(dev)
            hyps += model.transcribe(w, wl, ev["max_new_tokens"])
            refs += b["texts"]
        for r, h in zip(refs, hyps):
            we, wn, ce, cn = sample_errors(normalize(r, rcfg["normalize"]), normalize(h, rcfg["normalize"]))
            rows.append({"we": we, "wn": wn, "ce": ce, "cn": cn})
        agg = aggregate(rows)
        res = {"step": step, "val/wer": agg["wer"], "val/cer": agg["cer"]}
        log.info("EVAL step %d | WER %.4f | CER %.4f | %d clips in %.1fs", step, agg["wer"], agg["cer"], len(refs),
                 time.time() - t0)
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

    def do_eval(step):
        res = evaluate(step)
        if res["val/wer"] < state["best"]:
            state["best"], state["best_step"] = res["val/wer"], step
            log.info("new best val WER %.4f", res["val/wer"])
            if step > 0:  # step 0 is the SFT checkpoint itself
                save("best", with_opt=False)

    def decode(gen, lens, has_eos):
        texts = []
        for row, n, e in zip(gen.tolist(), lens.tolist(), has_eos.tolist()):
            ids = row[:n - 1] if e else row[:n]  # drop the EOS token
            texts.append(tok.decode(ids, skip_special_tokens=True).strip())
        return texts

    def make_chunk(b):
        """Rollout + rewards + advantages for ppm clips (no grad). Returns a dict of tensors."""
        w, wl = b["wavs"].to(dev), b["wav_lens"].to(dev)
        model.eval()
        with torch.no_grad(), autocast():
            audio, alens = tr.encode(w, wl)
            gen, lens, has_eos, lps = rollout(model, audio, alens, G, {**g})
        texts = decode(gen, lens, has_eos)
        refs = [t for t in b["texts"] for _ in range(G)]
        rew, wers, cers = compute_rewards(refs, texts, has_eos.tolist(), rcfg)
        R = torch.tensor(rew, device=dev).view(-1, G)
        std = R.std(1, keepdim=True)
        adv = (R - R.mean(1, keepdim=True)) / (std + g["adv_std_eps"])
        zero = std.squeeze(1) < g["zero_std_tol"]
        adv[zero] = 0.0
        return {"w": w, "wl": wl, "audio": audio.detach(), "alens": alens, "targets": [gen[i, :int(lens[i])].tolist()
                for i in range(gen.shape[0])], "gen_lps": lps, "adv": adv.view(-1), "rew": R.view(-1),
                "wer": torch.tensor(wers, device=dev), "lens": lens, "eos": has_eos, "zero": zero, "texts": texts,
                "refs": refs, "old": None, "refl": None}

    def chunk_logps(c):
        # frozen encoder+projector: reuse the rollout audio embeddings; otherwise recompute (grad / swapped ref)
        audio, alens = tr.encode(c["w"], c["wl"]) if tr.audio_trainable else (c["audio"], c["alens"])
        return token_logps(model, audio.repeat_interleave(G, 0), alens.repeat_interleave(G, 0), c["targets"],
                           g["temperature"])

    # ---- data order (resumable): per-epoch shuffle seeded by seed+epoch
    step = state["step"]
    epoch, skip_micro = step // spe, (step % spe) * accum
    model.train()
    if step == 0:
        do_eval(0)
    t_start, step_start = time.time(), step
    log.info("starting GRPO at step %d / %d", step, total_steps)

    while step < total_steps:
        order = list(range(len(train_ds)))
        random.Random(cfg["seed"] + epoch).shuffle(order)
        batches = [order[i * ppm:(i + 1) * ppm] for i in range(spe * accum)][skip_micro:]
        skip_micro = 0
        loader = DataLoader(train_ds, batch_sampler=batches, collate_fn=collate, num_workers=g["num_workers"],
                            pin_memory=True, prefetch_factor=2 if g["num_workers"] else None)
        it = iter(loader)
        for _ in range(len(batches) // accum):
            t0 = time.time()
            torch.manual_seed(cfg["seed"] * 1_000_003 + step)
            # ---- 1. rollouts, rewards, advantages (current policy)
            chunks = [make_chunk(next(it)) for _ in range(accum)]
            t_roll = time.time() - t0
            with torch.no_grad(), autocast():
                if n_iter > 1:  # old log-probs: fixed teacher-forced snapshot of the rollout policy
                    for c in chunks:
                        c["old"] = chunk_logps(c)[0]
                if tr.ref is not None:
                    with tr.reference_policy():
                        for c in chunks:
                            c["refl"] = chunk_logps(c)[0]
            # ---- 2. policy-gradient updates
            model.train()
            m = {"loss": 0.0, "pg": 0.0, "kl": 0.0, "clip": 0.0, "tok": 0, "gap_sum": 0.0, "gap_max": 0.0}
            gn_total, gn_comp = 0.0, {}
            for k in range(n_iter):
                optimizer.zero_grad(set_to_none=True)
                for c in chunks:
                    with autocast():
                        lp, tm = chunk_logps(c)
                        mask = tm.float()
                        old = c["old"] if n_iter > 1 else lp.detach()
                        A = c["adv"][:, None]
                        ratio = (lp - old).exp()
                        pg = -torch.min(ratio * A, ratio.clamp(1 - g["clip_eps"], 1 + g["clip_eps"]) * A)
                        kl = torch.zeros_like(pg)
                        loss_tok = pg
                        if tr.ref is not None:
                            d = c["refl"] - lp
                            kl = d.exp() - d - 1  # k3 estimator
                            loss_tok = pg + g["beta"] * kl
                        if g["loss_type"] == "sequence":
                            loss = ((loss_tok * mask).sum(1) / mask.sum(1)).mean()
                        else:
                            loss = (loss_tok * mask).sum() / mask.sum()
                    (loss / accum).backward()
                    with torch.no_grad():
                        nt = int(mask.sum())
                        m["tok"] += nt
                        m["loss"] += loss.item() / accum
                        m["pg"] += (pg * mask).sum().item()
                        m["kl"] += (kl * mask).sum().item()
                        clipped = ((A > 0) & (ratio > 1 + g["clip_eps"])) | ((A < 0) & (ratio < 1 - g["clip_eps"]))
                        m["clip"] += (clipped.float() * mask).sum().item()
                        if k == 0:  # rollout vs teacher-forced consistency
                            gap = ((lp.detach() - c["gen_lps"][:, :lp.shape[1]]).abs() * mask)
                            m["gap_sum"] += gap.sum().item()
                            m["gap_max"] = max(m["gap_max"], gap.max().item())
                gn_comp = {n: torch.norm(torch.stack([p.grad.norm() for p in ps if p.grad is not None] or
                                                    [torch.zeros((), device=dev)])).item()
                           for n, ps in tr.comps.items() if ps}
                gn = torch.nn.utils.clip_grad_norm_(tr.tparams, op["grad_clip"]).item()
                gn_total = gn
                if not math.isfinite(gn):
                    log.warning("non-finite grad norm at step %d; skipping update", step)
                    optimizer.zero_grad(set_to_none=True)
                    continue
                optimizer.step()
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            state["step"] = step

            # ---- 3. logging
            R = torch.cat([c["rew"] for c in chunks])
            Rg = R.view(-1, G)
            lens_all = torch.cat([c["lens"] for c in chunks]).float()
            eos_all = torch.cat([c["eos"] for c in chunks]).float()
            wer_all = torch.cat([c["wer"] for c in chunks])
            zero_frac = torch.cat([c["zero"] for c in chunks]).float().mean().item()
            ntok = max(m["tok"], 1)
            dt = time.time() - t0
            nseq = len(R)
            row = {"step": step, "epoch": epoch, "reward_mean": R.mean().item(), "reward_std": Rg.std(1).mean().item(),
                   "sample_wer": wer_all.mean().item(), "zero_std_frac": zero_frac, "kl": m["kl"] / ntok,
                   "clip_frac": m["clip"] / ntok, "policy_loss": m["pg"] / ntok, "loss": m["loss"] / n_iter,
                   "grad_norm": gn_total, "gen_len": lens_all.mean().item(), "eos_rate": eos_all.mean().item(),
                   "logp_gap_mean": m["gap_sum"] / ntok * n_iter, "logp_gap_max": m["gap_max"],
                   "seq_per_s": nseq / dt, "tok_per_s": lens_all.sum().item() / dt, "rollout_s": t_roll,
                   **{f"grad_norm/{n}": v for n, v in gn_comp.items()},
                   **{f"lr/{gp['name']}": gp["lr"] for gp in optimizer.param_groups if not gp["name"].endswith("_nd")}}
            if step % cfg["logging"]["log_every"] == 0 or step == total_steps:
                eta = (time.time() - t_start) / max(step - step_start, 1) * (total_steps - step)
                log.info("step %d/%d | reward %.4f±%.3f | sampleWER %.3f | zero-std %.2f | kl %.5f | clip %.3f | pg %.4f | "
                         "gnorm %.3f | len %.1f eos %.2f | logp-gap %.4f/%.3f | %.1f seq/s | roll %.1fs | mem %.1f/%.1fG | ETA %s",
                         step, total_steps, row["reward_mean"], row["reward_std"], row["sample_wer"], zero_frac,
                         row["kl"], row["clip_frac"], row["policy_loss"], gn_total, row["gen_len"], row["eos_rate"],
                         row["logp_gap_mean"], row["logp_gap_max"], row["seq_per_s"], t_roll,
                         torch.cuda.max_memory_allocated() / 2**30, torch.cuda.get_device_properties(0).total_memory / 2**30,
                         time.strftime("%H:%M:%S", time.gmtime(eta)))
                write_metrics(row)
            if step % ev["every"] == 0 or step == total_steps:
                do_eval(step)
            if step % cfg["logging"]["save_every"] == 0 or step == total_steps:
                save("latest", with_opt=True)
            if step >= total_steps:
                break
        epoch += 1
    log.info("done. best val WER %.4f at step %d", state["best"], state["best_step"])
    tb.close()


if __name__ == "__main__":
    main()
