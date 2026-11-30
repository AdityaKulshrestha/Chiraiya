"""Reward for GRPO: negative WER (optionally blended with negative CER) on normalised text.

Why NEGATIVE WER: GRPO *maximises* reward, while WER is an error to *minimise*. reward = -WER is 0 for a perfect
transcript and decreases with every error, so higher is better.

    err    = WER + cer_weight * CER                       (per sample, normalised ref/hyp)
    reward = max(-err, clip_min)                           (default clip_min=-1: WER is clipped at 1.0 so runaway
                                                            repetition loops don't dominate the group statistics)
             - empty_penalty    if the normalised hypothesis is empty
             - no_eos_penalty   if generation hit max_new_tokens without EOS (truncated)

Normalisation is the evaluation stage's (`evaluation/normalize.py`), configured by `reward.normalize`
(keep it identical to `normalize` in evaluation/config.yaml).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evaluation"))
from normalize import normalize, sample_errors  # noqa: E402


def sample_reward(ref: str, hyp: str, has_eos: bool, rcfg: dict):
    """-> (reward, wer, cer) for one sample."""
    nref, nhyp = normalize(ref, rcfg.get("normalize")), normalize(hyp, rcfg.get("normalize"))
    we, wn, ce, cn = sample_errors(nref, nhyp)
    wer, cer = we / max(wn, 1), ce / max(cn, 1)
    err = wer + float(rcfg.get("cer_weight", 0.0)) * cer
    r = max(-err, float(rcfg.get("clip_min", -1.0)))
    if not nhyp:
        r -= float(rcfg.get("empty_penalty", 0.0))
    if not has_eos:
        r -= float(rcfg.get("no_eos_penalty", 0.0))
    return r, wer, cer


def compute_rewards(refs, hyps, has_eos, rcfg: dict):
    """Lists in, lists out: (rewards, wers, cers)."""
    out = [sample_reward(r, h, e, rcfg) for r, h, e in zip(refs, hyps, has_eos)]
    return [o[0] for o in out], [o[1] for o in out], [o[2] for o in out]
