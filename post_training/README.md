# Post-training (GRPO)

Reinforcement-learning stage on top of an SFT checkpoint: Group Relative Policy Optimisation with
**reward = −WER**. For the project overview see the [top-level README](../README.md).

## Run

1. **Data:** prepare Kathbath with `data_preparation/config.kathbath.yaml` -> `processed_kathbath/{train,val}.jsonl`.
2. **Setup:** `cp post_training/config.sample.yaml post_training/config.yaml`, then set `paths.*` and `init.checkpoint`
   (the SFT run's `best` directory). The model architecture is read from that run's `config_resolved.yaml`.
   Dependencies are the training ones (`uv pip install -r post_training/requirements.txt`).
3. **Launch:** `post_training/launch.sh [key=value ...]`, for example:
   ```bash
   ./post_training/launch.sh run_name=exp2 grpo.max_steps=500
   ./post_training/launch.sh grpo.trainable=all
   ./post_training/launch.sh grpo.max_steps=null grpo.epochs=1     # one epoch over the whole train manifest
   ./post_training/launch.sh logging.resume=auto                   # resume <output_dir>/<run_name>/latest
   ```
4. **Evaluate:** `./evaluation/run_eval.sh checkpoint.run_name=<grpo run_name>`.

Files: `grpo.py` (trainer), `rewards.py`, `config.sample.yaml`, `launch.sh`.

## Algorithm

Per optimizer step, `prompts_per_micro × grad_accum` clips, each with `group_size` (G = 8) sampled completions:

1. **Rollout:** pure temperature / top-p sampling, no repetition guards.
2. **Reward:** −WER of each completion (see below).
3. **Advantage:** group-normalised `(r − mean) / (std + ε)`. Groups with zero std get A = 0 and are counted
   (`zero-std` in the logs).
4. **Update:** PPO-style clipped policy gradient (`clip_eps`, `num_iterations`, `loss_type: token_mean|sequence`) plus a
   k3 KL penalty (`beta`) to a frozen reference.

The **reference policy is the SFT checkpoint** (a snapshot of the trained tensors is swapped in for the reference pass;
it is not "LoRA disabled"). `beta: 0` turns the KL term off and skips the reference pass.

## Reward (`rewards.py`)

`reward = max(−(WER + cer_weight · CER), clip_min)` on text normalised exactly as in the evaluation stage. It is
negative because GRPO maximises reward while WER is an error to minimise. WER is clipped at 1 by default
(`clip_min: -1`) so repetition loops do not dominate. Optional: `cer_weight`, `empty_penalty`, `no_eos_penalty`.
Keep `reward.normalize` identical to `normalize` in `evaluation/config.yaml`.

## Configuration (`config.yaml`)

| Section | Keys |
|---------|------|
| `init` | `checkpoint` (SFT `best` dir; also the reference), `model_config` (null -> `<checkpoint>/../config_resolved.yaml`) |
| `audio` | `min/max_duration_s` (default 3-30 s) |
| `grpo` | `trainable`, `group_size`, `prompts_per_micro`, `grad_accum`, `max_steps` / `epochs`, `num_iterations`, `temperature`, `top_p`, `max_new_tokens`, `clip_eps`, `beta`, `loss_type`, `lora_dropout`, precision |
| `optim` | `lr_lora`, `lr_projector`, `lr_encoder`, weight decay, warmup, scheduler, grad clip |
| `reward` | `cer_weight`, `clip_min`, `empty_penalty`, `no_eos_penalty`, `normalize` |
| `eval` | `every`, `max_samples`, `batch_size`, repetition guards (greedy decoding, like `evaluation/`) |
| `logging` | `log_every`, `save_every`, `resume` |

**Trainable parts:** `grpo.trainable: [lora]` (default, LLM LoRA only), any of `lora | projector | encoder`, or `all`.
Learning rates are per component in `optim.lr_{lora,projector,encoder}`.

Defaults: 16 clips x 8 completions = 128 sequences per step. Memory peaks at about 7 GB with `[lora]` and 16 GB with
`all` on an H100; lower `prompts_per_micro` if you run out.

## Outputs

| Path | Content |
|------|---------|
| `<output_dir>/<run_name>/{best,latest}` | checkpoints in the SFT format (`encoder.pt`, `projector.pt`, `lora.pt`, `trainer_state.pt`); `best` is chosen by val WER |
| `<output_dir>/<run_name>/config_resolved.yaml` | config for evaluation |
| `<log_dir>/<run_name>/` | `train.log`, `metrics.jsonl`, TensorBoard events |

Logged per step: reward mean/std, sample WER, zero-std group fraction, KL, clip fraction, policy loss, grad norms,
generation length, EOS rate, throughput, memory, and `logp_gap` (rollout vs teacher-forced log-prob). Validation
(greedy, with the evaluation repetition guards) runs every `eval.every` steps on the first `eval.max_samples` val clips.
