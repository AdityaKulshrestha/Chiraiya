# Training (SFT)

Supervised fine-tuning of the Hindi ASR model. For the project overview see the [top-level README](../README.md).

## Model

```
audio -> Conformer encoder -> downsample (frame stacking, k) + 2-layer MLP projector -> Nandi-Mini-150M-Instruct (+LoRA)
```

| Component | Source | Trained |
|-----------|--------|---------|
| Encoder | IndicConformer-600M (24 layers, d=1024, 12.5 Hz frames) | yes (after an optional warm-up) |
| Projector | frame stacking (`k`) + MLP | yes |
| LLM | `FrontiersMind/Nandi-Mini-150M-Instruct` | LoRA adapters only; base weights frozen |

- Code: `model.py` (`ConformerEncoder`, `AudioProjector`, `NandiDecoder`, `ASRModel`), `dataset.py`, `utils.py`, `train.py`.
- Sequence: `[BOS][audio embeds][prompt][transcript + EOS]`; the loss is on the transcript only.
- Encoder weights come from the NeMo checkpoint `ai4bharat/IndicConformer` (`IndicConformer.nemo`, a tar with a plain
  PyTorch state dict; the NeMo toolkit is not needed). BatchNorm is folded into the depthwise convs.
  `convert_conformer.py` caches the converted encoder weights.

## Run

```bash
uv pip install --python .venv/bin/python -r training/requirements.txt
export HF_TOKEN=...                                   # only if the model repos are gated; read from env, never stored
cp training/config.sample.yaml training/config.yaml   # set `paths.*`
CUDA_VISIBLE_DEVICES=0 ./training/launch.sh           # extra args are config overrides
./training/launch.sh train.epochs=3 run_name=exp2
./training/launch.sh train.resume=auto                # resume <output_dir>/<run_name>/latest
./training/launch.sh --smoke                          # 20 steps, 16 val clips (delete checkpoints/smoke and logs/smoke afterwards)
```

Overrides are bare `key.sub=value` arguments (values parsed as YAML).

## Outputs

Under the `paths` of `training/config.yaml`:

| Path | Content |
|------|---------|
| `checkpoints/<run_name>/latest` | resumable checkpoint (with optimizer) |
| `checkpoints/<run_name>/best` | best val checkpoint by `train.best_metric` (no optimizer) |
| `checkpoints/<run_name>/config_resolved.yaml` | the exact config of the run (evaluation and GRPO read the architecture from it) |
| `logs/<run_name>/` | `train.log`, `metrics.jsonl`, TensorBoard events |
| `cache/`, `hf_cache/` | converted encoder weights, Hugging Face downloads |

A checkpoint directory contains `encoder.pt`, `projector.pt`, `lora.pt` and `trainer_state.pt`.

## Configuration (`config.yaml`)

| Section | Keys |
|---------|------|
| `paths` | manifests, output/log dirs, HF home |
| `audio` | sample rate, `min/max_duration_s` (clips outside are dropped) |
| `encoder` | source repo/file and architecture |
| `decoder` | repo, `lora.{r,alpha,dropout,target_modules}` |
| `projector` | `downsample: stack\|conv`, `k`, `hidden` |
| `prompt` | `text`, `add_bos` |
| `freeze` | `encoder`, `projector`, `llm_base`, `encoder_warmup_steps` |
| `optim` | per-component LRs `lr_encoder/lr_projector/lr_lora`, weight decay, warmup, scheduler, grad clip |
| `train` | `epochs` / `max_steps`, `batch_size`, `grad_accum`, precision, gradient checkpointing, log/eval/save intervals, `best_metric`, `resume` |
| `eval` | `batch_size`, `max_samples`, `max_new_tokens`, `repetition_penalty`, `no_repeat_ngram_size` |

The encoder runs at 12.5 Hz, so the default `k=2` gives about 6 LLM audio steps per second.
`config.sample.yaml` mirrors `config.yaml` with placeholder paths.

### Options added for larger-data runs

- `prompt.add_bos: true`: the tokenizer BOS (`<|im_start|>`) goes before the audio. It is absent/false for old runs; the
  evaluation reads it from the run's `config_resolved.yaml`.
- `freeze.encoder_warmup_steps`: the encoder gets no updates for the first N steps so the projector and LoRA align first.
- `eval.repetition_penalty` / `eval.no_repeat_ngram_size`: curb greedy repetition loops (1.0 / 0 = off).
- `train.best_metric: cer`: smoother than WER while WER is above 1.

## Next steps

Evaluate the checkpoint with `./evaluation/run_eval.sh checkpoint.run_name=<run_name>`, or continue with
[post-training (GRPO)](../post_training/README.md).
