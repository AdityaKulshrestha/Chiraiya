# Chiraiya – Tiny Hindi ASR

A small ASR model trained on a subset of [ai4bharat/IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) (Hindi).

## Pipeline

| Stage            | Folder             | Entry point                         | Details |
|------------------|--------------------|-------------------------------------|---------|
| Data preparation | `data_preparation/`| `prepare_data.py --config <yaml>`   | [Setup](#setup), [Output](#output) |
| Training (SFT)   | `training/`        | `training/launch.sh`                | [Training](#training) |
| Post-training    | `post_training/`   | `post_training/launch.sh`           | [Post-training (GRPO)](#post-training-grpo) |
| Evaluation       | `evaluation/`      | `evaluation/run_eval.sh`            | [Evaluation](#evaluation) |

Reproduce end to end: set up the environment and configs ([Setup](#setup)) -> prepare IndicVoices -> SFT ->
prepare Kathbath -> GRPO from the SFT checkpoint -> evaluate both checkpoints.

## Layout

```
Chiraiya/
├── data_preparation/
│   ├── config.sample.yaml # all data settings (paths, filters, subset size); copy to config.yaml
│   ├── config.kathbath.sample.yaml  # Kathbath (read speech) for post-training; copy to config.kathbath.yaml
│   ├── prepare_data.py    # stream, filter, save raw + processed data
│   └── requirements.txt
├── training/
│   ├── config.sample.yaml  model.py  dataset.py  utils.py  train.py
│   ├── convert_conformer.py  launch.sh  requirements.txt
├── evaluation/            # config.sample.yaml prepare_benchmark.py evaluate.py normalize.py run_eval.sh
└── post_training/         # config.sample.yaml grpo.py rewards.py launch.sh requirements.txt
```

## Setup

1. **Python environment** using [uv](https://docs.astral.sh/uv/)
   (install: `curl -LsSf https://astral.sh/uv/install.sh | sh`)
   ```bash
   uv venv .venv
   uv pip install -r data_preparation/requirements.txt
   ```

2. **Hugging Face access.** IndicVoices is gated.
   - Open the dataset page and accept its terms.
   - Create a read token at https://huggingface.co/settings/tokens.
   - Export it (never commit it):
     ```bash
     export HF_TOKEN=<your_token>
     ```

3. **Local configs and storage.** The repo ships `config.sample.yaml` files (placeholder paths,
   default hyperparameters). Copy each to `config.yaml` (git-ignored) and set the `paths` to a
   writable location with enough space (replace `/path/to/workspace`):
   ```bash
   for d in data_preparation training evaluation; do cp $d/config.sample.yaml $d/config.yaml; done
   export CHIRAIYA_ROOT=/path/to/workspace   # used by the launch scripts; defaults to ./workspace
   ```

4. **Review the config** (`data_preparation/config.yaml`):

   | Key | Meaning | Default |
   |-----|---------|---------|
   | `dataset.max_samples` | Number of clips to keep | 2000 |
   | `dataset.max_scan` | Max streamed examples to inspect | 20000 |
   | `filters.min_duration` / `max_duration` | Clip length (s) | 5 / 30 |
   | `filters.min_snr` | Min estimated SNR (dB); `null` disables | 15 |
   | `filters.min_avg_words_per_sec` / `max_...` | Words per second bounds | 0.5 / 5 |
   | `filters.min_words` | Min words per clip | 3 |
   | `audio.sample_rate` | Output sample rate | 16000 |
   | `split.val_fraction` / `seed` | Validation split | 0.05 / 42 |

   The dataset has no SNR field, so SNR is estimated from the audio
   (P95 − P10 of frame energy, in dB). Treat it as a rough filter.

5. **Run data preparation**
   ```bash
   uv run --no-project --python .venv/bin/python data_preparation/prepare_data.py
   # or with another config
   uv run --no-project --python .venv/bin/python data_preparation/prepare_data.py --config path/to/config.yaml
   ```
   Clips are streamed, so the full dataset is not downloaded. The run prints
   kept/rejected counts per filter.

6. **Kathbath (read speech, for post-training).** The same script is dataset-agnostic via config
   (`dataset.splits`, `audio_column`/`text_column`/`duration_column`, `save_raw`, `text.allowed_regex`, `filters.dedupe`):
   ```bash
   cp data_preparation/config.kathbath.sample.yaml data_preparation/config.kathbath.yaml   # set paths (git-ignored)
   .venv/bin/python data_preparation/prepare_data.py --config data_preparation/config.kathbath.yaml
   ```
   Uses the dataset's own `train` / `valid` splits for `train.jsonl` / `val.jsonl` (no random split) and processes
   all clips. Clean-data filters: 3-30 s, estimated SNR ≥ 15 dB, words/s bounds, ≥ 3 words, NFC + whitespace
   collapse, zero-width chars stripped, tags/brackets rejected, text restricted to Devanagari + digits + basic
   punctuation, de-duplication of identical (speaker, text, duration). Manifests also carry `speaker_id`.

## Output

Under `paths.raw_dir` and `paths.processed_dir`:

```
raw/
├── audio/000000.wav ...      # original bytes, untouched
└── raw_metadata.jsonl        # manifest + raw_audio path
processed/
├── audio/000000.wav ...      # 16 kHz mono
├── train.jsonl
└── val.jsonl
```

Each manifest line (JSONL) is:

```json
{"audio_filepath": "/path/to/workspace/processed/audio/000123.wav", "text": "...",
 "duration": 6.99, "lang": "hi", "snr": 46.82, "num_words": 8}
```

The training stage should read `processed/train.jsonl` and `processed/val.jsonl`.

## Training

Model: **Conformer encoder** (IndicConformer-600M, 24 layers, d=1024, 12.5 Hz frames) → **downsample (frame
stacking, k) + 2-layer MLP projector** → **Nandi-Mini-150M-Instruct** LLM with **LoRA** (LLM only). Encoder,
projector and LoRA are trained together (`training/model.py`: `ConformerEncoder`, `AudioProjector`,
`NandiDecoder`, `ASRModel`). Sequence = `[audio embeds] + [prompt] + [transcript + EOS]`, loss on transcript only.
Encoder weights are read from the NeMo checkpoint `ai4bharat/IndicConformer` (`IndicConformer.nemo`, a tar with a
plain PyTorch state dict; no NeMo toolkit needed). BatchNorm is folded into the depthwise convs.

1. **Install deps** (into the existing venv):
   ```bash
   uv pip install --python .venv/bin/python -r training/requirements.txt
   ```
2. **HF token** (the checkpoints may be gated): `export HF_TOKEN=...` (read from env only, never stored).
3. **Train**: `CUDA_VISIBLE_DEVICES=0 ./training/launch.sh` (extra args are config overrides, e.g.
   `./training/launch.sh train.epochs=5 run_name=exp2`). Tiny smoke run: `./training/launch.sh --smoke`.
4. **Outputs** (all under `$CHIRAIYA_ROOT`, i.e. the `paths` in your `training/config.yaml`):
   - `checkpoints/<run_name>/latest` (resumable), `checkpoints/<run_name>/best` (best val WER/CER; no optimizer)
   - `logs/<run_name>/train.log`, `metrics.jsonl`, TensorBoard events (`tensorboard --logdir .../logs`)
   - `cache/` (converted encoder weights), `hf_cache/` (HF downloads)
5. **Resume**: `train.resume=auto` (or a checkpoint dir path).
6. **Smoke run** (20 steps, 16 val clips): `./training/launch.sh --smoke`; resume check:
   `./training/launch.sh --smoke train.resume=auto train.max_steps=26`. Delete `checkpoints/smoke` and `logs/smoke` afterwards.


Config (`training/config.yaml`) keys: `paths` (manifests, output/log dirs, HF home), `audio`, `encoder`
(source + architecture), `decoder` (repo, `lora.{r,alpha,dropout,target_modules}`), `projector`
(`downsample: stack|conv`, `k`, `hidden`), `prompt.{text,add_bos}`, `freeze`, `optim` (per-component LRs
`lr_encoder/lr_projector/lr_lora`, weight decay, warmup, scheduler, grad clip), `train` (epochs/max_steps,
batch size, grad accumulation, precision, gradient checkpointing, log/eval/save intervals, resume),
`eval` (batch size, max_samples, max_new_tokens, `repetition_penalty`, `no_repeat_ngram_size`). Note the encoder runs at 12.5 Hz, so the default `k=2` gives ~6 LLM
audio steps per second.

v2 (larger data, `processed_v2/`) additions: `prompt.add_bos: true` puts the tokenizer BOS (`<|im_start|>`) before the
audio (`[BOS][audio][prompt][transcript+EOS]`; absent/false for old runs, and the evaluation reads it from the run's
`config_resolved.yaml`); `freeze.encoder_warmup_steps` (encoder gets no updates for the first N steps so the projector/LoRA
align first); `eval.repetition_penalty` / `eval.no_repeat_ngram_size` curb greedy repetition loops (1.0 / 0 = off);
`train.best_metric: cer` (smoother than WER while WER > 1). `training/config.sample.yaml` mirrors `config.yaml`
with placeholder paths.

## Post-training (GRPO)

Reinforcement-learning stage on top of the SFT checkpoint (`post_training/`): Group Relative Policy Optimisation
with **reward = −WER**.

1. **Data:** prepare Kathbath (Data preparation, step 6) → `processed_kathbath/{train,val}.jsonl`.
2. **Setup:** `cp post_training/config.sample.yaml post_training/config.yaml`, set `paths.*` and
   `init.checkpoint` (the SFT run's `best` dir; the model architecture is read from that run's `config_resolved.yaml`).
   Deps are the training ones (`uv pip install -r post_training/requirements.txt`).
3. **Launch:** `post_training/launch.sh [key=value ...]` (e.g. `grpo.trainable=all`, `run_name=exp2`, `grpo.max_steps=500`).
   Resume with `logging.resume=auto`.
4. **Algorithm:** per step, `prompts_per_micro × grad_accum` clips × `group_size` (G=8) completions are sampled
   (pure temperature / top-p sampling, no repetition guards), scored, advantages are group-normalised
   `(r − mean)/(std + ε)` (groups with zero std get A=0 and are counted), then a PPO-style clipped policy-gradient
   update (`clip_eps`, `num_iterations`, `loss_type: token_mean|sequence`) plus a k3 KL penalty (`beta`) to a frozen
   **reference = the SFT checkpoint** (a snapshot of the trained tensors is swapped in for the reference pass; it is not
   "LoRA disabled").
5. **Reward** (`rewards.py`): `reward = max(−(WER + cer_weight·CER), clip_min)` on text normalised exactly as in
   the evaluation stage. It is *negative* WER because GRPO maximises reward while WER is an error to minimise.
   WER is clipped at 1 by default (`clip_min: -1`) so repetition loops don't dominate; optional `cer_weight`,
   `empty_penalty`, `no_eos_penalty`.
6. **Trainable parts:** `grpo.trainable: [lora]` (default; LLM LoRA only), any of `lora | projector | encoder`, or
   `all`. Per-component LRs in `optim.lr_{lora,projector,encoder}`.
7. **Outputs:** `<output_dir>/<run_name>/{best,latest}` in the SFT format (`encoder.pt`, `projector.pt`, `lora.pt`,
   `trainer_state.pt`) + `config_resolved.yaml`; logs in `<log_dir>/<run_name>/` (`train.log`, `metrics.jsonl`,
   TensorBoard). Logged per step: reward mean/std, sample WER, zero-std group fraction, KL, clip fraction, policy loss,
   grad norms, generation length, EOS rate, throughput, memory, and `logp_gap` (rollout vs teacher-forced log-prob).
   Validation (greedy, with the eval repetition guards) runs every `eval.every` steps on `eval.max_samples` val clips;
   `best` is chosen by val WER.
8. **Evaluate the result:** `./evaluation/run_eval.sh checkpoint.run_name=<grpo run_name>`.

## Evaluation

Two benchmarks are available; pick one with `benchmark.name` (default `contextual_asr_benchmark`):

| `benchmark.name` | Dataset | Content |
|------------------|---------|---------|
| `contextual_asr_benchmark` | [sarvamai/contextual_asr_benchmark](https://huggingface.co/datasets/sarvamai/contextual_asr_benchmark) | voice-bot replies, 611 clips |
| `ringg_asr_benchmark` | [RinggAI/ASR-Benchmarking-Dataset](https://huggingface.co/datasets/RinggAI/ASR-Benchmarking-Dataset) | Hindi, 10k clips / 15.5 h in six parts (`indictts`, `fleurs`, `commonvoice`, `kathbath`, `kathbath_noisy`, `mucs`), scored per part against `original_reference` |

```bash
./evaluation/run_eval.sh benchmark.name=ringg_asr_benchmark checkpoint.run_name=<run>
./evaluation/run_eval.sh benchmark.name=ringg_asr_benchmark benchmark.languages=[fleurs,mucs]   # subset of parts
```
Note: the Ringg references keep English words in Latin script (e.g. "Box office"), and our normalisation does not
transliterate them, so such words count as errors.

`contextual_asr_benchmark` is a set of synthetic voice-bot replies (Hindi `hi-IN`, test split: 611 clips, 0.33 h,
median 1.1 s, so mostly *shorter* than the 5-30 s training range). Only the audio is used (the dataset's `context`
column is ignored: the model is plain ASR and was never trained with context). Text is normalised (NFC,
punctuation/danda removed, Devanagari digits -> ASCII, latin lowercased; see `evaluation/normalize.py`) for both
reference and hypothesis.

1. **Deps** (same venv): `uv pip install --python .venv/bin/python -r evaluation/requirements.txt`
2. **Prepare benchmark** (downloads once to `<paths.eval_data>/<benchmark>/<language>/`
   as 16 kHz wav + `manifest.jsonl`; `evaluate.py` also does this automatically if missing):
   `./evaluation/run_eval.sh --prepare-only`
3. **Evaluate** (GPU; `CUDA_VISIBLE_DEVICES` defaults to 0; args are `key=value` overrides of `evaluation/config.yaml`):
   ```bash
   ./evaluation/run_eval.sh                                   # best checkpoint of checkpoint.run_name
   ./evaluation/run_eval.sh checkpoint.run_name=exp2 checkpoint.which=latest max_samples=50
   ```
   `checkpoint.which=none` uses an untrained model (pipeline smoke test only).
4. **Config keys** (`evaluation/config.yaml`): `checkpoint` (`run_name`, `which` best|latest|none, `root`, `path`,
   `model_config`), `benchmark.name` (selects an entry of `benchmarks:`; each entry has `hf_id`, `split`, `data_files`, `text_column`,
   `languages`, `language_configs` mapping a name to its HF config, `category_columns`), `max_samples`, `batch_size`, `max_new_tokens`,
   `audio` (`min/max_duration_s`, `long_policy` chunk|truncate|none, `short_policy` none|pad; the number of clips
   affected is reported), `normalize`, `duration_buckets_s`, `paths`. Add a language by adding an entry to
   `language_configs` and listing it in `benchmark.languages`.
5. **Outputs**: `<paths.output_dir>/<run_name>/<benchmark>/<language>_<which>/`
   with `predictions.jsonl` (id, reference, hypothesis, normalised text, per-sample WER/CER) and `metrics.json`
   (corpus WER/CER, duration-bucket breakdown, audio-policy counts, RTF); plus `eval_<which>.log` and
   `summary_<which>.json` one level up.

## Troubleshooting

- **401/403 from Hugging Face:** the token is missing or the dataset terms are not accepted.
- **Too few clips kept:** raise `dataset.max_scan` or relax the filters.
- **Permission denied on storage:** change `paths` in the config.
