# Chiraiya – Tiny Hindi ASR

A small ASR model trained on a subset of [ai4bharat/IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) (Hindi).

## Status

| Stage            | Folder             | Status      |
|------------------|--------------------|-------------|
| Data preparation | `data_preparation/`| Ready       |
| Training         | `training/`        | Ready (see Training) |
| Evaluation       | `evaluation/`      | Ready (see Evaluation) |

## Layout

```
Chiraiya/
├── data_preparation/
│   ├── config.sample.yaml # all data settings (paths, filters, subset size); copy to config.yaml
│   ├── prepare_data.py    # stream, filter, save raw + processed data
│   └── requirements.txt
├── training/
│   ├── config.sample.yaml  model.py  dataset.py  utils.py  train.py
│   ├── convert_conformer.py  launch.sh  requirements.txt
└── evaluation/            # config.sample.yaml prepare_benchmark.py evaluate.py normalize.py run_eval.sh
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
   kept/rejected counts per filter. A harmless "Fatal Python error" at exit
   comes from the streaming shutdown and does not affect the output.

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
(`downsample: stack|conv`, `k`, `hidden`), `prompt.text`, `freeze`, `optim` (per-component LRs
`lr_encoder/lr_projector/lr_lora`, weight decay, warmup, scheduler, grad clip), `train` (epochs/max_steps,
batch size, grad accumulation, precision, gradient checkpointing, log/eval/save intervals, resume),
`eval` (batch size, max_new_tokens). Note the encoder runs at 12.5 Hz, so the default `k=2` gives ~6 LLM
audio steps per second.

## Evaluation

Benchmark: [sarvamai/contextual_asr_benchmark](https://huggingface.co/datasets/sarvamai/contextual_asr_benchmark)
(synthetic voice-bot replies; Hindi `hi-IN`, test split: 611 clips, 0.33 h, median 1.1 s, so mostly *shorter*
than the 5-30 s training range). Columns: `audio`, `text`, `language`, `context` (bot persona + conversation
history + the question the bot asked). The main metric is **plain** ASR (audio only, the training prompt).
Passing `context` is an optional, **experimental** flag (`context.enabled=true`, batch size 1): the model was
never trained with context, so expect no gain or a loss. Text is normalised (NFC, punctuation/danda removed,
Devanagari digits -> ASCII, latin lowercased; see `evaluation/normalize.py`) for both reference and hypothesis.

1. **Deps** (same venv): `uv pip install --python .venv/bin/python -r evaluation/requirements.txt`
2. **Prepare benchmark** (downloads once to `<paths.eval_data>/<benchmark>/<language>/`
   as 16 kHz wav + `manifest.jsonl`; `evaluate.py` also does this automatically if missing):
   `./evaluation/run_eval.sh --prepare-only`
3. **Evaluate** (GPU; `CUDA_VISIBLE_DEVICES` defaults to 0; args are `key=value` overrides of `evaluation/config.yaml`):
   ```bash
   ./evaluation/run_eval.sh                                   # best checkpoint of checkpoint.run_name
   ./evaluation/run_eval.sh checkpoint.run_name=exp2 checkpoint.which=latest max_samples=50
   ./evaluation/run_eval.sh context.enabled=true              # experimental
   ```
   `checkpoint.which=none` uses an untrained model (pipeline smoke test only).
4. **Config keys** (`evaluation/config.yaml`): `checkpoint` (`run_name`, `which` best|latest|none, `root`, `path`,
   `model_config`), `benchmark` (`hf_id`, `split`, `languages`, `language_configs` mapping a name to its HF config,
   `category_columns`), `max_samples`, `batch_size`, `max_new_tokens`, `context` (`enabled`, `max_context_tokens`),
   `audio` (`min/max_duration_s`, `long_policy` chunk|truncate|none, `short_policy` none|pad; the number of clips
   affected is reported), `normalize`, `duration_buckets_s`, `paths`. Add a language by adding an entry to
   `language_configs` and listing it in `benchmark.languages`.
5. **Outputs**: `<paths.output_dir>/<run_name>/<benchmark>/<language>_<which>[_ctx]/`
   with `predictions.jsonl` (id, reference, hypothesis, normalised text, per-sample WER/CER) and `metrics.json`
   (corpus WER/CER, duration-bucket breakdown, audio-policy counts, RTF); plus `eval_<which>.log` and
   `summary_<which>.json` one level up.

## Troubleshooting

- **401/403 from Hugging Face:** the token is missing or the dataset terms are not accepted.
- **Too few clips kept:** raise `dataset.max_scan` or relax the filters.
- **Permission denied on storage:** change `paths` in the config.
