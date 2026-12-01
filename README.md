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
│   ├── README.md  config.sample.yaml  model.py  dataset.py  utils.py  train.py
│   ├── convert_conformer.py  launch.sh  requirements.txt
├── evaluation/            # config.sample.yaml prepare_benchmark.py evaluate.py normalize.py run_eval.sh
├── inference/             # eval_in22_legal.py requirements.txt (quick HF-model eval on in22-legal)
├── post_training/         # README.md config.sample.yaml grpo.py rewards.py launch.sh requirements.txt
└── utils/                 # export_to_hf.py push_to_hub.py verify_hf_export.py model_card_template.md hf/ (custom HF model code)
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

Supervised fine-tuning of the ASR model (`training/`):
**Conformer encoder** (IndicConformer-600M) -> **frame-stacking + MLP projector** -> **Nandi-Mini-150M** LLM with **LoRA**.
Encoder, projector and LoRA are trained together; the loss is on the transcript only.

```bash
uv pip install --python .venv/bin/python -r training/requirements.txt
export HF_TOKEN=...                                  # only if the model repos are gated
cp training/config.sample.yaml training/config.yaml  # set `paths.*`
./training/launch.sh [key=value ...]                 # e.g. train.epochs=3 run_name=exp2; train.resume=auto to resume
```

Outputs: `<output_dir>/<run_name>/{best,latest}` (+ `config_resolved.yaml`) and logs in `<log_dir>/<run_name>/`.
For the architecture, config keys, outputs and smoke test, see [`training/README.md`](training/README.md).

## Post-training (GRPO)

Reinforcement learning on top of the SFT checkpoint (`post_training/`): Group Relative Policy Optimisation with
**reward = -WER**, a KL penalty to the frozen SFT reference, trained on Kathbath read speech.

```bash
cp post_training/config.sample.yaml post_training/config.yaml   # set `paths.*` and `init.checkpoint` (SFT `best` dir)
./post_training/launch.sh [key=value ...]                       # e.g. grpo.max_steps=500 run_name=exp2; logging.resume=auto
./evaluation/run_eval.sh checkpoint.run_name=<grpo run_name>
```

Prerequisite: Kathbath prepared with `data_preparation/config.kathbath.yaml` (Setup above). Validation (greedy
decoding) runs every `eval.every` steps and `best` is chosen by val WER.
For the algorithm, reward, trainable parts, config keys and logged metrics, see
[`post_training/README.md`](post_training/README.md).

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

## Quick inference eval (Hugging Face models)

`inference/eval_in22_legal.py` runs any HF ASR model on a small subset of
[adalat-ai/in22-legal](https://huggingface.co/datasets/adalat-ai/in22-legal), prints the first 5 reference/hypothesis
pairs and the WER over the subset.

```bash
uv pip install --python .venv/bin/python -r inference/requirements.txt
uv run --no-project --python .venv/bin/python inference/eval_in22_legal.py \
    --model openai/whisper-small --lang hi --num_samples 20
```

| Arg | Meaning | Default |
|-----|---------|---------|
| `--model` | HF model id or local path (required) | - |
| `--lang` | `hi`, `kn` or `ml` | `hi` |
| `--num_samples` | Number of clips to evaluate | 20 |
| `--device` | `cuda:0`, `cpu`, ... | `cuda:0` |

## Push the model to Hugging Face

`utils/` turns a training checkpoint (`encoder.pt`, `projector.pt`, `lora.pt`) into a standalone HF model: the LoRA
adapters are merged into the LLM, the weights are written as `model.safetensors`, and the custom model, config and
feature-extractor classes (`utils/hf/`) are bundled so users need neither this repo nor `peft`.
Run it from the repo root with the training venv (the Nandi-Mini code is pulled from its own hub repo at load time).

1. **Export** (`--dtype` is `bfloat16` by default, about 1.6 GB; `float32` is about 3 GB):
   ```bash
   python utils/export_to_hf.py --checkpoint <output_dir>/<run_name>/best --out hf_export/chiraiya-hi \
       --repo-id <user>/chiraiya
   ```
   The training config is read from `<output_dir>/<run_name>/config_resolved.yaml` (`--config` to override). If the
   encoder paths in it do not exist on this machine, override them with
   `--set encoder.converted_weights=<path> encoder.nemo_extract_dir=<path>`.
2. **Verify** that the export reproduces the training model's transcripts (exits non-zero on mismatches):
   ```bash
   python utils/verify_hf_export.py --hf hf_export/chiraiya-hi --checkpoint <output_dir>/<run_name>/best \
       --manifest <benchmark>/manifest.jsonl --n 8
   ```
3. **Push** with a write token (keep it in the environment, never in files):
   ```bash
   export HF_TOKEN=...
   python utils/push_to_hub.py --folder hf_export/chiraiya-hi --repo-id <user>/chiraiya [--private]
   ```
4. **Use** (also in the generated model card):
   ```python
   from transformers import AutoModel, AutoFeatureExtractor, AutoTokenizer
   repo = "<user>/chiraiya"
   model = AutoModel.from_pretrained(repo, trust_remote_code=True).eval().cuda()
   fe = AutoFeatureExtractor.from_pretrained(repo, trust_remote_code=True)
   tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
   batch = fe([wav], sampling_rate=sr, return_tensors="pt").to("cuda")      # wav: 1-D float array
   print(tok.batch_decode(model.generate(**batch), skip_special_tokens=True)[0])
   ```

A GRPO checkpoint exports the same way: point `--checkpoint` at its `best` directory. Add your scores to the generated
`README.md` model card before pushing.

## Troubleshooting

- **401/403 from Hugging Face:** the token is missing or the dataset terms are not accepted.
- **Too few clips kept:** raise `dataset.max_scan` or relax the filters.
- **Permission denied on storage:** change `paths` in the config.
