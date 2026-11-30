"""Download the benchmark language subsets and cache them locally as 16 kHz mono wav + jsonl manifest.

    uv run --no-project --python .venv/bin/python evaluation/prepare_benchmark.py [--config evaluation/config.yaml] [key=value ...]

The benchmark is chosen with `benchmark.name` (see the `benchmarks:` registry in the config), e.g.
`benchmark.name=ringg_asr_benchmark`. Per-benchmark keys: hf_id, split, data_files (glob with {hf_config}/{split}),
text_column, languages, language_configs, category_columns, keep_extra_columns.

Output: <paths.eval_data>/<benchmark.name>/<language>/{audio/<id>.wav, manifest.jsonl}
Manifest line: {"id","audio_filepath","text","duration","lang","language"}
"""
import argparse
import io
import json
import logging
import os
import sys

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))
from utils import load_config, setup_logging  # noqa: E402

log = logging.getLogger("prepare_benchmark")


def resolve_benchmark(cfg: dict) -> dict:
    """Select the benchmark named by `benchmark.name` from the `benchmarks:` registry.

    Keys set directly under `benchmark:` (e.g. a CLI override `benchmark.languages=[fleurs]`) win over the registry.
    """
    name = cfg["benchmark"]["name"]
    reg = cfg.get("benchmarks", {})
    if name not in reg:
        raise KeyError(f"benchmark.name={name!r} not in `benchmarks:` (choose one of {sorted(reg)})")
    cfg["benchmark"] = {**reg[name], **cfg["benchmark"]}
    return cfg


def decode_audio(raw: bytes, sr: int) -> np.ndarray:
    wav, in_sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if in_sr != sr:
        import torch
        import torchaudio.functional as AF
        wav = AF.resample(torch.from_numpy(wav), in_sr, sr).numpy()
    return np.ascontiguousarray(wav)


def manifest_path(cfg: dict, lang: str) -> str:
    return os.path.join(cfg["paths"]["eval_data"], cfg["benchmark"]["name"], lang, "manifest.jsonl")


def prepare_language(cfg: dict, lang: str, force: bool = False) -> str:
    b, sr = cfg["benchmark"], cfg["audio"]["sample_rate"]
    lc = b["language_configs"][lang]
    man = manifest_path(cfg, lang)
    if os.path.exists(man) and not force:
        log.info("[%s] manifest exists, skipping download: %s", lang, man)
        return man
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    import fnmatch
    import pyarrow as pa
    from huggingface_hub import list_repo_files

    token = os.environ.get("HF_TOKEN")
    pattern = b.get("data_files", "{hf_config}/{split}-*.parquet").format(hf_config=lc["hf_config"], split=b["split"])
    files = sorted(f for f in list_repo_files(b["hf_id"], repo_type="dataset", token=token) if fnmatch.fnmatch(f, pattern))
    if not files:
        raise FileNotFoundError(f"no files matching {pattern!r} in {b['hf_id']}")
    table = pa.concat_tables([pq.read_table(hf_hub_download(b["hf_id"], f, repo_type="dataset", token=token))
                              for f in files])
    cols = table.column_names
    text_col = b.get("text_column", "text")
    log.info("[%s] %s: %d rows, columns %s", lang, files, table.num_rows, cols)
    audio_dir = os.path.join(os.path.dirname(man), "audio")
    os.makedirs(audio_dir, exist_ok=True)
    extra = [c for c in cols if c not in ("audio", text_col, "language", "context", "id", "duration")]
    if not b.get("keep_extra_columns", True):
        extra = [c for c in extra if c in b.get("category_columns", [])]
    rows, total = [], 0.0
    for i, r in enumerate(table.to_pylist()):
        wav = decode_audio(r["audio"]["bytes"], sr)
        out = os.path.join(audio_dir, f"{i:05d}.wav")
        sf.write(out, wav, sr, subtype="PCM_16")
        dur = len(wav) / sr
        total += dur
        rows.append({"id": f"{lang}_{i:05d}", "audio_filepath": out, "text": r[text_col], "duration": round(dur, 3),
                     "lang": lc["code"], "language": r.get("language"),
                     **{c: r[c] for c in extra}})
    tmp = man + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, man)
    d = np.array([r["duration"] for r in rows])
    log.info("[%s] %d samples, %.3f h total | duration min/median/mean/max = %.2f/%.2f/%.2f/%.2f s | <5s: %d, >30s: %d",
             lang, len(rows), total / 3600, d.min(), np.median(d), d.mean(), d.max(), (d < 5).sum(), (d > 30).sum())
    log.info("[%s] wrote %s", lang, man)
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml"))
    ap.add_argument("--force", action="store_true", help="re-download and overwrite the local copy")
    args, overrides = ap.parse_known_args()
    cfg = resolve_benchmark(load_config(args.config, overrides))
    setup_logging(os.path.join(cfg["paths"]["eval_data"], cfg["benchmark"]["name"], "prepare.log"))
    for lang in cfg["benchmark"]["languages"]:
        prepare_language(cfg, lang, args.force)


if __name__ == "__main__":
    main()
