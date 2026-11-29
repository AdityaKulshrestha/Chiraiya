"""Stream IndicVoices (Hindi), filter by config, save raw + processed data.

Raw: original audio as returned by HF -> <raw_dir>/audio/*.flac-ish wav + raw_metadata.jsonl
Processed: 16k mono wav -> <processed_dir>/audio/*.wav + train.jsonl / val.jsonl
Manifest line: {"audio_filepath","text","duration","lang","snr","num_words"}
"""
import argparse
import io
import json
import os
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from datasets import Audio, load_dataset
from scipy.signal import resample_poly
from math import gcd


def get_text(ex):
    return (ex.get("text") or ex.get("normalized") or ex.get("verbatim") or "").strip()


def estimate_snr(y, sr, frame=0.025):
    """Dataset has no SNR field: crude estimate = P95 - P10 of frame energy (dB)."""
    n = int(sr * frame)
    if len(y) < 2 * n:
        return 0.0
    fr = y[: len(y) // n * n].reshape(-1, n)
    db = 10 * np.log10((fr ** 2).mean(axis=1) + 1e-10)
    return float(np.percentile(db, 95) - np.percentile(db, 10))


def passes(ex, text, dur, f):
    if not (f["min_duration"] <= dur <= f["max_duration"]):
        return "duration"
    n = len(text.split())
    if n < f["min_words"]:
        return "words"
    wps = n / dur
    if not (f["min_avg_words_per_sec"] <= wps <= f["max_avg_words_per_sec"]):
        return "wps"
    return None


def resample(y, sr, target):
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != target:
        g = gcd(sr, target)
        y = resample_poly(y, target // g, sr // g)
    return y.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    cfg = yaml.safe_load(open(ap.parse_args().config))
    d, p, f, a, s = cfg["dataset"], cfg["paths"], cfg["filters"], cfg["audio"], cfg["split"]

    raw, proc = Path(p["raw_dir"]), Path(p["processed_dir"])
    for x in (raw / "audio", proc / "audio"):
        x.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(d["name"], d["config"], split=d["split"], streaming=True,
                      token=os.environ.get(d["hf_token_env"]), cache_dir=p["hf_cache_dir"])
    ds = ds.cast_column("audio_filepath", Audio(decode=False)) if "audio_filepath" in (ds.features or {}) else ds
    audio_key = "audio_filepath" if "audio_filepath" in (ds.features or {}) else "audio"

    records, rejected, scanned = [], {}, 0
    with open(raw / "raw_metadata.jsonl", "w") as rawf:
        for ex in ds:
            scanned += 1
            if scanned > d["max_scan"] or len(records) >= d["max_samples"]:
                break
            text = get_text(ex)
            dur = float(ex.get("duration") or 0)
            reason = passes(ex, text, dur, f) if text and dur else "empty"
            if reason:
                rejected[reason] = rejected.get(reason, 0) + 1
                continue
            blob = ex[audio_key]
            data = blob["bytes"] if blob.get("bytes") else open(blob["path"], "rb").read()
            y, sr = sf.read(io.BytesIO(data), dtype="float32")
            y = resample(y, sr, a["sample_rate"])
            snr = estimate_snr(y, a["sample_rate"])
            if f.get("min_snr") is not None and snr < f["min_snr"]:
                rejected["snr"] = rejected.get("snr", 0) + 1
                continue
            idx = f"{len(records):06d}"
            raw_path = raw / "audio" / f"{idx}.wav"
            raw_path.write_bytes(data)  # untouched original bytes
            out = proc / "audio" / f"{idx}.wav"
            sf.write(out, y, a["sample_rate"])
            rec = {"audio_filepath": str(out), "text": text, "duration": round(len(y) / a["sample_rate"], 3),
                   "lang": ex.get("lang", d["config"]), "snr": round(snr, 2), "num_words": len(text.split())}
            rawf.write(json.dumps({**rec, "raw_audio": str(raw_path)}, ensure_ascii=False) + "\n")
            records.append(rec)
            if len(records) % 100 == 0:
                print(f"kept {len(records)} / scanned {scanned}", flush=True)

    random.Random(s["seed"]).shuffle(records)
    nval = max(1, int(len(records) * s["val_fraction"])) if records else 0
    for name, rows in (("val", records[:nval]), ("train", records[nval:])):
        with open(proc / f"{name}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    hours = sum(r["duration"] for r in records) / 3600
    print(f"scanned={scanned} kept={len(records)} ({hours:.2f} h) rejected={rejected}")
    print(f"train={len(records) - nval} val={nval} -> {proc}")


if __name__ == "__main__":
    main()
