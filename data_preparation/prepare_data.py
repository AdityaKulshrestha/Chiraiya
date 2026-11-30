"""Stream a HF speech dataset (IndicVoices / Kathbath Hindi), filter by config, save raw + processed data.

Single `dataset.split` -> random train/val split (`split.val_fraction`); or `dataset.splits: {train: .., val: ..}`
-> each HF split is processed to its own manifest (e.g. Kathbath train/valid). Optional keys (see config samples):
dataset.{audio_column,text_column,duration_column,speaker_column,max_samples_val}, paths, text.allowed_regex,
text.strip_chars, filters.dedupe, save_raw.

Raw: original audio as returned by HF -> <raw_dir>/audio/*.flac-ish wav + raw_metadata.jsonl
Processed: 16k mono wav -> <processed_dir>/audio/*.wav + train.jsonl / val.jsonl
Manifest line: {"audio_filepath","text","duration","lang","snr","num_words"}
"""
import argparse
import io
import json
import os
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from datasets import Audio, load_dataset
from scipy.signal import resample_poly
from math import gcd


def get_text(ex, t, col=None):
    text = ex.get(col) if col else (ex.get("text") or ex.get("normalized") or ex.get("verbatim"))
    text = text or ""
    if t.get("strip_chars"):  # zero-width junk etc.
        text = re.sub("[" + t["strip_chars"] + "]", "", text)
    if t.get("nfc", True):
        text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())  # collapse whitespace


def estimate_snr(y, sr, frame=0.025):
    """Dataset has no SNR field: crude estimate = P95 - P10 of frame energy (dB)."""
    n = int(sr * frame)
    if len(y) < 2 * n:
        return 0.0
    fr = y[: len(y) // n * n].reshape(-1, n)
    db = 10 * np.log10((fr ** 2).mean(axis=1) + 1e-10)
    return float(np.percentile(db, 95) - np.percentile(db, 10))


def passes(ex, text, dur, f, t):
    if t.get("reject_regex") and re.search(t["reject_regex"], text):
        return "tags"  # e.g. <unintelligible>: would be learned as literal target tokens
    if t.get("allowed_regex") and not re.fullmatch(t["allowed_regex"], text):
        return "charset"  # characters outside Devanagari/digits/basic punctuation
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


def process_split(d, p, f, a, t, s, hf_split, out_name, max_samples, raw, proc, prefix, rawf, outf):
    """Stream one HF split; returns (records, rejected, scanned). Manifest lines are written as they are kept."""
    ds = load_dataset(d["name"], d["config"], split=hf_split, streaming=True,
                      token=os.environ.get(d["hf_token_env"]), cache_dir=p["hf_cache_dir"])
    if d.get("shuffle_buffer"):  # streaming order follows the shards; shuffle for speaker/scenario diversity
        ds = ds.shuffle(seed=s["seed"], buffer_size=d["shuffle_buffer"])
    feats = ds.features or {}
    audio_key = d.get("audio_column") or ("audio_filepath" if "audio_filepath" in feats else "audio")
    if audio_key in feats:
        ds = ds.cast_column(audio_key, Audio(decode=False))
    dur_key, spk_key = d.get("duration_column", "duration"), d.get("speaker_column")
    save_raw, seen = cfg_save_raw(d), set()
    records, rejected, scanned, t0 = [], {}, 0, time.time()
    for ex in ds:
        scanned += 1
        if scanned > d["max_scan"] or (max_samples and len(records) >= max_samples):
            break
        text = get_text(ex, t, d.get("text_column"))
        dur = float(ex.get(dur_key) or 0)
        reason = passes(ex, text, dur, f, t) if text and dur else "empty"
        if not reason and f.get("dedupe") and spk_key:
            key = (ex.get(spk_key), text, round(dur, 2))
            if key in seen:
                reason = "duplicate"
            seen.add(key)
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
        idx = f"{prefix}{len(records):06d}"
        out = proc / "audio" / f"{idx}.wav"
        sf.write(out, y, a["sample_rate"])
        rec = {"audio_filepath": str(out), "text": text, "duration": round(len(y) / a["sample_rate"], 3),
               "lang": ex.get("lang", d["config"]), "snr": round(snr, 2), "num_words": len(text.split())}
        if spk_key and ex.get(spk_key) is not None:
            rec["speaker_id"] = ex[spk_key]
        raw_rec = dict(rec)
        if save_raw:
            raw_path = raw / "audio" / f"{idx}.wav"
            raw_path.write_bytes(data)  # untouched original bytes
            raw_rec["raw_audio"] = str(raw_path)
        rawf.write(json.dumps(raw_rec, ensure_ascii=False) + "\n")
        records.append(rec)
        if outf:
            outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if len(records) % 100 == 0:
            el = time.time() - t0
            print(f"[{out_name}] kept {len(records)} / scanned {scanned} ({len(records) / el:.1f} kept/s, "
                  f"{sum(r['duration'] for r in records) / 3600:.1f} h) rejected={rejected}", flush=True)
            if outf:
                outf.flush()
            rawf.flush()
    return records, rejected, scanned


def cfg_save_raw(d):
    return d.get("save_raw", True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    cfg = yaml.safe_load(open(ap.parse_args().config))
    d, p, f, a, s = cfg["dataset"], cfg["paths"], cfg["filters"], cfg["audio"], cfg["split"]
    t = cfg.get("text", {})
    d.setdefault("save_raw", cfg.get("save_raw", True))

    raw, proc = Path(p["raw_dir"]), Path(p["processed_dir"])
    for x in (raw / "audio", proc / "audio"):
        x.mkdir(parents=True, exist_ok=True)

    if d.get("splits"):  # HF splits map directly to train/val manifests
        total = 0
        for name, hf_split in d["splits"].items():
            cap = d.get("max_samples_val", d["max_samples"]) if name == "val" else d["max_samples"]
            with open(raw / f"raw_metadata_{name}.jsonl", "w") as rawf, open(proc / f"{name}.jsonl", "w") as outf:
                recs, rej, scanned = process_split(d, p, f, a, t, s, hf_split, name, cap, raw, proc, f"{name}_",
                                                   rawf, outf)
            total += len(recs)
            print(f"{name}: scanned={scanned} kept={len(recs)} ({sum(r['duration'] for r in recs) / 3600:.2f} h) "
                  f"rejected={rej}")
        print(f"total kept={total} -> {proc}")
        return

    with open(raw / "raw_metadata.jsonl", "w") as rawf:
        records, rejected, scanned = process_split(d, p, f, a, t, s, d["split"], "all", d["max_samples"], raw, proc,
                                                   "", rawf, None)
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
    sys.stdout.flush()
    os._exit(0)  # avoid a harmless but noisy streaming-thread crash at interpreter shutdown
