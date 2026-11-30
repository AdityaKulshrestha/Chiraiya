"""Check that an exported HF folder reproduces the original training model's transcripts.

    python utils/verify_hf_export.py --hf hf_export/chiraiya-hi --checkpoint <run_dir>/best \
        --manifest <eval manifest.jsonl> [--n 8] [--device cpu|cuda] [--set key=value ...]

The manifest is a jsonl whose rows have an audio path (``audio_filepath``/``audio``/``path``) and ``text``.
Exits non-zero if more than ``--max-mismatch`` of the transcripts differ.
"""
import argparse
import json
import os
import sys

import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from export_to_hf import build_training_model  # noqa: E402


def read_rows(manifest, n):
    base = os.path.dirname(manifest)
    rows = []
    for line in open(manifest):
        r = json.loads(line)
        p = next((r[k] for k in ("audio_filepath", "audio", "path", "audio_path") if k in r), None)
        if isinstance(p, dict):
            p = p.get("path")
        if p and not os.path.isabs(p):
            p = os.path.join(base, p)
        rows.append((p, r.get("text", "")))
        if len(rows) >= n:
            break
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--max-mismatch", type=float, default=0.15)
    args = ap.parse_args()

    from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer

    ckpt = os.path.abspath(args.checkpoint)
    config = args.config or os.path.join(os.path.dirname(ckpt), "config_resolved.yaml")
    ref_model, mcfg, _ = build_training_model(ckpt, config, dict(kv.split("=", 1) for kv in args.set))
    ref_model = ref_model.to(args.device)

    hf = AutoModel.from_pretrained(args.hf, trust_remote_code=True).to(args.device).eval()
    fe = AutoFeatureExtractor.from_pretrained(args.hf, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(args.hf, trust_remote_code=True)

    mismatches = 0
    rows = read_rows(args.manifest, args.n)
    for path, ref_text in rows:
        wav, sr = sf.read(path, dtype="float32")
        batch = fe([wav], sampling_rate=sr, return_tensors="pt").to(args.device)
        want = ref_model.transcribe(batch["input_values"], batch["attention_mask"].sum(-1))[0]
        got = tok.batch_decode(hf.generate(**batch), skip_special_tokens=True)[0].strip()
        ok = want == got
        mismatches += not ok
        print(f"{'OK ' if ok else 'DIFF'} | train: {want}\n     | hf   : {got}\n     | ref  : {ref_text}")
    rate = mismatches / max(len(rows), 1)
    print(f"mismatched {mismatches}/{len(rows)} ({rate:.0%})")
    sys.exit(1 if rate > args.max_mismatch else 0)


if __name__ == "__main__":
    main()
