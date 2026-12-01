"""Evaluate a HuggingFace ASR model on adalat-ai/in22-legal (subset only).

Example:
    python inference/eval_in22_legal.py --model openai/whisper-small --lang hi --num_samples 20
Requires: pip install transformers datasets jiwer soundfile torch
"""
import argparse
import io

import jiwer
import soundfile as sf
from datasets import Audio, load_dataset
from transformers import pipeline

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, help="HF model id or local path")
p.add_argument("--lang", default="hi", choices=["hi", "kn", "ml"])
p.add_argument("--num_samples", type=int, default=20)
p.add_argument("--device", default="cuda:0", help="e.g. cuda:0 or cpu")
args = p.parse_args()

ds = load_dataset("adalat-ai/in22-legal", args.lang, split="test", streaming=True)
ds = ds.cast_column("audio", Audio(decode=False)).take(args.num_samples)

asr = pipeline("automatic-speech-recognition", model=args.model, device=args.device)

refs, hyps = [], []
for ex in ds:
    audio, sr = sf.read(io.BytesIO(ex["audio"]["bytes"]), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    hyps.append(asr({"raw": audio, "sampling_rate": sr})["text"].strip())
    refs.append(ex["transcription"].strip())

for i in range(min(5, len(refs))):
    print(f"[{i}] REF: {refs[i]}\n    HYP: {hyps[i]}\n")

print(f"WER over {len(refs)} samples: {jiwer.wer(refs, hyps):.4f}")
