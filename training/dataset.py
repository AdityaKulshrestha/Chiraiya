"""JSONL manifest dataset + collate for ASR training."""
import json
import logging

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

log = logging.getLogger(__name__)


class ASRDataset(Dataset):
    """Each manifest line: {"audio_filepath","text","duration",...}. Returns waveform + tokenised transcript."""

    def __init__(self, manifest: str, tokenizer, eos_id: int, sample_rate: int = 16000, min_dur: float = 0.0,
                 max_dur: float = 1e9, max_samples=None):
        rows = [json.loads(l) for l in open(manifest, encoding="utf-8") if l.strip()]
        n0 = len(rows)
        rows = [r for r in rows if min_dur <= r["duration"] <= max_dur and r["text"].strip()]
        if max_samples:
            rows = rows[:max_samples]
        log.info("%s: %d/%d clips kept (%.2f h)", manifest, len(rows), n0, sum(r["duration"] for r in rows) / 3600)
        self.rows, self.tok, self.eos, self.sr = rows, tokenizer, eos_id, sample_rate

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        wav, sr = sf.read(r["audio_filepath"], dtype="float32", always_2d=True)
        wav = wav.mean(1)
        if sr != self.sr:
            import torchaudio.functional as AF
            wav = AF.resample(torch.from_numpy(wav), sr, self.sr).numpy()
        ids = self.tok(r["text"], add_special_tokens=False).input_ids + [self.eos]
        return {"wav": torch.from_numpy(np.ascontiguousarray(wav)), "ids": ids, "text": r["text"]}


def collate(batch):
    lens = torch.tensor([b["wav"].numel() for b in batch])
    wavs = torch.zeros(len(batch), int(lens.max()))
    for i, b in enumerate(batch):
        wavs[i, :lens[i]] = b["wav"]
    return {"wavs": wavs, "wav_lens": lens, "target_ids": [b["ids"] for b in batch], "texts": [b["text"] for b in batch]}
