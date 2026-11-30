"""Waveform preprocessing for Chiraiya: mono, resample to 16 kHz, zero-pad. The log-mel front-end runs inside the model."""
from typing import List, Optional, Union

import numpy as np
import torch
from transformers import BatchFeature, SequenceFeatureExtractor


class ChiraiyaFeatureExtractor(SequenceFeatureExtractor):
    model_input_names = ["input_values", "attention_mask"]

    def __init__(self, feature_size=1, sampling_rate=16000, padding_value=0.0, max_duration_s=30.0, **kwargs):
        super().__init__(feature_size=feature_size, sampling_rate=sampling_rate, padding_value=padding_value, **kwargs)
        self.max_duration_s = max_duration_s

    def __call__(self, raw_speech: Union[np.ndarray, torch.Tensor, List], sampling_rate: Optional[int] = None,
                 return_tensors: Optional[str] = "pt", **_) -> BatchFeature:
        """raw_speech: one waveform or a list of waveforms (1-D, or 2-D channels x samples), at `sampling_rate`."""
        sr = sampling_rate or self.sampling_rate
        if isinstance(raw_speech, (np.ndarray, torch.Tensor)) and raw_speech.ndim == 1:
            raw_speech = [raw_speech]
        waves = []
        for a in raw_speech:
            w = torch.as_tensor(np.asarray(a) if not isinstance(a, torch.Tensor) else a, dtype=torch.float32)
            if w.ndim == 2:
                w = w.mean(0 if w.shape[0] < w.shape[1] else 1)
            if sr != self.sampling_rate:
                import torchaudio

                w = torchaudio.functional.resample(w, sr, self.sampling_rate)
            waves.append(w)
        n = max(len(w) for w in waves)
        x = torch.full((len(waves), n), self.padding_value)
        mask = torch.zeros(len(waves), n, dtype=torch.long)
        for i, w in enumerate(waves):
            x[i, :len(w)], mask[i, :len(w)] = w, 1
        return BatchFeature({"input_values": x, "attention_mask": mask}, tensor_type=return_tensors)
