"""Chiraiya Hindi ASR for the Hugging Face hub (self-contained; no dependency on the training repo).

    waveform -> log-mel -> Conformer encoder (12.5 Hz) -> frame stacking + MLP projector
             -> [BOS? | audio | prompt] -> Nandi-Mini LLM (LoRA already merged) -> greedy decoding

Only the Nandi-Mini architecture code is fetched from its own hub repo (``config.llm_repo_id``,
``trust_remote_code``); all weights, including the LLM's, come from this repo's safetensors.
"""
import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache, PreTrainedModel

try:
    from .configuration_chiraiya import ChiraiyaConfig
    from .feature_extraction_chiraiya import ChiraiyaFeatureExtractor
except ImportError:  # imported as a plain module (tests)
    from configuration_chiraiya import ChiraiyaConfig
    from feature_extraction_chiraiya import ChiraiyaFeatureExtractor


# --------------------------------------------------------------------------- features
class MelFeaturizer(nn.Module):
    """NeMo-style log-mel: pre-emphasis -> STFT (512/400/160, Hann) -> 80 Slaney mels -> log -> per-utterance CMVN.

    Window and filterbank are built lazily (not buffers) so they survive meta-device initialisation.
    """

    def __init__(self, sample_rate=16000, n_mels=80, n_fft=512, win_length=400, hop_length=160, preemph=0.97):
        super().__init__()
        self.sample_rate, self.n_mels, self.n_fft = sample_rate, n_mels, n_fft
        self.win_length, self.hop, self.preemph = win_length, hop_length, preemph
        self._cache = {}

    def _tables(self, device):
        if device not in self._cache:
            import torchaudio

            window = torch.hann_window(self.win_length, periodic=False, device=device)
            fb = torchaudio.functional.melscale_fbanks(self.n_fft // 2 + 1, 0.0, self.sample_rate / 2, self.n_mels,
                                                       self.sample_rate, norm="slaney", mel_scale="slaney").to(device)
            self._cache[device] = (window, fb)
        return self._cache[device]

    @torch.no_grad()
    def forward(self, wavs, wav_lens):
        window, fb = self._tables(wavs.device)
        with torch.autocast(device_type=wavs.device.type, enabled=False):
            x = wavs.float()
            x = torch.cat([x[:, :1], x[:, 1:] - self.preemph * x[:, :-1]], dim=1)
            x = F.pad(x.unsqueeze(1), (self.n_fft // 2, self.n_fft // 2), mode="reflect").squeeze(1)
            spec = torch.stft(x, self.n_fft, self.hop, win_length=self.win_length, window=window,
                              center=False, return_complex=True)
            feats = torch.log(torch.matmul(spec.abs().pow(2).transpose(1, 2), fb).transpose(1, 2) + 2.0 ** -24)
            lens = torch.div(wav_lens, self.hop, rounding_mode="floor") + 1
            valid = torch.arange(feats.shape[-1], device=feats.device)[None, :] < lens[:, None]
            m = valid[:, None, :]
            feats = feats.masked_fill(~m, 0.0)
            mean = feats.sum(2, keepdim=True) / lens.view(-1, 1, 1)
            diff = (feats - mean).masked_fill(~m, 0.0)
            std = (diff.pow(2).sum(2, keepdim=True) / (lens.view(-1, 1, 1) - 1)).clamp(min=2.0 ** -24).sqrt()
            feats = ((feats - mean) / (std + 1e-5)).masked_fill(~m, 0.0)
        return feats, lens


# --------------------------------------------------------------------------- conformer
class ConvSubsampling(nn.Module):
    def __init__(self, n_mels=80, channels=256, d_model=1024):
        super().__init__()
        c = channels
        self.conv = nn.Sequential(
            nn.Conv2d(1, c, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(c, c, 3, 2, 1, groups=c), nn.Conv2d(c, c, 1), nn.ReLU(),
            nn.Conv2d(c, c, 3, 2, 1, groups=c), nn.Conv2d(c, c, 1), nn.ReLU(),
        )
        self.out = nn.Linear(c * (n_mels // 8), d_model)

    @staticmethod
    def out_lens(lens):
        for _ in range(3):
            lens = torch.div(lens - 1, 2, rounding_mode="floor") + 1
        return lens

    def forward(self, feats, lens):
        x = self.conv(feats.transpose(1, 2).unsqueeze(1))
        b, c, t, f = x.shape
        return self.out(x.transpose(1, 2).reshape(b, t, c * f)), self.out_lens(lens)


class FeedForward(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.linear1, self.linear2 = nn.Linear(d, ff), nn.Linear(ff, d)

    def forward(self, x):
        return self.linear2(F.silu(self.linear1(x)))


class ConvModule(nn.Module):
    def __init__(self, d, kernel):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(d, 2 * d, 1)
        self.depthwise_conv = nn.Conv1d(d, d, kernel, padding=(kernel - 1) // 2, groups=d)
        self.pointwise_conv2 = nn.Conv1d(d, d, 1)

    def forward(self, x, valid):
        x = F.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1)
        x = x.masked_fill(~valid[:, None, :], 0.0)
        return self.pointwise_conv2(F.silu(self.depthwise_conv(x))).transpose(1, 2)


class RelPosMHA(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.linear_q, self.linear_k, self.linear_v, self.linear_out = (nn.Linear(d, d) for _ in range(4))
        self.linear_pos = nn.Linear(d, d, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(heads, self.dk))
        self.pos_bias_v = nn.Parameter(torch.zeros(heads, self.dk))

    @staticmethod
    def rel_shift(x):
        b, h, tq, p = x.shape
        return F.pad(x, (1, 0)).view(b, h, p + 1, tq)[:, :, 1:].reshape(b, h, tq, p)

    def forward(self, x, pos_emb, valid):
        B, T, _ = x.shape
        q = self.linear_q(x).view(B, T, self.h, self.dk)
        k = self.linear_k(x).view(B, T, self.h, self.dk).transpose(1, 2)
        v = self.linear_v(x).view(B, T, self.h, self.dk).transpose(1, 2)
        p = self.linear_pos(pos_emb).view(1, -1, self.h, self.dk).transpose(1, 2)
        qu = (q + self.pos_bias_u).transpose(1, 2).to(k.dtype)
        qv = (q + self.pos_bias_v).transpose(1, 2).to(k.dtype)
        bd = self.rel_shift(torch.matmul(qv, p.to(k.dtype).transpose(-2, -1)))[..., :T] / math.sqrt(self.dk)
        bd = bd.masked_fill(~valid[:, None, None, :], -1e4).to(k.dtype)
        o = F.scaled_dot_product_attention(qu, k, v, attn_mask=bd)
        return self.linear_out(o.transpose(1, 2).reshape(B, T, -1))


class ConformerBlock(nn.Module):
    def __init__(self, d, heads, ff, kernel):
        super().__init__()
        self.norm_feed_forward1, self.norm_self_att = nn.LayerNorm(d), nn.LayerNorm(d)
        self.norm_conv, self.norm_feed_forward2, self.norm_out = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.feed_forward1, self.feed_forward2 = FeedForward(d, ff), FeedForward(d, ff)
        self.self_attn = RelPosMHA(d, heads)
        self.conv = ConvModule(d, kernel)

    def forward(self, x, pos_emb, valid):
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), pos_emb, valid)
        x = x + self.conv(self.norm_conv(x), valid)
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x)


def rel_pos_embedding(T, d, device, dtype):
    pos = torch.arange(T - 1, -T, -1, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * -(math.log(10000.0) / d))
    pe = torch.zeros(2 * T - 1, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe.unsqueeze(0).to(dtype)


class ConformerEncoder(nn.Module):
    def __init__(self, sample_rate=16000, n_mels=80, n_fft=512, win_length=400, hop_length=160, preemph=0.97,
                 d_model=1024, n_layers=24, n_heads=8, ff_dim=4096, conv_kernel=9, subsampling_channels=256,
                 subsampling_factor=8):
        super().__init__()
        assert subsampling_factor == 8
        self.d_model = d_model
        self.featurizer = MelFeaturizer(sample_rate, n_mels, n_fft, win_length, hop_length, preemph)
        self.pre_encode = ConvSubsampling(n_mels, subsampling_channels, d_model)
        self.layers = nn.ModuleList([ConformerBlock(d_model, n_heads, ff_dim, conv_kernel) for _ in range(n_layers)])

    def forward(self, wavs, wav_lens):
        feats, flens = self.featurizer(wavs, wav_lens)
        x, lens = self.pre_encode(feats.to(self.pre_encode.out.weight.dtype), flens)
        valid = torch.arange(x.shape[1], device=x.device)[None, :] < lens[:, None]
        x = x * math.sqrt(self.d_model)
        pos = rel_pos_embedding(x.shape[1], self.d_model, x.device, x.dtype)
        for layer in self.layers:
            x = layer(x, pos, valid)
        return x, lens


class AudioProjector(nn.Module):
    """Frame stacking (k frames -> one) followed by a 2-layer MLP into the LLM hidden size."""

    def __init__(self, d_enc, d_llm, k=2, hidden=None, downsample="stack"):
        super().__init__()
        assert downsample in ("stack", "conv")
        self.k, self.downsample = k, downsample
        if downsample == "conv":
            self.conv = nn.Conv1d(d_enc, k * d_enc, kernel_size=k, stride=k)
        hidden = hidden or d_llm
        self.mlp = nn.Sequential(nn.Linear(k * d_enc, hidden), nn.GELU(), nn.Linear(hidden, d_llm))

    def forward(self, x, lens):
        B, T, D = x.shape
        pad = (-T) % self.k
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        if self.downsample == "stack":
            x = x.reshape(B, (T + pad) // self.k, self.k * D)
        else:
            x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.mlp(x), torch.div(lens + self.k - 1, self.k, rounding_mode="floor")


# --------------------------------------------------------------------------- model
class ChiraiyaForASR(PreTrainedModel):
    config_class = ChiraiyaConfig
    base_model_prefix = "chiraiya"
    main_input_name = "input_values"
    _no_split_modules = ["ConformerBlock"]

    def __init__(self, config: ChiraiyaConfig):
        super().__init__(config)
        self.encoder = ConformerEncoder(sample_rate=config.sample_rate, **config.encoder_config)
        llm_cfg = AutoConfig.from_pretrained(config.llm_repo_id, revision=config.llm_revision,
                                             trust_remote_code=True)
        llm_cfg.use_cache = False
        self.llm = AutoModelForCausalLM.from_config(llm_cfg, trust_remote_code=True)
        # Nandi embeds tokens at 196-d and projects to the hidden size inside the model; audio embeddings live in the
        # hidden space already, so the projection is applied to text only (see embed_tokens).
        self.embed_proj = self.llm.model.embedding_proj
        self.llm.model.embedding_proj = nn.Identity()
        self.projector = AudioProjector(self.encoder.d_model, self.llm.config.hidden_size, config.projector_k,
                                        config.projector_hidden, config.projector_downsample)
        self.post_init()

    def _init_weights(self, module):  # weights always come from the checkpoint
        pass

    def embed_tokens(self, ids):
        return self.embed_proj(self.llm.model.embed_tokens(ids))

    def logits(self, h):
        return self.llm.lm_head(self.llm.lm_head_proj(h))

    @staticmethod
    def _repetition_guard(logits, prev, rp, ng):
        if rp != 1.0:
            sc = logits.gather(1, prev)
            logits = logits.scatter(1, prev, torch.where(sc > 0, sc / rp, sc * rp))
        if ng > 1 and prev.shape[1] >= ng - 1:
            for b, row in enumerate(prev.tolist()):
                tail = tuple(row[len(row) - ng + 1:])
                for j in range(len(row) - ng + 1):
                    if tuple(row[j:j + ng - 1]) == tail:
                        logits[b, row[j + ng - 1]] = float("-inf")
        return logits

    @torch.no_grad()
    def generate(self, input_values: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                 max_new_tokens: Optional[int] = None, repetition_penalty: Optional[float] = None,
                 no_repeat_ngram_size: Optional[int] = None, **_) -> torch.LongTensor:
        """Greedy transcription. input_values (B, S) 16 kHz waveforms (zero padded); returns token ids (B, N)
        padded with EOS. Decode with ``tokenizer.batch_decode(ids, skip_special_tokens=True)``."""
        cfg = self.config
        max_new = max_new_tokens or cfg.decode_max_new_tokens
        rp = cfg.decode_repetition_penalty if repetition_penalty is None else repetition_penalty
        ng = cfg.decode_no_repeat_ngram_size if no_repeat_ngram_size is None else no_repeat_ngram_size
        dev, dtype = input_values.device, next(self.parameters()).dtype
        if attention_mask is None:
            attention_mask = torch.ones_like(input_values, dtype=torch.long)
        wav_lens = attention_mask.sum(-1).long()

        enc, enc_lens = self.encoder(input_values, wav_lens)
        audio, audio_lens = self.projector(enc, enc_lens)
        prompt_emb = self.embed_tokens(torch.tensor(cfg.prompt_token_ids, dtype=torch.long, device=dev)).to(audio.dtype)
        bos = [] if cfg.bos_token_id is None else [cfg.bos_token_id]
        bos_emb = self.embed_tokens(torch.tensor(bos, dtype=torch.long, device=dev)).to(audio.dtype)

        B = audio.shape[0]
        pre = [torch.cat([bos_emb, audio[i, :audio_lens[i]], prompt_emb]) for i in range(B)]
        L = max(p.shape[0] for p in pre)
        emb = audio.new_zeros(B, L, audio.shape[-1])
        mask = torch.zeros(B, L, dtype=torch.long, device=dev)
        for i, p in enumerate(pre):  # left padding
            emb[i, L - len(p):], mask[i, L - len(p):] = p, 1
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        eos = cfg.eos_token_id
        cache = DynamicCache()
        out = self.llm.model(inputs_embeds=emb, attention_mask=mask, position_ids=pos, past_key_values=cache,
                             use_cache=True)
        gen = torch.full((B, max_new), eos, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        last_pos = pos[:, -1]
        for t in range(max_new):
            logits = self.logits(out.last_hidden_state[:, -1]).float()
            if t > 0 and (rp != 1.0 or ng > 1):
                logits = self._repetition_guard(logits, gen[:, :t], rp, ng)
            nxt = torch.where(done, torch.full_like(logits[:, 0], eos, dtype=torch.long), logits.argmax(-1))
            gen[:, t] = nxt
            done |= nxt == eos
            if done.all():
                break
            mask = torch.cat([mask, torch.ones(B, 1, dtype=torch.long, device=dev)], 1)
            last_pos = last_pos + 1
            out = self.llm.model(inputs_embeds=self.embed_tokens(nxt[:, None]).to(dtype), attention_mask=mask,
                                 position_ids=last_pos[:, None], past_key_values=cache, use_cache=True)
        return gen

    def transcribe(self, audio: List, tokenizer, sampling_rate: int = 16000, **gen_kwargs) -> List[str]:
        """Convenience wrapper: list of 1-D float waveforms (numpy/torch) -> list of strings."""
        from_dev = next(self.parameters()).device
        feats = ChiraiyaFeatureExtractor(sampling_rate=self.config.sample_rate)(audio, sampling_rate)
        ids = self.generate(feats["input_values"].to(from_dev), feats["attention_mask"].to(from_dev), **gen_kwargs)
        texts = []
        for row in ids.tolist():
            row = row[:row.index(self.config.eos_token_id)] if self.config.eos_token_id in row else row
            texts.append(tokenizer.decode(row, skip_special_tokens=True).strip())
        return texts

