"""Hindi ASR model: Conformer encoder -> downsample + MLP projector -> Nandi LLM (+LoRA).

Pipeline (shapes use real dims: encoder 12.5 Hz / d_e=1024, k=2, d_llm=832):
    waveform (B, S)  --mel-->  (B, 80, T_mel)
      --ConformerEncoder-->    (B, T, d_e)          T ~ T_mel/8   (80 ms frames)
      --frame stacking k-->    (B, T/k, k*d_e)
      --MLP projector-->       (B, T/k, d_llm)
      --concat [BOS? | audio | prompt | transcript] along time--> LLM ``inputs_embeds``

Example (illustrative, 4 s audio, k=4): (1,50,1024) -> (1,13,4096) -> (1,13,832); concatenated
with text embeddings (1,N,832) along dim 1 -> (1,13+N,832).

References
----------
* SLAM-ASR, "An Embarrassingly Simple Approach for LLM with Strong ASR Capacity"
  https://arxiv.org/abs/2402.08846  (frozen/LoRA LLM + speech encoder + downsample & linear/MLP projector)
* Qwen-Audio, https://arxiv.org/abs/2311.07919 ; Qwen2-Audio, https://arxiv.org/abs/2407.10759
  (audio-encoder embeddings fed to an LLM as a prefix)
* "Connecting Speech Encoder and Large Language Model for ASR", https://arxiv.org/abs/2309.13963
  (study of projector/downsampling choices between a speech encoder and an LLM)
* Conformer, https://arxiv.org/abs/2005.08100
* LoRA, https://arxiv.org/abs/2106.09685
"""
import logging
import math
import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- features
class MelFeaturizer(nn.Module):
    """Log-mel front-end matching the encoder's exported preprocessor (NeMo-style):
    pre-emphasis 0.97 -> reflect pad n_fft/2 -> STFT (n_fft 512, win 400, hop 160, Hann)
    -> power -> 80 Slaney mel -> log(x + 2^-24) -> per-feature (per-utterance) mean/std norm.
    """

    def __init__(self, sample_rate=16000, n_mels=80, n_fft=512, win_length=400, hop_length=160, preemph=0.97):
        super().__init__()
        import torchaudio

        self.n_fft, self.hop, self.preemph = n_fft, hop_length, preemph
        self.register_buffer("window", torch.hann_window(win_length, periodic=False), persistent=False)
        fb = torchaudio.functional.melscale_fbanks(n_fft // 2 + 1, 0.0, sample_rate / 2, n_mels, sample_rate,
                                                   norm="slaney", mel_scale="slaney")
        self.register_buffer("fb", fb, persistent=False)  # (n_fft/2+1, n_mels)

    @torch.no_grad()
    def forward(self, wavs: torch.Tensor, wav_lens: torch.Tensor):
        """wavs (B,S) float, wav_lens (B,) -> feats (B, n_mels, T), feat_lens (B,)"""
        with torch.autocast(device_type=wavs.device.type, enabled=False):
            x = wavs.float()
            x = torch.cat([x[:, :1], x[:, 1:] - self.preemph * x[:, :-1]], dim=1)
            x = F.pad(x.unsqueeze(1), (self.n_fft // 2, self.n_fft // 2), mode="reflect").squeeze(1)
            spec = torch.stft(x, self.n_fft, self.hop, win_length=len(self.window), window=self.window,
                              center=False, return_complex=True)
            feats = torch.matmul(spec.abs().pow(2).transpose(1, 2), self.fb).transpose(1, 2)
            feats = torch.log(feats + 2.0 ** -24)
            lens = torch.div(wav_lens, self.hop, rounding_mode="floor") + 1
            T = feats.shape[-1]
            valid = torch.arange(T, device=feats.device)[None, :] < lens[:, None]  # (B,T)
            m = valid[:, None, :]
            feats = feats.masked_fill(~m, 0.0)
            mean = feats.sum(2, keepdim=True) / lens.view(-1, 1, 1)
            diff = (feats - mean).masked_fill(~m, 0.0)
            std = (diff.pow(2).sum(2, keepdim=True) / (lens.view(-1, 1, 1) - 1)).clamp(min=2.0 ** -24).sqrt()
            feats = ((feats - mean) / (std + 1e-5)).masked_fill(~m, 0.0)
        return feats, lens


# --------------------------------------------------------------------------- conformer
class ConvSubsampling(nn.Module):
    """Depthwise-striding 2D conv subsampling (3 stride-2 stages => 8x in time and mel axis)."""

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

    def forward(self, feats, lens):  # feats (B, n_mels, T)
        x = self.conv(feats.transpose(1, 2).unsqueeze(1))  # (B, C, T/8, n_mels/8)
        b, c, t, f = x.shape
        x = self.out(x.transpose(1, 2).reshape(b, t, c * f))
        return x, self.out_lens(lens)


class FeedForward(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.linear1, self.linear2 = nn.Linear(d, ff), nn.Linear(ff, d)

    def forward(self, x):
        return self.linear2(F.silu(self.linear1(x)))


class ConvModule(nn.Module):
    """pointwise(2d) -> GLU -> depthwise (BatchNorm folded into conv) -> SiLU -> pointwise."""

    def __init__(self, d, kernel):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(d, 2 * d, 1)
        self.depthwise_conv = nn.Conv1d(d, d, kernel, padding=(kernel - 1) // 2, groups=d)
        self.pointwise_conv2 = nn.Conv1d(d, d, 1)

    def forward(self, x, valid):  # x (B,T,D), valid (B,T)
        x = F.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1)
        x = x.masked_fill(~valid[:, None, :], 0.0)
        x = self.pointwise_conv2(F.silu(self.depthwise_conv(x)))
        return x.transpose(1, 2)


class RelPosMHA(nn.Module):
    """Transformer-XL style relative-position multi-head self-attention (as in NeMo/Conformer)."""

    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.linear_q, self.linear_k, self.linear_v, self.linear_out = (nn.Linear(d, d) for _ in range(4))
        self.linear_pos = nn.Linear(d, d, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(heads, self.dk))
        self.pos_bias_v = nn.Parameter(torch.zeros(heads, self.dk))

    @staticmethod
    def rel_shift(x):  # (B,H,Tq,2T-1)
        b, h, tq, p = x.shape
        x = F.pad(x, (1, 0)).view(b, h, p + 1, tq)[:, :, 1:].reshape(b, h, tq, p)
        return x

    def forward(self, x, pos_emb, valid):
        B, T, _ = x.shape
        q = self.linear_q(x).view(B, T, self.h, self.dk)
        k = self.linear_k(x).view(B, T, self.h, self.dk).transpose(1, 2)
        v = self.linear_v(x).view(B, T, self.h, self.dk).transpose(1, 2)
        p = self.linear_pos(pos_emb).view(1, -1, self.h, self.dk).transpose(1, 2)  # (1,H,2T-1,dk)
        qu = (q + self.pos_bias_u).transpose(1, 2).to(k.dtype)
        qv = (q + self.pos_bias_v).transpose(1, 2).to(k.dtype)
        bd = self.rel_shift(torch.matmul(qv, p.to(k.dtype).transpose(-2, -1)))[..., :T] / math.sqrt(self.dk)
        bd = bd.masked_fill(~valid[:, None, None, :], -1e4).to(k.dtype)
        o = F.scaled_dot_product_attention(qu, k, v, attn_mask=bd)  # scale 1/sqrt(dk) applied to content term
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


def rel_pos_embedding(T: int, d: int, device, dtype):
    """Sinusoidal relative positions T-1 ... -(T-1) -> (1, 2T-1, d)."""
    pos = torch.arange(T - 1, -T, -1, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * -(math.log(10000.0) / d))
    pe = torch.zeros(2 * T - 1, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe.unsqueeze(0).to(dtype)


class ConformerEncoder(nn.Module):
    """IndicConformer-600M encoder re-implemented in plain PyTorch (weights from the NeMo checkpoint, BN folded).

    forward(wavs, wav_lens) -> (B, T, d_model), lengths (B,). Frame rate = sample_rate/hop/subsampling = 12.5 Hz.
    """

    def __init__(self, n_mels=80, n_fft=512, win_length=400, hop_length=160, preemph=0.97, sample_rate=16000,
                 d_model=1024, n_layers=24, n_heads=8, ff_dim=4096, conv_kernel=9, subsampling_channels=256,
                 subsampling_factor=8, **_):
        super().__init__()
        assert subsampling_factor == 8, "ConvSubsampling implements the 8x variant"
        self.d_model, self.sample_rate = d_model, sample_rate
        self.frame_rate = sample_rate / hop_length / subsampling_factor
        self.featurizer = MelFeaturizer(sample_rate, n_mels, n_fft, win_length, hop_length, preemph)
        self.pre_encode = ConvSubsampling(n_mels, subsampling_channels, d_model)
        self.layers = nn.ModuleList([ConformerBlock(d_model, n_heads, ff_dim, conv_kernel) for _ in range(n_layers)])
        self.gradient_checkpointing = False

    def forward(self, wavs, wav_lens):
        feats, flens = self.featurizer(wavs, wav_lens)
        x, lens = self.pre_encode(feats, flens)
        T = x.shape[1]
        valid = torch.arange(T, device=x.device)[None, :] < lens[:, None]
        x = x * math.sqrt(self.d_model)
        pos = rel_pos_embedding(T, self.d_model, x.device, x.dtype)
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(layer, x, pos, valid, use_reentrant=False)
            else:
                x = layer(x, pos, valid)
        return x, lens

    @classmethod
    def from_pretrained(cls, enc_cfg: dict, sample_rate: int = 16000, token: Optional[str] = None):
        """Build the module and load converted IndicConformer weights; fails loudly on any key mismatch."""
        from convert_conformer import get_encoder_state_dict

        model = cls(sample_rate=sample_rate, **enc_cfg)
        state = get_encoder_state_dict(enc_cfg, token)
        res = model.load_state_dict(state, strict=False)
        n_params = sum(p.numel() for p in model.parameters())
        log.info("ConformerEncoder: %d checkpoint tensors, %.1fM params, missing=%d unexpected=%d",
                 len(state), n_params / 1e6, len(res.missing_keys), len(res.unexpected_keys))
        if res.missing_keys or res.unexpected_keys:
            raise RuntimeError(f"Conformer weight mapping failed: missing={res.missing_keys[:10]} "
                               f"unexpected={res.unexpected_keys[:10]}")
        return model


# --------------------------------------------------------------------------- bridge
class AudioProjector(nn.Module):
    """Downsampling + 2-layer MLP projector (the audio -> LLM bridge).

    Step 1  Downsample in time by factor k via *frame stacking*: concatenate k consecutive encoder frames,
            (B, T, d_e) -> (B, T/k, k*d_e). T is zero-padded to a multiple of k (lengths become ceil(len/k)).
            Alternative (`downsample="conv"`): a strided Conv1d(kernel=k, stride=k) producing k*d_e channels.
    Step 2  MLP applied independently at every step: Linear(k*d_e, hidden) -> GELU -> Linear(hidden, d_llm),
            giving (B, T/k, d_llm) which can be concatenated with text embeddings and fed as `inputs_embeds`.
    """

    def __init__(self, d_enc: int, d_llm: int, k: int = 4, hidden: Optional[int] = None, downsample: str = "stack"):
        super().__init__()
        assert downsample in ("stack", "conv")
        self.k, self.downsample, self.d_enc = k, downsample, d_enc
        if downsample == "conv":
            self.conv = nn.Conv1d(d_enc, k * d_enc, kernel_size=k, stride=k)
        hidden = hidden or d_llm
        self.mlp = nn.Sequential(nn.Linear(k * d_enc, hidden), nn.GELU(), nn.Linear(hidden, d_llm))

    def downsample_frames(self, x, lens):
        B, T, D = x.shape
        pad = (-T) % self.k
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        if self.downsample == "stack":
            x = x.reshape(B, (T + pad) // self.k, self.k * D)
        else:
            x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return x, torch.div(lens + self.k - 1, self.k, rounding_mode="floor")

    def forward(self, x, lens, return_stages: bool = False):
        stacked, new_lens = self.downsample_frames(x, lens)
        out = self.mlp(stacked)
        return (out, new_lens, {"downsampled": stacked}) if return_stages else (out, new_lens)


# --------------------------------------------------------------------------- decoder
class NandiDecoder(nn.Module):
    """Nandi-Mini causal LM wrapper. Base weights frozen; LoRA adapters (peft) are the only trainable LLM params.

    Nandi uses factorized embeddings (token embed dim 196 -> `embedding_proj` -> hidden 832) and applies
    `embedding_proj` to any `inputs_embeds`. To let audio embeddings live in the full hidden space (no 196-d
    bottleneck) we replace the model's `embedding_proj` with Identity and apply the original (frozen) projection
    ourselves in `embed_tokens`; math for text is unchanged.
    """

    def __init__(self, repo_id: str, lora: dict, trust_remote_code: bool = True, gradient_checkpointing: bool = False,
                 token: Optional[str] = None):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=trust_remote_code, token=token)
        lm = AutoModelForCausalLM.from_pretrained(repo_id, trust_remote_code=trust_remote_code, token=token,
                                                  dtype=torch.float32)
        lm.config.use_cache = False
        for p in lm.parameters():
            p.requires_grad_(False)
        self.embed_proj = lm.model.embedding_proj  # frozen, applied manually
        lm.model.embedding_proj = nn.Identity()
        if gradient_checkpointing:
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.hidden_size = lm.config.hidden_size
        self.eos_id = self.tokenizer.eos_token_id
        cfg = LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                         target_modules=list(lora["target_modules"]), bias="none")
        self.peft = get_peft_model(lm, cfg)  # injects LoRA in place into `lm`
        self.lm = lm

    def embed_tokens(self, ids):
        return self.embed_proj(self.lm.model.embed_tokens(ids))

    def hidden(self, inputs_embeds, attention_mask, position_ids=None, past_key_values=None, use_cache=False):
        return self.lm.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids,
                             past_key_values=past_key_values, use_cache=use_cache)

    def logits(self, h):
        return self.lm.lm_head(self.lm.lm_head_proj(h))


# --------------------------------------------------------------------------- top level
class ASRModel(nn.Module):
    def __init__(self, cfg: dict, token: Optional[str] = None):
        super().__init__()
        self.cfg = cfg
        sr = cfg["audio"]["sample_rate"]
        tr = cfg["train"]
        self.encoder = ConformerEncoder.from_pretrained({**cfg["encoder"]}, sample_rate=sr, token=token)
        self.encoder.gradient_checkpointing = tr.get("gradient_checkpointing", False)
        self.decoder = NandiDecoder(cfg["decoder"]["repo_id"], cfg["decoder"]["lora"],
                                    cfg["decoder"].get("trust_remote_code", True),
                                    tr.get("gradient_checkpointing", False), token)
        p = cfg["projector"]
        self.projector = AudioProjector(self.encoder.d_model, self.decoder.hidden_size, p["k"], p.get("hidden"),
                                        p.get("downsample", "stack"))
        tok = self.decoder.tokenizer
        self.register_buffer("prompt_ids", torch.tensor(tok(cfg["prompt"]["text"], add_special_tokens=False).input_ids),
                             persistent=False)
        self.eos_id = self.decoder.eos_id
        # Optional BOS (<|im_start|>) in front of the audio; absent key -> False keeps old checkpoints consistent.
        self.add_bos = bool(cfg["prompt"].get("add_bos", False))
        if self.add_bos and tok.bos_token_id is None:
            raise ValueError("prompt.add_bos=true but the tokenizer has no bos_token_id")
        self.register_buffer("bos_ids", torch.tensor([tok.bos_token_id] if self.add_bos else [], dtype=torch.long),
                             persistent=False)
        if cfg["freeze"].get("encoder", False):
            for q in self.encoder.parameters():
                q.requires_grad_(False)
        if cfg["freeze"].get("projector", False):
            for q in self.projector.parameters():
                q.requires_grad_(False)
        self.autocast_dtype = torch.bfloat16 if tr.get("precision", "bf16") == "bf16" else None

    # ---- parameter groups
    def component_params(self) -> Dict[str, List[nn.Parameter]]:
        lora = [q for n, q in self.decoder.peft.named_parameters() if "lora_" in n and q.requires_grad]
        return {"encoder": [q for q in self.encoder.parameters() if q.requires_grad],
                "projector": [q for q in self.projector.parameters() if q.requires_grad],
                "lora": lora}

    def _autocast(self):
        dev = next(self.parameters()).device.type
        return torch.autocast(device_type=dev, dtype=self.autocast_dtype, enabled=self.autocast_dtype is not None)

    # ---- audio path
    def encode_audio(self, wavs, wav_lens, return_stages: bool = False):
        """-> audio_emb (B, T/k, d_llm), audio_lens (B,) [, stage dict with encoder/downsampled/projected]"""
        with self._autocast():
            enc, enc_lens = self.encoder(wavs, wav_lens)
            out, lens, st = self.projector(enc, enc_lens, return_stages=True)
        if return_stages:
            return out, lens, {"encoder": enc, "encoder_lens": enc_lens, "downsampled": st["downsampled"],
                               "projected": out}
        return out, lens

    # ---- sequence construction
    def _build_training_inputs(self, audio, audio_lens, target_ids: List[List[int]]):
        """Right-padded [BOS? | audio | prompt | transcript+EOS]; labels only on transcript tokens."""
        dev = audio.device
        prompt_emb = self.decoder.embed_tokens(self.prompt_ids.to(dev))
        bos_emb = self.decoder.embed_tokens(self.bos_ids.to(dev)).to(audio.dtype)
        nb = len(bos_emb)
        seqs, labs = [], []
        for i, tgt in enumerate(target_ids):
            t = torch.as_tensor(tgt, device=dev)
            seqs.append(torch.cat([bos_emb, audio[i, :audio_lens[i]], prompt_emb.to(audio.dtype),
                                   self.decoder.embed_tokens(t).to(audio.dtype)]))
            labs.append(torch.cat([torch.full((nb + int(audio_lens[i]) + len(prompt_emb),), -100, device=dev), t]))
        L = max(s.shape[0] for s in seqs)
        emb = audio.new_zeros(len(seqs), L, audio.shape[-1])
        mask = torch.zeros(len(seqs), L, dtype=torch.long, device=dev)
        labels = torch.full((len(seqs), L), -100, dtype=torch.long, device=dev)
        for i, (s, l) in enumerate(zip(seqs, labs)):
            emb[i, :len(s)], mask[i, :len(s)], labels[i, :len(s)] = s, 1, l
        return emb, mask, labels

    def forward(self, wavs, wav_lens, target_ids: List[List[int]]):
        """Returns {'loss': mean CE over transcript tokens, 'n_tokens': int}."""
        with self._autocast():
            audio, audio_lens = self.encode_audio(wavs, wav_lens)
            emb, mask, labels = self._build_training_inputs(audio, audio_lens, target_ids)
            h = self.decoder.hidden(emb, mask).last_hidden_state
            shift = labels[:, 1:]
            sel = shift != -100
            logits = self.decoder.logits(h[:, :-1][sel])  # only transcript positions -> small logits tensor
        loss = F.cross_entropy(logits.float(), shift[sel])
        return {"loss": loss, "n_tokens": int(sel.sum())}

    @staticmethod
    def _repetition_guard(logits, prev, rp: float, ng: int):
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
    def transcribe(self, wavs, wav_lens, max_new_tokens: int = 160, repetition_penalty: Optional[float] = None,
                   no_repeat_ngram_size: Optional[int] = None) -> List[str]:
        """Greedy decoding with KV cache from `inputs_embeds` (left-padded prefixes).

        Repetition guards (defaults from cfg eval.*; absent -> off): `repetition_penalty` (>1 divides positive /
        multiplies negative logits of already generated tokens, as in HF) and `no_repeat_ngram_size` (bans tokens
        that would repeat a generated n-gram). Both only look at generated tokens, never the audio/prompt.
        """
        from transformers import DynamicCache

        ev = self.cfg.get("eval", {})
        rp = float(ev.get("repetition_penalty", 1.0) if repetition_penalty is None else repetition_penalty)
        ng = int(ev.get("no_repeat_ngram_size", 0) if no_repeat_ngram_size is None else no_repeat_ngram_size)
        was_training = self.training
        self.eval()
        dev = wavs.device
        with self._autocast():
            audio, audio_lens = self.encode_audio(wavs, wav_lens)
            prompt_emb = self.decoder.embed_tokens(self.prompt_ids.to(dev)).to(audio.dtype)
            B = audio.shape[0]
            bos_emb = self.decoder.embed_tokens(self.bos_ids.to(dev)).to(audio.dtype)
            pre = [torch.cat([bos_emb, audio[i, :audio_lens[i]], prompt_emb]) for i in range(B)]
            L = max(p.shape[0] for p in pre)
            emb = audio.new_zeros(B, L, audio.shape[-1])
            mask = torch.zeros(B, L, dtype=torch.long, device=dev)
            for i, p in enumerate(pre):  # left padding
                emb[i, L - len(p):], mask[i, L - len(p):] = p, 1
            pos = (mask.cumsum(1) - 1).clamp(min=0)
            cache = DynamicCache()
            out = self.decoder.hidden(emb, mask, pos, cache, use_cache=True)
            gen = torch.full((B, max_new_tokens), self.eos_id, dtype=torch.long, device=dev)
            done = torch.zeros(B, dtype=torch.bool, device=dev)
            last_pos = pos[:, -1]
            for t in range(max_new_tokens):
                logits = self.decoder.logits(out.last_hidden_state[:, -1]).float()
                if t > 0 and (rp != 1.0 or ng > 1):
                    logits = self._repetition_guard(logits, gen[:, :t], rp, ng)
                nxt = logits.argmax(-1)
                nxt = torch.where(done, torch.full_like(nxt, self.eos_id), nxt)
                gen[:, t] = nxt
                done |= nxt == self.eos_id
                if done.all():
                    break
                mask = torch.cat([mask, torch.ones(B, 1, dtype=torch.long, device=dev)], 1)
                last_pos = last_pos + 1
                out = self.decoder.hidden(self.decoder.embed_tokens(nxt[:, None]).to(audio.dtype), mask,
                                          last_pos[:, None], cache, use_cache=True)
        texts = []
        for row in gen.tolist():
            ids = row[:row.index(self.eos_id)] if self.eos_id in row else row
            texts.append(self.decoder.tokenizer.decode(ids, skip_special_tokens=True).strip())
        self.train(was_training)
        return texts


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(model: ASRModel, path: str, optimizer=None, scheduler=None, state: Optional[dict] = None):
    """Writes encoder.pt, projector.pt, lora.pt (+ optimizer.pt, trainer_state.pt) into directory `path` atomically."""
    from peft import get_peft_model_state_dict

    tmp = path.rstrip("/") + ".tmp"
    os.makedirs(tmp, exist_ok=True)
    torch.save(model.encoder.state_dict(), f"{tmp}/encoder.pt")
    torch.save(model.projector.state_dict(), f"{tmp}/projector.pt")
    torch.save(get_peft_model_state_dict(model.decoder.peft), f"{tmp}/lora.pt")
    if optimizer is not None:
        torch.save(optimizer.state_dict(), f"{tmp}/optimizer.pt")
    torch.save({"scheduler": scheduler.state_dict() if scheduler is not None else None, **(state or {})},
               f"{tmp}/trainer_state.pt")
    if os.path.isdir(path):
        import shutil
        shutil.rmtree(path)
    os.replace(tmp, path)


def load_checkpoint(model: ASRModel, path: str, optimizer=None, scheduler=None, map_location="cpu") -> dict:
    """Restores model weights (and optimizer/scheduler if given and present); returns trainer state dict."""
    from peft import set_peft_model_state_dict

    model.encoder.load_state_dict(torch.load(f"{path}/encoder.pt", map_location=map_location, weights_only=True, mmap=True))
    model.projector.load_state_dict(torch.load(f"{path}/projector.pt", map_location=map_location, weights_only=True, mmap=True))
    res = set_peft_model_state_dict(model.decoder.peft,
                                    torch.load(f"{path}/lora.pt", map_location=map_location, weights_only=True, mmap=True))
    if getattr(res, "unexpected_keys", None):
        raise RuntimeError(f"LoRA load: unexpected keys {res.unexpected_keys[:5]}")
    st = torch.load(f"{path}/trainer_state.pt", map_location="cpu", weights_only=False)
    if optimizer is not None and os.path.exists(f"{path}/optimizer.pt"):
        optimizer.load_state_dict(torch.load(f"{path}/optimizer.pt", map_location=map_location, mmap=True))
        if scheduler is not None and st.get("scheduler") is not None:
            scheduler.load_state_dict(st["scheduler"])
    return st
