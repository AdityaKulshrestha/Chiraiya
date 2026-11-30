"""Config for the Chiraiya Hindi ASR model (Conformer encoder -> projector -> Nandi-Mini LLM)."""
from transformers import PretrainedConfig


class ChiraiyaConfig(PretrainedConfig):
    model_type = "chiraiya_asr"

    def __init__(
        self,
        encoder_config=None,
        projector_k=2,
        projector_hidden=None,
        projector_downsample="stack",
        llm_repo_id="FrontiersMind/Nandi-Mini-150M-Instruct",
        llm_revision=None,
        prompt_token_ids=None,
        bos_token_id=None,
        eos_token_id=None,
        sample_rate=16000,
        decode_max_new_tokens=160,
        decode_repetition_penalty=1.1,
        decode_no_repeat_ngram_size=4,
        **kwargs,
    ):
        self.encoder_config = encoder_config or {
            "n_mels": 80, "n_fft": 512, "win_length": 400, "hop_length": 160, "preemph": 0.97,
            "d_model": 1024, "n_layers": 24, "n_heads": 8, "ff_dim": 4096, "conv_kernel": 9,
            "subsampling_channels": 256, "subsampling_factor": 8,
        }
        self.projector_k = projector_k
        self.projector_hidden = projector_hidden
        self.projector_downsample = projector_downsample
        self.llm_repo_id = llm_repo_id
        self.llm_revision = llm_revision
        self.prompt_token_ids = list(prompt_token_ids or [])
        self.sample_rate = sample_rate
        self.decode_max_new_tokens = decode_max_new_tokens
        self.decode_repetition_penalty = decode_repetition_penalty
        self.decode_no_repeat_ngram_size = decode_no_repeat_ngram_size
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id, **kwargs)
