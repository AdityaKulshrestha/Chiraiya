"""Extract the Conformer encoder weights from the NeMo checkpoint ai4bharat/IndicConformer (IndicConformer.nemo).

A .nemo file is a tar archive holding ``model_config.yaml`` and ``model_weights.ckpt`` (a plain PyTorch
state_dict), so no NeMo toolkit is needed. We keep only the ``encoder.*`` tensors (names already match
``model.ConformerEncoder``) and fold each BatchNorm of the conv modules into its depthwise conv
(exact in eval mode), since our ConvModule has no BatchNorm. The architecture in model_config.yaml is checked
against the config before loading.
"""
import logging
import os
import tarfile

import torch
import yaml

log = logging.getLogger(__name__)

ARCH_KEYS = {"d_model": "d_model", "n_layers": "n_layers", "n_heads": "n_heads", "ff_expansion_factor": None,
             "conv_kernel_size": "conv_kernel", "subsampling_factor": "subsampling_factor",
             "subsampling_conv_channels": "subsampling_channels", "feat_in": "n_mels"}


def extract_nemo(repo_id: str, nemo_file: str, extract_dir: str, token=None) -> str:
    """Download the .nemo from the HF hub and extract the config + weights once."""
    ckpt = os.path.join(extract_dir, "model_weights.ckpt")
    if not os.path.exists(ckpt):
        from huggingface_hub import hf_hub_download

        src = hf_hub_download(repo_id, nemo_file, token=token)
        os.makedirs(extract_dir, exist_ok=True)
        with tarfile.open(src) as tf:
            for m in tf.getmembers():
                if os.path.basename(m.name) in ("model_weights.ckpt", "model_config.yaml"):
                    m.name = os.path.basename(m.name)
                    tf.extract(m, extract_dir)
    return extract_dir


def check_architecture(model_config_path: str, enc_cfg: dict):
    nemo = yaml.safe_load(open(model_config_path))
    e, pre = nemo["encoder"], nemo["preprocessor"]
    for k, mine in ARCH_KEYS.items():
        if mine is None:
            assert e[k] * e["d_model"] == enc_cfg["ff_dim"], f"ff dim mismatch ({e[k]}x{e['d_model']})"
        elif e[k] != enc_cfg[mine]:
            raise ValueError(f"NeMo encoder {k}={e[k]} != config encoder.{mine}={enc_cfg[mine]}")
    assert e["self_attention_model"] == "rel_pos" and e["xscaling"] and e["conv_norm_type"] == "batch_norm"
    assert pre["features"] == enc_cfg["n_mels"] and pre["n_fft"] == enc_cfg["n_fft"] and pre["normalize"] == "per_feature"
    log.info("NeMo model_config.yaml matches config: %s", {k: e[k] for k in ARCH_KEYS})


def convert_nemo_encoder(ckpt_path: str) -> dict:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    sd = sd.get("state_dict", sd)
    out = {k[len("encoder."):]: v.float().clone() for k, v in sd.items() if k.startswith("encoder.")}
    for k in [k for k in out if k.endswith("conv.batch_norm.running_var")]:
        p = k[:-len("batch_norm.running_var")]
        bn = {n: out.pop(p + "batch_norm." + n) for n in ("weight", "bias", "running_mean", "running_var")}
        out.pop(p + "batch_norm.num_batches_tracked")
        scale = bn["weight"] / torch.sqrt(bn["running_var"] + 1e-5)
        out[p + "depthwise_conv.weight"] = out[p + "depthwise_conv.weight"] * scale.view(-1, 1, 1)
        out[p + "depthwise_conv.bias"] = (out[p + "depthwise_conv.bias"] - bn["running_mean"]) * scale + bn["bias"]
    return out


def get_encoder_state_dict(enc_cfg: dict, token=None) -> dict:
    """Converted encoder weights (cached as one fp32 .pt after the first call)."""
    cached = enc_cfg["converted_weights"]
    if os.path.exists(cached):
        return torch.load(cached, map_location="cpu", weights_only=True, mmap=True)
    d = extract_nemo(enc_cfg["repo_id"], enc_cfg["nemo_file"], enc_cfg["nemo_extract_dir"], token)
    check_architecture(os.path.join(d, "model_config.yaml"), enc_cfg)
    state = convert_nemo_encoder(os.path.join(d, "model_weights.ckpt"))
    log.info("converted %d encoder tensors from .nemo", len(state))
    os.makedirs(os.path.dirname(cached), exist_ok=True)
    torch.save(state, cached + ".tmp")
    os.replace(cached + ".tmp", cached)
    return state


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config.yaml"))
    full = yaml.safe_load(open(ap.parse_args().config))
    os.environ.setdefault("HF_HOME", full["paths"]["hf_home"])
    sd = get_encoder_state_dict(full["encoder"], os.environ.get("HF_TOKEN"))
    print(len(sd), "tensors,", sum(v.numel() for v in sd.values()) / 1e6, "M params")
