"""Export a Chiraiya training checkpoint to a self-contained Hugging Face model folder.

    python utils/export_to_hf.py --checkpoint <run_dir>/best --out hf_export/chiraiya-hi [--dtype bfloat16]

What it does
  1. builds the training ``ASRModel`` from ``config_resolved.yaml`` and loads ``encoder.pt / projector.pt / lora.pt``
  2. merges the LoRA adapters into the Nandi-Mini weights (no peft needed at inference)
  3. writes ``model.safetensors`` (encoder + projector + embed_proj + LLM), ``config.json``,
     ``preprocessor_config.json``, tokenizer files, the custom code in ``utils/hf/`` and a model card
The result loads with ``AutoModel.from_pretrained(<folder>, trust_remote_code=True)``.
"""
import argparse
import os
import shutil
import sys

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "training"))
sys.path.insert(0, os.path.join(HERE, "hf"))

CODE_FILES = ["configuration_chiraiya.py", "modeling_chiraiya.py", "feature_extraction_chiraiya.py"]
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def build_training_model(ckpt_dir: str, config_path: str, overrides: dict):
    from model import ASRModel, load_checkpoint

    mcfg = yaml.safe_load(open(config_path))
    mcfg["train"]["gradient_checkpointing"] = False
    for dotted, val in overrides.items():
        node = mcfg
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = val
    model = ASRModel(mcfg, token=os.environ.get("HF_TOKEN"))
    state = load_checkpoint(model, ckpt_dir)
    return model.eval(), mcfg, state


def collect_state_dict(model, dtype):
    """-> (state dict, unique param count): encoder.* / projector.* / embed_proj.* / llm.* with LoRA merged into the LLM."""
    lm = model.decoder.peft.merge_and_unload()
    parts = {"encoder": model.encoder.state_dict(), "projector": model.projector.state_dict(),
             "embed_proj": model.decoder.embed_proj.state_dict(), "llm": lm.state_dict()}
    out, unique = {}, {}
    for prefix, sd in parts.items():
        for k, v in sd.items():
            unique[v.data_ptr()] = v.numel()  # tied weights (embed_tokens / lm_head) count once
            out[f"{prefix}.{k}"] = v.detach().to(dtype).contiguous().clone()  # clone: safetensors rejects shared storage
    return out, sum(unique.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="checkpoint dir containing encoder.pt, projector.pt, lora.pt")
    ap.add_argument("--config", help="training config (default: <checkpoint>/../config_resolved.yaml)")
    ap.add_argument("--out", required=True, help="output folder for the HF model")
    ap.add_argument("--dtype", default="bfloat16", choices=list(DTYPES))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override training-config keys, e.g. encoder.converted_weights=/path/to/conformer.pt")
    ap.add_argument("--repo-id", default="", help="hub repo id, only used in the model card text")
    ap.add_argument("--post-training", default="none", choices=["none", "grpo"],
                    help="describes the checkpoint in the model card: SFT only, or SFT + GRPO on Kathbath")
    ap.add_argument("--results", help="markdown file with evaluation tables to put in the model card")
    args = ap.parse_args()

    ckpt = os.path.abspath(args.checkpoint)
    config_path = args.config or os.path.join(os.path.dirname(ckpt), "config_resolved.yaml")
    overrides = dict(kv.split("=", 1) for kv in args.set)
    model, mcfg, trainer_state = build_training_model(ckpt, config_path, overrides)

    from configuration_chiraiya import ChiraiyaConfig
    from feature_extraction_chiraiya import ChiraiyaFeatureExtractor
    from safetensors.torch import save_file

    os.makedirs(args.out, exist_ok=True)
    tok = model.decoder.tokenizer
    enc = {k: v for k, v in mcfg["encoder"].items() if k in (
        "n_mels", "n_fft", "win_length", "hop_length", "preemph", "d_model", "n_layers", "n_heads", "ff_dim",
        "conv_kernel", "subsampling_channels", "subsampling_factor")}
    ev = mcfg.get("eval", {})
    cfg = ChiraiyaConfig(
        encoder_config=enc, projector_k=mcfg["projector"]["k"], projector_hidden=mcfg["projector"].get("hidden"),
        projector_downsample=mcfg["projector"].get("downsample", "stack"),
        llm_repo_id=mcfg["decoder"]["repo_id"],
        prompt_token_ids=tok(mcfg["prompt"]["text"], add_special_tokens=False).input_ids,
        bos_token_id=tok.bos_token_id if mcfg["prompt"].get("add_bos", False) else None,
        eos_token_id=tok.eos_token_id, sample_rate=mcfg["audio"]["sample_rate"],
        decode_max_new_tokens=ev.get("max_new_tokens", 160), decode_repetition_penalty=ev.get("repetition_penalty", 1.0),
        decode_no_repeat_ngram_size=ev.get("no_repeat_ngram_size", 0), dtype=args.dtype,
    )
    cfg.architectures = ["ChiraiyaForASR"]
    cfg.auto_map = {"AutoConfig": "configuration_chiraiya.ChiraiyaConfig",
                    "AutoModel": "modeling_chiraiya.ChiraiyaForASR"}
    cfg.save_pretrained(args.out)

    fe = ChiraiyaFeatureExtractor(sampling_rate=cfg.sample_rate, max_duration_s=mcfg["audio"].get("max_duration_s", 30.0))
    ChiraiyaFeatureExtractor.register_for_auto_class("AutoFeatureExtractor")
    fe.save_pretrained(args.out)
    tok.save_pretrained(args.out)

    sd, n_params = collect_state_dict(model, DTYPES[args.dtype])
    save_file(sd, os.path.join(args.out, "model.safetensors"), metadata={"format": "pt"})

    for f in CODE_FILES:
        shutil.copy(os.path.join(HERE, "hf", f), os.path.join(args.out, f))
    card = open(os.path.join(HERE, "model_card_template.md")).read()
    grpo = args.post_training == "grpo"
    fill = {
        "REPO_ID": args.repo_id or "<user>/<repo>", "LLM": cfg.llm_repo_id, "DTYPE": args.dtype,
        "STEP": str(trainer_state.get("step", "n/a")),
        "TRAINING_SUMMARY": ("supervised fine-tuning (SFT) on IndicVoices Hindi, then GRPO post-training on Kathbath "
                             "with a WER reward." if grpo else "supervised fine-tuning (SFT) on IndicVoices Hindi."),
        "DATASET_TAGS": "- ai4bharat/Kathbath\n" if grpo else "",
        "POST_TRAINING_ROW": ("| GRPO | [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) (Hindi, train split) | "
                              "1 epoch, 16 clips x 8 samples per step, reward = -WER, LoRA adapters only, KL penalty "
                              "to the SFT model |\n" if grpo else ""),
        "DATA_CREDITS": " and [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath)" if grpo else "",
        "METHOD_CREDITS": ("; GRPO follows [DeepSeekMath](https://arxiv.org/abs/2402.03300)" if grpo else ""),
        "RESULTS": open(args.results).read().strip() if args.results else "Not reported.",
    }
    for k, v in fill.items():
        card = card.replace("{{" + k + "}}", v)
    open(os.path.join(args.out, "README.md"), "w").write(card)

    size = sum(os.path.getsize(os.path.join(args.out, f)) for f in os.listdir(args.out)) / 1e9
    print(f"exported {n_params / 1e6:.1f}M params ({args.dtype}) to {args.out} [{size:.2f} GB]")


if __name__ == "__main__":
    main()
