"""Upload an exported Chiraiya folder (see export_to_hf.py) to the Hugging Face hub.

    export HF_TOKEN=...            # a write token; never commit it
    python utils/push_to_hub.py --folder hf_export/chiraiya-hi --repo-id <user>/<name> [--private]
"""
import argparse
import os

from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--repo-id", required=True, help="<user-or-org>/<model-name>")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--message", default="Upload Chiraiya Hindi ASR")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("set HF_TOKEN (write access) in the environment")
    for f in ("config.json", "model.safetensors", "modeling_chiraiya.py"):
        if not os.path.exists(os.path.join(args.folder, f)):
            raise SystemExit(f"{args.folder}/{f} missing; run utils/export_to_hf.py first")
    api = HfApi(token=token)
    api.create_repo(args.repo_id, private=args.private, exist_ok=True)
    api.upload_folder(folder_path=args.folder, repo_id=args.repo_id, commit_message=args.message)
    print(f"https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
