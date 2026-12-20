"""Run explicitly while online, before starting the offline service."""
import argparse
import os

from huggingface_hub import snapshot_download

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["sravaani", "whisper"], required=True)
    parser.add_argument("--whisper-size", default="small")
    args = parser.parse_args()
    if args.backend == "sravaani":
        from huggingface_hub import get_token
        token = os.getenv("HF_TOKEN") or get_token()
        if not token:
            parser.error("Accept the model gate and set HF_TOKEN or log in first")
        snapshot_download("ARTPARK-IISc/SraVaani-1.0", token=token)
    else:
        snapshot_download(f"Systran/faster-whisper-{args.whisper_size}")

if __name__ == "__main__":
    main()
