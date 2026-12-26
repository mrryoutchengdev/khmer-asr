"""Upload an exported Khmer ASR model folder to the Hugging Face Hub with a generated model card."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def generate_model_card(repo_id: str, model_dir: Path, eval_json: Path | None) -> str:
    cfg = {}
    if (model_dir / "config.json").is_file():
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    eval_block = ""
    langs = ["km"]
    if eval_json and eval_json.is_file():
        ev = json.loads(eval_json.read_text(encoding="utf-8"))
        by_lang = ev.get("by_lang") or {}
        if "en" in by_lang or "mixed" in by_lang:
            langs.append("en")
        lang_lines = "".join(f"  - **{k}:** {v}%\n" for k, v in sorted(by_lang.items()))
        eval_block = (
            f"\n## Evaluation\n\n"
            f"- **Clips:** {ev.get('clips')}\n"
            f"- **CER:** {ev.get('cer')}%\n"
            f"- **RTF:** {ev.get('rtf')}x (CPU)\n"
            + (f"- **By language:**\n{lang_lines}" if lang_lines else "")
        )
    lang_yaml = "\n".join(f"- {lg}" for lg in langs)
    return f"""---
language:
{lang_yaml}
license: apache-2.0
tags:
- automatic-speech-recognition
- khmer
- onnx
- streaming
- khmer-asr
---

# {repo_id}

Streaming Khmer speech recognition model exported for **[khmer-asr](https://github.com/mrryoutchengdev/khmer-asr)**.

## Usage

```python
from khmer_asr import KhmerASR

asr = KhmerASR("{repo_id}")
print(asr.transcribe("clip.wav").text)
```

## Model config

```json
{json.dumps(cfg, indent=2)}
```
{eval_block}
"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Upload a Khmer ASR model folder to Hugging Face Hub")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--repo-id", required=True, help="e.g. mrryoutchengdev/khmer-asr-small")
    p.add_argument("--eval-json", type=Path, default=None)
    p.add_argument("--private", action="store_true")
    args = p.parse_args(argv)

    if not args.model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {args.model_dir}")
    missing = []
    for part in ("encoder", "decoder", "joiner"):
        if not list(args.model_dir.glob(f"{part}*.onnx")):
            missing.append(f"{part}*.onnx")
    if not (args.model_dir / "tokens.txt").is_file():
        missing.append("tokens.txt")
    if missing:
        raise FileNotFoundError(
            f"Refusing to upload incomplete model folder {args.model_dir}; missing: {', '.join(missing)}. "
            f"Run training/export_onnx.py first (and make sure you are in /content/khmer-asr, not a nested folder)."
        )

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo_id, exist_ok=True, private=args.private)
    card = generate_model_card(args.repo_id, args.model_dir, args.eval_json)
    (args.model_dir / "README.md").write_text(card, encoding="utf-8")
    api.upload_folder(repo_id=args.repo_id, folder_path=str(args.model_dir))
    print(f"[upload] Published https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
