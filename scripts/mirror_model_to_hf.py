"""Mirror an Apache-2.0 Khmer+English ONNX model from Hugging Face into your own HF repo.

Default source:  kiritts/kiri-asr-small  (Apache-2.0, Khmer + English streaming Zipformer)
Default target:  mrryoutchengdev/khmer-asr-small

Always preserves Apache-2.0 licensing and attributes the upstream model author.
Use `--download-only` to prepare a complete local folder ready for manual upload on huggingface.co.
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

SOURCE_REPO = "kiritts/kiri-asr-small"
DEFAULT_TARGET_REPO = "mrryoutchengdev/khmer-asr-small"

FILES = [
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "joiner.int8.onnx",
    "encoder.onnx",
    "decoder.onnx",
    "joiner.onnx",
    "tokens.txt",
    "bpe.model",
    "config.json",
    "architecture.svg",
]

REQUIRED_FILES = [
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "joiner.int8.onnx",
    "tokens.txt",
]


def build_model_card(source_repo: str, target_repo: str) -> str:
    return f"""---
language:
  - km
  - en
license: apache-2.0
library_name: onnx
pipeline_tag: automatic-speech-recognition
tags:
  - automatic-speech-recognition
  - speech-recognition
  - streaming
  - khmer
  - english
  - zipformer
  - transducer
  - onnx
  - khmer-asr
metrics:
  - cer
base_model: {source_repo}
---

# {target_repo}

Streaming **Khmer & English** speech recognition model (24M parameters, ONNX `fp32` + `int8`) packaged for **[khmer-asr v1.0.0](https://github.com/mrryoutchengdev/khmer-asr/releases/tag/v1.0.0)**.

## របៀបប្រើជាមួយ `khmer-asr` (Python)

```bash
pip install khmer-asr
```

```python
from khmer_asr import KhmerASR

asr = KhmerASR()  # uses {target_repo} by default
print(asr.transcribe("clip.wav").text)
```

## ប្រើជាមួយ Web UI

```bash
pip install 'khmer-asr[ui]'
khmer-asr ui
```

## កម្មវិធី Android APK (Offline)

ទាញយក All-in-One Android APK (`v1.0.0`, ភ្ជាប់ម៉ូដែល `int8` Offline រួចស្រាប់)៖

- https://github.com/mrryoutchengdev/khmer-asr/releases/download/v1.0.0/khmer-asr-debug.apk

## Files

- `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx` — quantized `int8` models (fast, compact ~26 MB total; used by Android APK and CPU)
- `encoder.onnx`, `decoder.onnx`, `joiner.onnx` — full precision `fp32` models
- `tokens.txt`, `bpe.model`, `config.json` — vocabulary and model configuration

## License & Attribution

- **License:** Apache License 2.0
- **Attribution:** This repository is an Apache-2.0 mirror of [`{source_repo}`](https://huggingface.co/{source_repo}) from the Kiri ASR project ([`mrrtmob/kiri-asr`](https://github.com/mrrtmob/kiri-asr)). All credit for the original training and weights belongs to the upstream authors. Model weights remain licensed under Apache-2.0.
"""


def download_file(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "khmer-asr-mirror/0.1"})
    part = dst.with_name(dst.name + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, open(part, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    part.replace(dst)


def prepare_bundle(source_repo: str, target_repo: str, out_dir: Path, include_fp32: bool = True) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = [f for f in FILES if include_fp32 or f in REQUIRED_FILES or f in ("bpe.model", "config.json")]
    for name in wanted:
        dst = out_dir / name
        if dst.is_file() and dst.stat().st_size > 0:
            print(f"[skip] {name} ({dst.stat().st_size / (1024 * 1024):.2f} MB)")
            continue
        url = f"https://huggingface.co/{source_repo}/resolve/main/{name}"
        print(f"[download] {name} ...")
        try:
            download_file(url, dst)
            print(f"  OK ({dst.stat().st_size / (1024 * 1024):.2f} MB)")
        except Exception as e:
            if name in REQUIRED_FILES:
                raise RuntimeError(f"Failed to download required file {name}: {e}") from e
            print(f"  [warn] skipped optional {name}: {e}")

    missing = [f for f in REQUIRED_FILES if not (out_dir / f).is_file() or (out_dir / f).stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"Missing required files in {out_dir}: {', '.join(missing)}")

    (out_dir / "README.md").write_text(build_model_card(source_repo, target_repo), encoding="utf-8")
    print(f"[card] Wrote README.md with Apache-2.0 attribution to {source_repo}")
    return out_dir


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Mirror kiritts/kiri-asr-small (Apache-2.0) to your Hugging Face repo")
    p.add_argument("--source", default=SOURCE_REPO, help=f"source HF repo (default: {SOURCE_REPO})")
    p.add_argument("--target", default=DEFAULT_TARGET_REPO, help=f"target HF repo (default: {DEFAULT_TARGET_REPO})")
    p.add_argument("--out-dir", type=Path, default=None, help="local directory for the prepared model bundle")
    p.add_argument("--int8-only", action="store_true", help="only download/upload int8 files (~26 MB)")
    p.add_argument("--download-only", action="store_true", help="download and prepare bundle without uploading")
    p.add_argument("--private", action="store_true", help="create target repo as private")
    args = p.parse_args(argv)

    tmp_ctx = tempfile.TemporaryDirectory(prefix="khmer_asr_hf_") if args.out_dir is None else None
    try:
        out_dir = args.out_dir if args.out_dir is not None else Path(tmp_ctx.name)
        prepare_bundle(args.source, args.target, out_dir, include_fp32=not args.int8_only)

        if args.download_only:
            print(f"\n[done] Complete model bundle ready at: {out_dir}")
            return 0

        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN") or None
        api = HfApi(token=token)
        api.create_repo(args.target, repo_type="model", exist_ok=True, private=args.private)
        print(f"[upload] Uploading {out_dir} -> https://huggingface.co/{args.target} ...")
        api.upload_folder(
            repo_id=args.target,
            repo_type="model",
            folder_path=str(out_dir),
            commit_message=f"Mirror Apache-2.0 ONNX model files from {args.source}",
        )
        print(f"\n[done] Published complete model to: https://huggingface.co/{args.target}")
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
