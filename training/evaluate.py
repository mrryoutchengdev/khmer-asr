"""Evaluate an exported Khmer ASR ONNX model on a JSONL test manifest."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from khmer_asr import KhmerASR, cer


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Evaluate a Khmer ASR model on a JSONL manifest")
    p.add_argument("--model", required=True, help="local model directory or Hugging Face repo id")
    p.add_argument("--manifest", type=Path, required=True, help="test.jsonl manifest")
    p.add_argument("--precision", choices=["fp32", "int8"], default="fp32")
    p.add_argument("--decoding-method", choices=["greedy_search", "modified_beam_search"], default="greedy_search")
    p.add_argument("--blank-penalty", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--show-samples", type=int, default=5)
    p.add_argument("--out-json", type=Path, default=None, help="optional summary JSON output path")
    args = p.parse_args(argv)

    asr = KhmerASR(
        args.model,
        precision=args.precision,
        decoding_method=args.decoding_method,
        blank_penalty=args.blank_penalty,
        num_threads=args.threads,
    )

    all_cers: List[float] = []
    by_source: Dict[str, List[float]] = defaultdict(list)
    by_lang: Dict[str, List[float]] = defaultdict(list)
    total_dur = 0.0
    total_elapsed = 0.0
    samples: List[Dict] = []

    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            res = asr.transcribe(item["audio_path"])
            total_dur += res.duration
            total_elapsed += res.elapsed
            try:
                c = cer(item["text"], res.text)
            except ValueError:
                continue
            all_cers.append(c)
            by_source[item.get("source", "unknown")].append(c)
            by_lang[item.get("lang", "km")].append(c)
            if len(samples) < args.show_samples:
                samples.append({"ref": item["text"], "hyp": res.text, "lang": item.get("lang", "km"), "cer": round(c, 2)})

    mean_cer = float(np.mean(all_cers)) if all_cers else float("nan")
    rtf = total_elapsed / total_dur if total_dur > 0 else float("nan")
    print(f"Evaluated {len(all_cers)} clips ({total_dur / 60:.1f} min) · CER={mean_cer:.2f}% · RTF={rtf:.3f}x")
    if len(by_lang) > 1 or "km" not in by_lang:
        print("By language:")
        for lg, vals in sorted(by_lang.items()):
            print(f"  - {lg}: {len(vals)} clips · CER={float(np.mean(vals)):.2f}%")
    print("By source:")
    for src, vals in sorted(by_source.items()):
        print(f"  - {src}: {len(vals)} clips · CER={float(np.mean(vals)):.2f}%")
    if samples:
        print("\nSample predictions:")
        for s in samples:
            print(f"  [CER {s['cer']:5.1f}%] REF: {s['ref']}")
            print(f"               HYP: {s['hyp']}")

    if args.out_json:
        summary = {
            "model": str(args.model),
            "precision": args.precision,
            "decoding_method": args.decoding_method,
            "blank_penalty": args.blank_penalty,
            "clips": len(all_cers),
            "duration_s": round(total_dur, 2),
            "rtf": round(rtf, 4),
            "cer": round(mean_cer, 3),
            "by_lang": {k: round(float(np.mean(v)), 3) for k, v in sorted(by_lang.items())},
            "by_source": {k: round(float(np.mean(v)), 3) for k, v in sorted(by_source.items())},
            "samples": samples,
        }
        args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation report to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
