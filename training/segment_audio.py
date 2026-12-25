"""Slice long audio files (e.g., YouTube downloads) using SRT/VTT subtitles into JSONL manifests."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf

from khmer_asr.text import normalize_text

_TIME_RE = re.compile(r"(\d+):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d+):(\d{2}):(\d{2})[,.](\d{3})")


def _to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_subtitles(sub_path: Path) -> List[Tuple[float, float, str]]:
    """Parse SRT or WebVTT cue intervals and text."""
    raw = sub_path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"\r?\n\r?\n+", raw.strip())
    cues: List[Tuple[float, float, str]] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        match = None
        text_start = 0
        for i, ln in enumerate(lines):
            m = _TIME_RE.search(ln)
            if m:
                match = m
                text_start = i + 1
                break
        if not match:
            continue
        start = _to_sec(*match.groups()[:4])
        end = _to_sec(*match.groups()[4:])
        text = " ".join(re.sub(r"<[^>]+>", "", ln) for ln in lines[text_start:])
        text = normalize_text(text)
        if end > start and text:
            cues.append((start, end, text))
    return cues


def segment_audio(
    audio_path: Path,
    sub_path: Path,
    out_dir: Path,
    min_dur: float = 0.5,
    max_dur: float = 20.0,
    padding_s: float = 0.1,
) -> Path:
    clips_dir = out_dir / "clips" / audio_path.stem
    clips_dir.mkdir(parents=True, exist_ok=True)
    samples, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    total_s = len(mono) / sr

    cues = parse_subtitles(sub_path)
    manifest_path = out_dir / f"{audio_path.stem}.jsonl"
    kept = 0
    with open(manifest_path, "w", encoding="utf-8") as f:
        for i, (start, end, text) in enumerate(cues):
            s = max(0.0, start - padding_s)
            e = min(total_s, end + padding_s)
            dur = e - s
            if dur < min_dur or dur > max_dur:
                continue
            seg = mono[int(s * sr) : int(e * sr)]
            clip_path = clips_dir / f"{audio_path.stem}_{i:05d}.wav"
            sf.write(str(clip_path), np.ascontiguousarray(seg), sr)
            rec = {
                "audio_path": str(clip_path.resolve()),
                "text": text,
                "duration": round(dur, 4),
                "source": f"youtube:{audio_path.stem}",
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    print(f"[segment] {audio_path.name}: wrote {kept} clips -> {manifest_path}")
    return manifest_path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Segment long audio/YouTube files with SRT/VTT subtitles")
    p.add_argument("--audio", type=Path, required=True, help="long audio file (wav/flac/mp3)")
    p.add_argument("--subtitles", type=Path, required=True, help="matching .srt or .vtt file")
    p.add_argument("--out-dir", type=Path, default=Path("data/youtube_clips"))
    p.add_argument("--min-duration", type=float, default=0.5)
    p.add_argument("--max-duration", type=float, default=20.0)
    p.add_argument("--padding", type=float, default=0.1)
    args = p.parse_args(argv)
    segment_audio(args.audio, args.subtitles, args.out_dir, args.min_duration, args.max_duration, args.padding)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
