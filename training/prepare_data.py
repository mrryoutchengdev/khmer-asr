"""Prepare unified Khmer-primary (+ optional English) ASR JSONL manifests for Khmer ASR training.

Supported sources:
  1. openslr42  -- OpenSLR-42 Khmer speech corpus (downloads automatically or reads --openslr42-dir)
  2. fleurs     -- Google FLEURS Khmer (km_kh) via Hugging Face Hub
  3. fleurs-en  -- Google FLEURS English (en_us) via Hugging Face Hub (secondary language, balanced with --en-ratio)
  4. custom     -- Any CSV/TSV file with (audio_path, text) columns + optional --audio-root
  5. manifest   -- Existing JSONL manifests (e.g., YouTube/subtitle-segmented clips)

Output format (one JSON object per line):
  {"audio_path": "/abs/or/rel/path.wav", "text": "...", "duration": 3.42, "source": "openslr42", "lang": "km", "split": "train"}
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import tarfile
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import soundfile as sf

from khmer_asr.text import normalize_text

OPENSLR42_URL = "https://www.openslr.org/resources/42/km_kh_male.zip"
OPENSLR42_MIRRORS = (
    "https://openslr.elda.org/resources/42/km_kh_male.zip",
    "https://openslr.trmal.net/resources/42/km_kh_male.zip",
    OPENSLR42_URL,
    "https://openslr.magicdatatech.com/resources/42/km_kh_male.zip",
)


def detect_lang(text: str) -> str:
    """Classify normalized transcript script as 'km' (Khmer), 'en' (Latin), or 'mixed'."""
    has_km = any("\u1780" <= ch <= "\u17ff" or "\u19e0" <= ch <= "\u19ff" for ch in text)
    has_latin = any("a" <= ch <= "z" or "A" <= ch <= "Z" for ch in text)
    if has_km and has_latin:
        return "mixed"
    if has_km:
        return "km"
    if has_latin:
        return "en"
    return "km"


def audio_duration(path: Path) -> Optional[float]:
    try:
        info = sf.info(str(path))
        return float(info.duration) if info.duration > 0 else None
    except Exception:
        return None


def _keep_record(
    audio_path: Path,
    raw_text: str,
    source: str,
    min_dur: float,
    max_dur: float,
    split: Optional[str] = None,
    lang: Optional[str] = None,
) -> Optional[Dict]:
    if not audio_path.is_file():
        return None
    text = normalize_text(raw_text)
    if not text:
        return None
    dur = audio_duration(audio_path)
    if dur is None or dur < min_dur or dur > max_dur:
        return None
    rec = {
        "audio_path": str(audio_path.resolve()),
        "text": text,
        "duration": round(dur, 4),
        "source": source,
        "lang": lang or detect_lang(text),
    }
    if split:
        rec["split"] = split
    return rec


def prepare_custom(
    table_path: Path,
    audio_root: Optional[Path],
    source_name: str,
    min_dur: float,
    max_dur: float,
    audio_col: str = "audio_path",
    text_col: str = "text",
) -> List[Dict]:
    """Read a CSV/TSV file with audio paths and Khmer transcripts."""
    delimiter = "\t" if table_path.suffix.lower() in (".tsv", ".txt") else ","
    records: List[Dict] = []
    with open(table_path, encoding="utf-8-sig", newline="") as f:
        sample = f.read(2048)
        f.seek(0)
        lines = sample.splitlines()
        if not lines:
            return []
        has_header = any(k in lines[0].lower() for k in ("audio", "path", "file", "text", "transcript"))
        if has_header:
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                ap = (row.get(audio_col) or row.get("path") or row.get("file") or row.get("audio") or "").strip()
                tx = (row.get(text_col) or row.get("transcript") or row.get("sentence") or "").strip()
                if not ap or not tx:
                    continue
                p = Path(ap)
                if not p.is_absolute() and audio_root is not None:
                    p = audio_root / p
                elif not p.is_absolute():
                    p = table_path.parent / p
                rec = _keep_record(p, tx, source_name, min_dur, max_dur)
                if rec:
                    records.append(rec)
        else:
            reader = csv.reader(f, delimiter=delimiter)
            for row in reader:
                if len(row) < 2:
                    continue
                ap, tx = row[0].strip(), row[1].strip()
                p = Path(ap)
                if not p.is_absolute() and audio_root is not None:
                    p = audio_root / p
                elif not p.is_absolute():
                    p = table_path.parent / p
                rec = _keep_record(p, tx, source_name, min_dur, max_dur)
                if rec:
                    records.append(rec)
    return records


def prepare_manifest(
    manifest_paths: Iterable[Path],
    source_name: str,
    min_dur: float,
    max_dur: float,
) -> List[Dict]:
    """Ingest existing JSONL manifests (supports Khmer ASR, Lhotse-lite, or YouTube clip manifests)."""
    records: List[Dict] = []
    for mp in manifest_paths:
        with open(mp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                ap = item.get("audio_path") or item.get("audio") or item.get("path")
                sups = item.get("supervisions") or []
                tx = item.get("text") or item.get("transcript") or (sups[0].get("text") if sups else None)
                if not ap or not tx:
                    continue
                p = Path(ap)
                if not p.is_absolute():
                    p = mp.parent / p
                rec = _keep_record(p, tx, item.get("source") or source_name, min_dur, max_dur, split=item.get("split"))
                if rec:
                    records.append(rec)
    return records


def _is_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _download_verified(
    urls: Iterable[str],
    dst: Path,
    validator: Callable[[Path], bool],
    label: str,
) -> Path:
    """Download atomically to ``dst.part``, validate it, and try fallback URLs if a mirror fails."""
    if dst.is_file():
        if validator(dst):
            return dst
        print(f"[{label}] Removing corrupted/incomplete cache file: {dst}")
        dst.unlink(missing_ok=True)

    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    errors: List[str] = []
    for url in urls:
        part.unlink(missing_ok=True)
        print(f"[{label}] Downloading {url} ...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; khmer-asr/0.1)"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                last_pct = -10
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if total > 0:
                        pct = int(done * 100 / total)
                        if pct >= last_pct + 20 or pct == 100:
                            last_pct = pct
                            print(f"[{label}]   {pct}% ({done / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MiB)")
            if not validator(part):
                raise ValueError(f"Downloaded file failed integrity check ({part.stat().st_size} bytes)")
            part.replace(dst)
            return dst
        except Exception as e:
            part.unlink(missing_ok=True)
            errors.append(f"{url}: {e}")
            print(f"[{label}] Failed from {url} ({e}); trying next mirror ...")

    raise RuntimeError(f"[{label}] All download URLs failed:\n  - " + "\n  - ".join(errors))


def prepare_openslr42(
    out_dir: Path,
    local_dir: Optional[Path],
    min_dur: float,
    max_dur: float,
) -> List[Dict]:
    """Download/parse OpenSLR-42 Khmer corpus (`line_index.tsv` + `wavs/`)."""
    if local_dir is None:
        dl_dir = out_dir / "downloads" / "openslr42"
        dl_dir.mkdir(parents=True, exist_ok=True)
        zip_path = dl_dir / "km_kh_male.zip"
        _download_verified(OPENSLR42_MIRRORS, zip_path, zipfile.is_zipfile, "openslr42")
        extract_dir = dl_dir / "extracted"
        if not extract_dir.exists() or not any(extract_dir.rglob("line_index.tsv")):
            print(f"[openslr42] Extracting to {extract_dir} ...")
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(extract_dir)
        local_dir = extract_dir

    # Locate line_index.tsv inside local_dir
    index_files = sorted(local_dir.rglob("line_index.tsv"))
    if not index_files:
        raise FileNotFoundError(f"Could not find line_index.tsv under {local_dir}")

    records: List[Dict] = []
    for idx_file in index_files:
        wav_dir = idx_file.parent / "wavs"
        with open(idx_file, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                utt_id = parts[0].strip()
                text = parts[-1].strip()
                candidates = [
                    wav_dir / f"{utt_id}.wav",
                    idx_file.parent / f"{utt_id}.wav",
                ]
                audio_path = next((c for c in candidates if c.is_file()), None)
                if audio_path is None:
                    continue
                rec = _keep_record(audio_path, text, "openslr42", min_dur, max_dur)
                if rec:
                    records.append(rec)
    return records


def prepare_fleurs(
    out_dir: Path,
    min_dur: float,
    max_dur: float,
    splits: Tuple[str, ...] = ("train", "validation", "test"),
    lang: str = "km_kh",
    source_name: str = "fleurs",
    lang_tag: str = "km",
) -> List[Dict]:
    """Download Google FLEURS (`km_kh` or `en_us`) directly from Hugging Face Hub tarballs + TSVs.

    Avoids deprecated `trust_remote_code=True` in newer `datasets` releases.
    """
    base = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{lang}"
    wav_root = out_dir / "downloads" / f"fleurs_{lang}"
    records: List[Dict] = []
    for split in splits:
        hf_split = "dev" if split == "validation" else split
        split_dir = wav_root / hf_split
        split_dir.mkdir(parents=True, exist_ok=True)
        tsv_path = wav_root / f"{hf_split}.tsv"
        tar_path = wav_root / f"{hf_split}.tar.gz"
        _download_verified([f"{base}/{hf_split}.tsv"], tsv_path, _is_nonempty_file, source_name)
        _download_verified([f"{base}/audio/{hf_split}.tar.gz"], tar_path, tarfile.is_tarfile, source_name)
        if not any(split_dir.rglob("*.wav")):
            print(f"[{source_name}] Extracting {tar_path.name} ...")
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(split_dir)

        wav_map = {p.name: p for p in split_dir.rglob("*.wav")}
        with open(tsv_path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                wav_name = parts[1].strip()
                text = parts[3].strip() or parts[2].strip()
                wav_path = wav_map.get(wav_name)
                if wav_path is None:
                    continue
                rec = _keep_record(wav_path, text, source_name, min_dur, max_dur, split=hf_split, lang=lang_tag)
                if rec:
                    records.append(rec)
    return records


def balance_english_records(
    km_records: List[Dict],
    en_records: List[Dict],
    en_ratio: float,
    seed: int = 42,
) -> List[Dict]:
    """Subsample English clips so Khmer remains the primary language by total duration.

    `en_ratio` is the max English duration as a fraction of Khmer duration
    (e.g. 0.25 means up to ~20% English / ~80% Khmer overall).
    If there are no Khmer records yet, all English records are kept.
    """
    if not en_records or not km_records:
        return list(en_records)
    if en_ratio <= 0:
        return []

    km_total_s = sum(r["duration"] for r in km_records)
    en_total_s = sum(r["duration"] for r in en_records)
    target_total_s = km_total_s * en_ratio
    if en_total_s <= target_total_s:
        return list(en_records)

    by_split: Dict[str, List[Dict]] = defaultdict(list)
    for r in en_records:
        by_split[r.get("split") or "unassigned"].append(r)

    rng = random.Random(seed)
    kept: List[Dict] = []
    for sp in sorted(by_split):
        group = list(by_split[sp])
        rng.shuffle(group)
        group_s = sum(r["duration"] for r in group)
        sp_target_s = target_total_s * (group_s / en_total_s) if en_total_s > 0 else 0.0
        acc = 0.0
        for r in group:
            if acc >= sp_target_s and acc > 0:
                break
            kept.append(r)
            acc += r["duration"]
    return kept


def split_records(
    records: List[Dict],
    dev_ratio: float,
    test_ratio: float,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Respect pre-assigned splits where present; deterministically split the rest."""
    train, dev, test, unassigned = [], [], [], []
    for r in records:
        sp = r.get("split")
        if sp == "train":
            train.append(r)
        elif sp in ("dev", "val", "validation"):
            r["split"] = "dev"
            dev.append(r)
        elif sp == "test":
            test.append(r)
        else:
            unassigned.append(r)

    rng = random.Random(seed)
    rng.shuffle(unassigned)
    n = len(unassigned)
    n_test = int(round(n * test_ratio))
    n_dev = int(round(n * dev_ratio))
    if n >= 3:
        n_test = max(1, n_test) if test_ratio > 0 else 0
        n_dev = max(1, n_dev) if dev_ratio > 0 else 0
    for r in unassigned[:n_test]:
        r["split"] = "test"
        test.append(r)
    for r in unassigned[n_test : n_test + n_dev]:
        r["split"] = "dev"
        dev.append(r)
    for r in unassigned[n_test + n_dev :]:
        r["split"] = "train"
        train.append(r)
    return train, dev, test


def write_jsonl(path: Path, records: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Prepare unified Khmer-primary (+ optional English) ASR JSONL manifests")
    p.add_argument("--out-dir", type=Path, default=Path("data/manifests"), help="output directory for JSONL manifests")
    p.add_argument("--openslr42", action="store_true", help="include OpenSLR-42 Khmer corpus")
    p.add_argument("--openslr42-dir", type=Path, default=None, help="use an already extracted OpenSLR-42 directory")
    p.add_argument("--fleurs", action="store_true", help="include Google FLEURS Khmer (km_kh)")
    p.add_argument("--fleurs-en", action="store_true", help="include Google FLEURS English (en_us) as secondary language")
    p.add_argument("--en-ratio", type=float, default=0.25,
                   help="max English duration relative to Khmer duration when --fleurs-en is used (default: 0.25 => ~80%% km / ~20%% en)")
    p.add_argument("--custom", type=Path, action="append", default=[], help="CSV/TSV file with audio_path,text columns")
    p.add_argument("--audio-root", type=Path, default=None, help="base directory for relative paths in --custom")
    p.add_argument("--manifest", type=Path, action="append", default=[], help="existing JSONL manifest(s) (e.g. YouTube clips)")
    p.add_argument("--min-duration", type=float, default=0.5, help="minimum clip length in seconds")
    p.add_argument("--max-duration", type=float, default=25.0, help="maximum clip length in seconds")
    p.add_argument("--dev-ratio", type=float, default=0.05)
    p.add_argument("--test-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    all_records: List[Dict] = []
    if args.openslr42 or args.openslr42_dir:
        recs = prepare_openslr42(args.out_dir, args.openslr42_dir, args.min_duration, args.max_duration)
        print(f"[openslr42] kept {len(recs)} clips ({sum(r['duration'] for r in recs) / 3600:.2f} h)")
        all_records.extend(recs)

    if args.fleurs:
        recs = prepare_fleurs(args.out_dir, args.min_duration, args.max_duration, lang="km_kh", source_name="fleurs", lang_tag="km")
        print(f"[fleurs:km] kept {len(recs)} clips ({sum(r['duration'] for r in recs) / 3600:.2f} h)")
        all_records.extend(recs)

    for cpath in args.custom:
        recs = prepare_custom(cpath, args.audio_root, f"custom:{cpath.stem}", args.min_duration, args.max_duration)
        print(f"[custom:{cpath.name}] kept {len(recs)} clips ({sum(r['duration'] for r in recs) / 3600:.2f} h)")
        all_records.extend(recs)

    if args.manifest:
        recs = prepare_manifest(args.manifest, "manifest", args.min_duration, args.max_duration)
        print(f"[manifest] kept {len(recs)} clips ({sum(r['duration'] for r in recs) / 3600:.2f} h)")
        all_records.extend(recs)

    if args.fleurs_en:
        en_raw = prepare_fleurs(args.out_dir, args.min_duration, args.max_duration, lang="en_us", source_name="fleurs_en", lang_tag="en")
        en_kept = balance_english_records(all_records, en_raw, args.en_ratio, args.seed)
        print(f"[fleurs:en] kept {len(en_kept)}/{len(en_raw)} clips ({sum(r['duration'] for r in en_kept) / 3600:.2f} h, en_ratio={args.en_ratio})")
        all_records.extend(en_kept)

    if not all_records:
        print("No records collected. Pass --openslr42, --fleurs, --fleurs-en, --custom, or --manifest.")
        return 1

    train, dev, test = split_records(all_records, args.dev_ratio, args.test_ratio, args.seed)
    write_jsonl(args.out_dir / "train.jsonl", train)
    write_jsonl(args.out_dir / "dev.jsonl", dev)
    write_jsonl(args.out_dir / "test.jsonl", test)

    total_h = sum(r["duration"] for r in all_records) / 3600
    print(f"Done! Wrote manifests to {args.out_dir} (total {len(all_records)} clips, {total_h:.2f} h):")
    print(f"  train: {len(train)} clips ({sum(r['duration'] for r in train) / 3600:.2f} h)")
    print(f"  dev:   {len(dev)} clips ({sum(r['duration'] for r in dev) / 3600:.2f} h)")
    print(f"  test:  {len(test)} clips ({sum(r['duration'] for r in test) / 3600:.2f} h)")
    by_lang: Dict[str, List[Dict]] = defaultdict(list)
    for r in all_records:
        by_lang[r.get("lang", "km")].append(r)
    print("By language:")
    for lg in sorted(by_lang):
        hrs = sum(r["duration"] for r in by_lang[lg]) / 3600
        pct = 100.0 * hrs / total_h if total_h > 0 else 0.0
        print(f"  {lg:5s}: {len(by_lang[lg])} clips ({hrs:.2f} h, {pct:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
