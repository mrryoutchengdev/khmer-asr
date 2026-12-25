"""Train a Khmer SentencePiece BPE tokenizer and export Khmer ASR `tokens.txt` + `bpe.model`.

Guarantees token ID 0 is `<blk>` (blank), matching `khmer_asr.model.engine.BLANK = 0`.
If `sentencepiece` is unavailable, falls back to a clean character-level tokenizer
so unit tests / smoke tests still work out of the box.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple


def read_texts(manifest_path: Path) -> List[str]:
    texts: List[str] = []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            t = (item.get("text") or "").strip()
            if t:
                texts.append(t)
    return texts


def _script_stats(tokens: List[str]) -> Tuple[int, int]:
    real = [t for t in tokens if not (len(t) >= 3 and t.startswith("<") and t.endswith(">"))]
    km = sum(1 for t in real if any("\u1780" <= ch <= "\u17ff" or "\u19e0" <= ch <= "\u19ff" for ch in t))
    latin = sum(1 for t in real if any("a" <= ch <= "z" or "A" <= ch <= "Z" for ch in t))
    return km, latin


def train_bpe(
    manifest_path: Path,
    out_dir: Path,
    vocab_size: int = 600,
    model_type: str = "bpe",
    character_coverage: float = 0.9995,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    texts = read_texts(manifest_path)
    if not texts:
        raise ValueError(f"No transcripts found in {manifest_path}")

    corpus_path = out_dir / "corpus.txt"
    corpus_path.write_text("\n".join(texts) + "\n", encoding="utf-8")

    tokens_path = out_dir / "tokens.txt"
    try:
        import sentencepiece as spm
    except ImportError:
        # Pure-Python character fallback (useful for quick smoke tests without sentencepiece)
        print("[tokenizer] sentencepiece not installed; generating character-level tokens.txt fallback.")
        chars = sorted({ch for t in texts for ch in t if ch != " "})
        vocab = ["<blk>", "<sos/eos>", "<unk>", "▁"] + chars
        tokens_path.write_text("".join(f"{tok} {i}\n" for i, tok in enumerate(vocab)), encoding="utf-8")
        km, latin = _script_stats(vocab)
        print(f"[tokenizer] Wrote {len(vocab)} tokens (km={km}, latin={latin}) -> {tokens_path}")
        return tokens_path

    # Cap vocab_size automatically for tiny smoke-test corpora
    unique_chars = len({ch for t in texts for ch in t})
    effective_vocab = min(vocab_size, max(32, unique_chars * 4 + 16))
    prefix = str(out_dir / "bpe")
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=prefix,
        vocab_size=effective_vocab,
        model_type=model_type,
        character_coverage=character_coverage,
        pad_id=0,
        pad_piece="<blk>",
        bos_id=1,
        bos_piece="<sos/eos>",
        eos_id=-1,
        unk_id=2,
        unk_piece="<unk>",
        user_defined_symbols=[],
        hard_vocab_limit=False,
    )
    sp = spm.SentencePieceProcessor(model_file=f"{prefix}.model")
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    lines = [f"{p} {i}" for i, p in enumerate(pieces)]
    tokens_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    km, latin = _script_stats(pieces)
    print(f"[tokenizer] Trained {model_type} tokenizer: {len(pieces)} tokens (km={km}, latin={latin}) -> {tokens_path}")
    return tokens_path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Train Khmer-primary (+ optional English) tokenizer and export tokens.txt")
    p.add_argument("--manifest", type=Path, required=True, help="train.jsonl manifest")
    p.add_argument("--out-dir", type=Path, default=Path("data/lang_bpe"), help="output directory")
    p.add_argument("--vocab-size", type=int, default=600, help="target BPE vocabulary size (default: 600)")
    p.add_argument("--model-type", choices=["bpe", "unigram"], default="bpe")
    p.add_argument("--character-coverage", type=float, default=0.9995)
    args = p.parse_args(argv)
    train_bpe(args.manifest, args.out_dir, args.vocab_size, args.model_type, args.character_coverage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
