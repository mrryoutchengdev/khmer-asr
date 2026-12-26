"""Train a streaming Khmer ASR Zipformer Transducer model from JSONL manifests.

Example (GPU):
    python training/train.py \
        --train-manifest data/manifests/train.jsonl \
        --dev-manifest data/manifests/dev.jsonl \
        --tokens data/lang_bpe/tokens.txt \
        --bpe-model data/lang_bpe/bpe.model \
        --preset small --epochs 30 --batch-size 16 --out-dir exp/khmer-asr-small
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from khmer_asr.model.engine import BLANK, load_tokens
from khmer_asr.model.features import SAMPLE_RATE, fbank
from khmer_asr.model.resample import Resampler
from khmer_asr.text import cer

if __package__:
    from .model import KhmerZipformerTransducer, ModelConfig, rnnt_loss
else:
    from model import KhmerZipformerTransducer, ModelConfig, rnnt_loss


class TextEncoder:
    """Encodes normalized Khmer text into token IDs using bpe.model (preferred) or tokens.txt greedy match."""

    def __init__(self, tokens_path: Path, bpe_model: Optional[Path] = None):
        self.tokens = load_tokens(tokens_path)
        self.tok2id = {t: i for i, t in enumerate(self.tokens)}
        self.sp = None
        if bpe_model is not None and bpe_model.is_file():
            try:
                import sentencepiece as spm
                self.sp = spm.SentencePieceProcessor(model_file=str(bpe_model))
            except ImportError:
                pass

    def encode(self, text: str) -> List[int]:
        if self.sp is not None:
            return [i for i in self.sp.encode(text, out_type=int) if i != BLANK]
        # Character fallback (uses U+2581 for spaces)
        ids: List[int] = []
        unk = self.tok2id.get("<unk>", 2)
        for ch in text.replace(" ", "▁"):
            idx = self.tok2id.get(ch, unk)
            if idx != BLANK:
                ids.append(idx)
        return ids

    def decode(self, ids: List[int]) -> str:
        return "".join(self.tokens[i] for i in ids if 0 < i < len(self.tokens)).replace("▁", " ").strip()


def load_fbank(audio_path: str) -> np.ndarray:
    samples, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if sr != SAMPLE_RATE:
        r = Resampler(sr, SAMPLE_RATE)
        mono = np.concatenate([r.feed(mono), r.flush()])
    return fbank(mono)


class ASRDataset(Dataset):
    def __init__(self, manifest_path: Path, encoder: TextEncoder, max_frames: int = 2500):
        self.items: List[Dict] = []
        self.encoder = encoder
        self.max_frames = max_frames
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ids = encoder.encode(rec["text"])
                if ids:
                    rec["_ids"] = ids
                    self.items.append(rec)
        if not self.items:
            raise ValueError(f"No valid training items found in {manifest_path}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, List[int], str]:
        item = self.items[idx]
        feats = load_fbank(item["audio_path"])[: self.max_frames]
        # Ensure minimum 4 frames for 4x subsampling
        if len(feats) < 4:
            feats = np.pad(feats, ((0, 4 - len(feats)), (0, 0)))
        return feats, item["_ids"], item["text"]


def collate_fn(batch: List[Tuple[np.ndarray, List[int], str]]):
    feats_list, ids_list, texts = zip(*batch)
    max_t = max(len(f) for f in feats_list)
    # Round up to a multiple of 4 so subsampling is clean
    max_t = ((max_t + 3) // 4) * 4
    max_u = max(len(y) for y in ids_list)
    B = len(batch)

    feats = torch.zeros((B, max_t, feats_list[0].shape[1]), dtype=torch.float32)
    feat_lens = torch.zeros(B, dtype=torch.int64)
    targets = torch.zeros((B, max_u), dtype=torch.int64)
    target_lens = torch.zeros(B, dtype=torch.int64)

    for i, (f, y) in enumerate(zip(feats_list, ids_list)):
        feats[i, : len(f)] = torch.from_numpy(f)
        feat_lens[i] = max(1, len(f) // 4)
        targets[i, : len(y)] = torch.tensor(y, dtype=torch.int64)
        target_lens[i] = len(y)
    return feats, feat_lens, targets, target_lens, list(texts)


def spec_augment(feats: torch.Tensor, freq_masks: int = 2, time_masks: int = 2, F_max: int = 10, T_max: int = 25):
    x = feats.clone()
    B, T, Freq = x.shape
    for b in range(B):
        for _ in range(freq_masks):
            w = int(torch.randint(0, F_max + 1, (1,)).item())
            if w > 0 and Freq > w:
                f0 = int(torch.randint(0, Freq - w, (1,)).item())
                x[b, :, f0 : f0 + w] = 0.0
        for _ in range(time_masks):
            w = int(torch.randint(0, min(T_max, max(1, T // 5)) + 1, (1,)).item())
            if w > 0 and T > w:
                t0 = int(torch.randint(0, T - w, (1,)).item())
                x[b, t0 : t0 + w, :] = 0.0
    return x


@torch.no_grad()
def greedy_eval_cer(model: KhmerZipformerTransducer, loader: DataLoader, encoder: TextEncoder, device: torch.device) -> float:
    model.eval()
    cers: List[float] = []
    for feats, feat_lens, _, _, texts in loader:
        enc = model.encoder(feats.to(device))        # [B, T_out, D]
        for b in range(enc.size(0)):
            T_b = int(feat_lens[b].item())
            ctx = [0] * (model.cfg.context_size - 1) + [BLANK]
            hyp: List[int] = []
            for t in range(T_b):
                y = torch.tensor([ctx[-model.cfg.context_size :]], dtype=torch.int64, device=device)
                dec = model.decoder(y)
                logits = model.joiner(enc[b, t : t + 1], dec)[0]
                tok = int(logits.argmax().item())
                if tok != BLANK:
                    hyp.append(tok)
                    ctx.append(tok)
            hyp_text = encoder.decode(hyp)
            try:
                cers.append(cer(texts[b], hyp_text))
            except ValueError:
                pass
    return float(np.mean(cers)) if cers else float("nan")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Train Khmer ASR streaming Zipformer transducer")
    p.add_argument("--train-manifest", type=Path, required=True)
    p.add_argument("--dev-manifest", type=Path, default=None)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--bpe-model", type=Path, default=None)
    p.add_argument("--preset", choices=["tiny", "small", "medium"], default="small")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--max-frames", type=int, default=2500)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    p.add_argument("--spec-augment", action="store_true", help="enable SpecAugment during training")
    p.add_argument("--resume", type=Path, default=None, help="resume from a checkpoint (.pt)")
    p.add_argument("--out-dir", type=Path, default=Path("exp/khmer-asr"))
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    text_enc = TextEncoder(args.tokens, args.bpe_model)
    cfg = ModelConfig.preset(args.preset, vocab_size=len(text_enc.tokens))
    model = KhmerZipformerTransducer(cfg).to(device)
    print(f"[train] device={device} preset={args.preset} vocab={cfg.vocab_size} params={model.num_parameters():,}")

    train_ds = ASRDataset(args.train_manifest, text_enc, max_frames=args.max_frames)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=args.num_workers,
    )
    dev_loader = None
    if args.dev_manifest and args.dev_manifest.is_file():
        dev_ds = ASRDataset(args.dev_manifest, text_enc, max_frames=args.max_frames)
        dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, args.grad_accum)))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup = min(args.warmup_steps, max(1, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, total_steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_loss = float("inf")
    best_cer = float("inf")
    if args.resume and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_loss = float(ckpt.get("best_loss", float("inf")))
        best_cer = float(ckpt.get("best_cer", float("inf")))
        print(f"[train] resumed from {args.resume} at epoch {start_epoch}")

    (args.out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (feats, feat_lens, targets, target_lens, _) in enumerate(train_loader, start=1):
            feats = feats.to(device)
            if args.spec_augment:
                feats = spec_augment(feats)
            feat_lens = feat_lens.to(device)
            targets = targets.to(device)
            target_lens = target_lens.to(device)

            # Prepend BLANK to targets for decoder input (length U + 1)
            blanks = torch.full((targets.size(0), 1), BLANK, dtype=torch.int64, device=device)
            y_in = torch.cat([blanks, targets], dim=1)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(feats, y_in)
            with torch.amp.autocast("cuda", enabled=False):
                loss = rnnt_loss(logits.float(), targets, feat_lens, target_lens, blank=BLANK) / max(1, args.grad_accum)

            scaler.scale(loss).backward()
            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                prev_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= prev_scale:
                    scheduler.step()

            step_loss = float(loss.item()) * max(1, args.grad_accum)
            running_loss += step_loss
            n_batches += 1
            if step == 1 or step % 50 == 0 or step == len(train_loader):
                print(
                    f"[epoch {epoch:03d}/{args.epochs}] step {step}/{len(train_loader)}  "
                    f"loss={step_loss:.4f}  avg={running_loss / n_batches:.4f}",
                    flush=True,
                )

        avg_loss = running_loss / max(1, n_batches)
        elapsed = time.perf_counter() - t0
        msg = f"Epoch {epoch:03d}/{args.epochs}  loss={avg_loss:.4f}  lr={scheduler.get_last_lr()[0]:.2e}  ({elapsed:.1f}s)"

        is_best = False
        if avg_loss <= best_loss:
            best_loss = avg_loss
            if dev_loader is None:
                is_best = True
        if dev_loader is not None:
            dev_cer = greedy_eval_cer(model, dev_loader, text_enc, device)
            msg += f"  dev_CER={dev_cer:.2f}%"
            if dev_cer <= best_cer:
                best_cer = dev_cer
                is_best = True

        ckpt_payload = {
            "epoch": epoch,
            "config": cfg.to_dict(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "loss": avg_loss,
            "best_loss": best_loss,
            "best_cer": best_cer,
        }
        torch.save(ckpt_payload, args.out_dir / "last.pt")
        if is_best:
            torch.save(ckpt_payload, args.out_dir / "best.pt")
        print(msg)

    print(f"[train] finished. Best checkpoint saved to {args.out_dir / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
