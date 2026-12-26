"""Streaming causal Conformer/Zipformer-style Transducer model for Khmer ASR.

Designed to export directly to the three ONNX files expected by `khmer_asr.model.engine`:
  - `encoder.onnx`  (inputs: `x`, `cached_*`; outputs: `encoder_out`, `new_cached_*`;
                     custom metadata: `T`, `decode_chunk_len`)
  - `decoder.onnx`  (input: `y` [B, context_size] int64; output: `decoder_out` [B, joiner_dim])
  - `joiner.onnx`   (inputs: `encoder_out`, `decoder_out`; output: `logit` [B, vocab_size])

Subsampling factor is 4x (10 ms log-mel frames -> 40 ms encoder frames), matching
`khmer_asr.model.engine.FRAME_SECONDS = 0.04`.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 500
    num_mels: int = 80
    d_model: int = 256
    n_heads: int = 4
    num_layers: int = 8
    ff_dim: int = 1024
    conv_kernel: int = 15
    dropout: float = 0.1
    context_size: int = 2
    decoder_dim: int = 256
    joiner_dim: int = 256
    chunk_frames: int = 32     # 320 ms per chunk -> 8 encoder frames (40 ms each)
    left_context: int = 128    # past encoder frames kept in KV cache (~5.12 s)

    @classmethod
    def preset(cls, name: str, vocab_size: int) -> "ModelConfig":
        if name == "tiny":
            return cls(
                vocab_size=vocab_size, d_model=64, n_heads=2, num_layers=2,
                ff_dim=128, conv_kernel=7, dropout=0.05, decoder_dim=64,
                joiner_dim=64, chunk_frames=32, left_context=64,
            )
        if name == "small":
            # ~24M-class streaming target for Khmer (good on T4/L4/A100 GPU)
            return cls(
                vocab_size=vocab_size, d_model=256, n_heads=4, num_layers=12,
                ff_dim=1024, conv_kernel=15, dropout=0.1, decoder_dim=512,
                joiner_dim=512, chunk_frames=32, left_context=128,
            )
        if name == "medium":
            return cls(
                vocab_size=vocab_size, d_model=384, n_heads=6, num_layers=16,
                ff_dim=1536, conv_kernel=15, dropout=0.1, decoder_dim=512,
                joiner_dim=512, chunk_frames=32, left_context=128,
            )
        raise ValueError(f"Unknown model preset {name!r} (expected 'tiny', 'small', or 'medium')")

    def to_dict(self) -> Dict:
        return asdict(self)


class CausalSubsampling(nn.Module):
    """Two causal stride-2 Conv1d layers over time: 10 ms fbank -> 40 ms encoder frames."""

    def __init__(self, in_dim: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, d_model, kernel_size=3, stride=2, padding=0)
        self.norm1 = nn.LayerNorm(d_model)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=0)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Full-sequence forward: x [B, T, in_dim] -> [B, T // 4, d_model]."""
        h = x.transpose(1, 2)                        # [B, in_dim, T]
        h = F.pad(h, (1, 0))                         # causal left pad (kernel 3, stride 2 -> (T+1-3)//2+1 = T//2)
        h = self.conv1(h)
        h = F.silu(self.norm1(h.transpose(1, 2))).transpose(1, 2)
        h = F.pad(h, (1, 0))
        h = self.conv2(h)
        h = self.drop(F.silu(self.norm2(h.transpose(1, 2))))
        return h

    def forward_chunk(
        self,
        x: torch.Tensor,
        c1: torch.Tensor,
        c2: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact streaming forward: x [B, chunk, in_dim], c1 [B, in_dim, 1], c2 [B, d_model, 1]."""
        h1 = torch.cat([c1, x.transpose(1, 2)], dim=2)
        new_c1 = h1[:, :, -1:]
        y1 = self.conv1(h1)
        y1 = F.silu(self.norm1(y1.transpose(1, 2))).transpose(1, 2)

        h2 = torch.cat([c2, y1], dim=2)
        new_c2 = h2[:, :, -1:]
        y2 = self.conv2(h2)
        y2 = F.silu(self.norm2(y2.transpose(1, 2)))
        return y2, new_c1, new_c2


class CausalConvModule(nn.Module):
    """Streaming-friendly depthwise separable convolution block."""

    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.1):
        super().__init__()
        self.kernel_size = kernel_size
        self.pad_len = kernel_size - 1
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * 2)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model, padding=0)
        self.dw_norm = nn.LayerNorm(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw1(self.norm(x))
        a, b = h.chunk(2, dim=-1)
        h = (a * torch.sigmoid(b)).transpose(1, 2)
        h = F.pad(h, (self.pad_len, 0))
        h = self.dw(h).transpose(1, 2)
        h = F.silu(self.dw_norm(h))
        return self.drop(self.pw2(h))

    def forward_chunk(self, x: torch.Tensor, cache: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.pw1(self.norm(x))
        a, b = h.chunk(2, dim=-1)
        h = (a * torch.sigmoid(b)).transpose(1, 2)   # [B, D, C]
        h_cat = torch.cat([cache, h], dim=2)         # [B, D, pad_len + C]
        new_cache = h_cat[:, :, -self.pad_len :]
        y = self.dw(h_cat).transpose(1, 2)
        y = F.silu(self.dw_norm(y))
        return self.pw2(y), new_cache


class StreamingEncoderLayer(nn.Module):
    """Macaron-style causal Conformer/Zipformer layer with explicit KV & conv cache."""

    def __init__(self, d_model: int, n_heads: int, ff_dim: int, conv_kernel: int, left_context: int, dropout: float):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.left_context = left_context
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.ff1_norm = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout),
        )

        self.attn_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        self.conv = CausalConvModule(d_model, kernel_size=conv_kernel, dropout=dropout)

        self.ff2_norm = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model), nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def _causal_mask(
        self,
        q_len: int,
        kv_len: int,
        device: torch.device,
        dtype: torch.dtype,
        valid_cache: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Query i (aligned to the right end of kv) can attend to keys j <= (kv_len - q_len) + i
        q_pos = torch.arange(q_len, device=device)[:, None] + (kv_len - q_len)
        k_pos = torch.arange(kv_len, device=device)[None, :]
        # Limit lookback to left_context
        allowed = (k_pos <= q_pos) & (q_pos - k_pos <= self.left_context)
        if valid_cache is not None:
            cache_len = kv_len - q_len
            first_valid = torch.clamp(cache_len - valid_cache, min=0)
            allowed = allowed & (k_pos >= first_valid)
        mask = torch.zeros((q_len, kv_len), device=device, dtype=dtype)
        return mask.masked_fill(~allowed, -1e4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        x = x + 0.5 * self.ff1(self.ff1_norm(x))

        h = self.attn_norm(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores + self._causal_mask(T, T, x.device, scores.dtype)
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, self.d_model)
        x = x + self.attn_drop(self.o_proj(ctx))

        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.final_norm(x)

    def forward_chunk(
        self,
        x: torch.Tensor,
        cached_k: torch.Tensor,
        cached_v: torch.Tensor,
        cached_conv: torch.Tensor,
        valid_cache: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, _ = x.shape
        x = x + 0.5 * self.ff1(self.ff1_norm(x))

        h = self.attn_norm(x)
        q = self.q_proj(h).view(B, C, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, C, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, C, self.n_heads, self.head_dim).transpose(1, 2)

        k_cat = torch.cat([cached_k, k], dim=2)      # [B, H, L + C, D]
        v_cat = torch.cat([cached_v, v], dim=2)
        new_k = k_cat[:, :, -self.left_context :, :]
        new_v = v_cat[:, :, -self.left_context :, :]

        scores = torch.matmul(q, k_cat.transpose(-2, -1)) * self.scale
        scores = scores + self._causal_mask(C, k_cat.shape[2], x.device, scores.dtype, valid_cache=valid_cache)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v_cat).transpose(1, 2).contiguous().view(B, C, self.d_model)
        x = x + self.o_proj(ctx)

        conv_out, new_conv = self.conv.forward_chunk(x, cached_conv)
        x = x + conv_out
        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.final_norm(x), new_k, new_v, new_conv


class KhmerEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.sub = CausalSubsampling(cfg.num_mels, cfg.d_model, cfg.dropout)
        self.layers = nn.ModuleList([
            StreamingEncoderLayer(
                d_model=cfg.d_model, n_heads=cfg.n_heads, ff_dim=cfg.ff_dim,
                conv_kernel=cfg.conv_kernel, left_context=cfg.left_context, dropout=cfg.dropout,
            )
            for _ in range(cfg.num_layers)
        ])
        self.out_proj = nn.Linear(cfg.d_model, cfg.joiner_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, 80] -> [B, T // 4, joiner_dim]."""
        h = self.sub(x)
        for layer in self.layers:
            h = layer(h)
        return self.out_proj(h)


class StatelessDecoder(nn.Module):
    """Stateless prediction network over the last `context_size` tokens.

    Padding IDs (`-1`, passed by `khmer_asr.model.engine` at stream start) are clamped to `0` (`<blk>`).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.context_size = cfg.context_size
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.decoder_dim)
        self.conv = nn.Conv1d(
            cfg.decoder_dim, cfg.decoder_dim,
            kernel_size=cfg.context_size, groups=cfg.decoder_dim, padding=0,
        )
        self.proj = nn.Linear(cfg.decoder_dim, cfg.joiner_dim)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """y: [B, context_size] int64 -> [B, joiner_dim]."""
        safe_y = torch.clamp(y, min=0)
        e = self.embedding(safe_y).transpose(1, 2)   # [B, D, context_size]
        h = self.conv(e).squeeze(-1)                 # [B, D]
        return self.proj(h)

    def forward_sequence(self, y_seq: torch.Tensor) -> torch.Tensor:
        """Training helper: y_seq [B, U] (already prepended with blank) -> [B, U, joiner_dim]."""
        # Pad left with (context_size - 1) zeros (blank)
        pad = torch.zeros((y_seq.size(0), self.context_size - 1), dtype=y_seq.dtype, device=y_seq.device)
        y_pad = torch.cat([pad, y_seq], dim=1)
        e = self.embedding(torch.clamp(y_pad, min=0)).transpose(1, 2)
        h = self.conv(e).transpose(1, 2)             # [B, U, D]
        return self.proj(h)


class Joiner(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.enc_proj = nn.Linear(cfg.joiner_dim, cfg.joiner_dim)
        self.dec_proj = nn.Linear(cfg.joiner_dim, cfg.joiner_dim)
        self.out_linear = nn.Linear(cfg.joiner_dim, cfg.vocab_size)

    def forward(self, encoder_out: torch.Tensor, decoder_out: torch.Tensor) -> torch.Tensor:
        """Broadcast-safe joiner: works for both [B, D] (ONNX) and [B, T, 1, D] + [B, 1, U, D] (training)."""
        z = torch.tanh(self.enc_proj(encoder_out) + self.dec_proj(decoder_out))
        return self.out_linear(z)


class KhmerZipformerTransducer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = KhmerEncoder(cfg)
        self.decoder = StatelessDecoder(cfg)
        self.joiner = Joiner(cfg)

    def forward(self, feats: torch.Tensor, y_in: torch.Tensor) -> torch.Tensor:
        """Returns joint logits [B, T_out, U, vocab_size]."""
        enc = self.encoder(feats)                    # [B, T_out, D]
        dec = self.decoder.forward_sequence(y_in)    # [B, U, D]
        return self.joiner(enc.unsqueeze(2), dec.unsqueeze(1))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


_RNNT_FALLBACK_WARNED = False


def rnnt_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    logit_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank: int = 0,
) -> torch.Tensor:
    """Compute RNN-T loss using torchaudio if available, else a pure-PyTorch log-space forward pass."""
    global _RNNT_FALLBACK_WARNED
    fallback_err: Exception | None = None
    try:
        import torchaudio
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            t_lens = logit_lengths.int().clamp(min=1, max=logits.size(1))
            u_lens = target_lengths.int().clamp(min=0, max=targets.size(1))
            max_t = int(t_lens.max().item())
            max_u = int(u_lens.max().item())
            # torchaudio CUDA kernel requires max(logit_lengths) == logits.size(1)
            # and max(target_lengths) == targets.size(1).
            logits_f32 = logits[:, :max_t, : max_u + 1, :].float().contiguous()
            targets_i32 = targets[:, :max_u].int().contiguous()
            return torchaudio.functional.rnnt_loss(
                logits=logits_f32,
                targets=targets_i32,
                logit_lengths=t_lens.contiguous(),
                target_lengths=u_lens.contiguous(),
                blank=blank,
                reduction="mean",
            )
    except torch.OutOfMemoryError:
        raise
    except Exception as exc:
        fallback_err = exc

    if not _RNNT_FALLBACK_WARNED and logits.is_cuda:
        _RNNT_FALLBACK_WARNED = True
        print(
            f"[warn] torchaudio.functional.rnnt_loss failed ({type(fallback_err).__name__}: {fallback_err}); "
            "falling back to slow pure-PyTorch RNN-T loss! Install matching torchaudio for fast GPU training.",
            flush=True,
        )

    # Pure-PyTorch fallback (ideal for CPU smoke tests / environments without torchaudio)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    B = log_probs.size(0)
    losses: List[torch.Tensor] = []
    for b in range(B):
        T = int(logit_lengths[b].item())
        U = int(target_lengths[b].item())
        lp = log_probs[b, :T, : U + 1, :]
        tgt = targets[b, :U].long()

        # α[t, u] computed via diagonal/row DP
        prev_row: List[torch.Tensor] = [lp.new_tensor(0.0)]
        for u in range(1, U + 1):
            prev_row.append(prev_row[u - 1] + lp[0, u - 1, tgt[u - 1]])
        for t in range(1, T):
            cur_row: List[torch.Tensor] = [prev_row[0] + lp[t - 1, 0, blank]]
            for u in range(1, U + 1):
                from_blank = prev_row[u] + lp[t - 1, u, blank]
                from_label = cur_row[u - 1] + lp[t, u - 1, tgt[u - 1]]
                cur_row.append(torch.logaddexp(from_blank, from_label))
            prev_row = cur_row
        log_z = prev_row[U] + lp[T - 1, U, blank]
        losses.append(-log_z / max(1, U))
    return torch.stack(losses).mean()
