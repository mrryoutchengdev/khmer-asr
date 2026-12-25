"""Export a trained Khmer ASR checkpoint (.pt) to streaming ONNX files compatible with `KhmerASR`.

Produces:
  - encoder.onnx  (with custom metadata `T` and `decode_chunk_len`, and `new_cached_*` outputs)
  - decoder.onnx  (input `y` [batch, context_size] int64 -> `decoder_out`)
  - joiner.onnx   (inputs `encoder_out`, `decoder_out` -> `logit`)
  - tokens.txt
  - bpe.model     (copied if provided)
  - config.json
  - optional `*.int8.onnx` quantized models when `--quantize-int8` is passed
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn

if __package__:
    from .model import KhmerZipformerTransducer, ModelConfig
else:
    from model import KhmerZipformerTransducer, ModelConfig


class StreamingEncoderExport(nn.Module):
    """Wraps KhmerEncoder with explicit flat state tensors for `khmer_asr.model.engine`."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.num_layers = len(encoder.layers)

    def forward(self, x: torch.Tensor, *states: torch.Tensor):
        c1, c2, offset = states[0], states[1], states[2]
        h, new_c1, new_c2 = self.encoder.sub.forward_chunk(x, c1, c2)
        new_offset = offset + h.shape[1]
        new_states: List[torch.Tensor] = [new_c1, new_c2, new_offset]
        idx = 3
        for layer in self.encoder.layers:
            ck, cv, cc = states[idx], states[idx + 1], states[idx + 2]
            idx += 3
            h, nk, nv, nc = layer.forward_chunk(h, ck, cv, cc, offset)
            new_states.extend([nk, nv, nc])
        out = self.encoder.out_proj(h)
        return (out, *new_states)


def _add_onnx_metadata(onnx_path: Path, meta: Dict[str, str]) -> None:
    import onnx

    m = onnx.load(str(onnx_path))
    for k, v in meta.items():
        entry = m.metadata_props.add()
        entry.key = str(k)
        entry.value = str(v)
    onnx.save(m, str(onnx_path))


def _quantize_int8(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        weight_type=QuantType.QInt8,
    )


def export_checkpoint(
    checkpoint: Path,
    tokens: Path,
    out_dir: Path,
    bpe_model: Path | None = None,
    quantize_int8: bool = False,
    opset: int = 17,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = KhmerZipformerTransducer(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # ---- 1. encoder.onnx --------------------------------------------------------
    enc_wrapper = StreamingEncoderExport(model.encoder).eval()
    x_dummy = torch.zeros(1, cfg.chunk_frames, cfg.num_mels, dtype=torch.float32)
    c1 = torch.zeros(1, cfg.num_mels, 1, dtype=torch.float32)
    c2 = torch.zeros(1, cfg.d_model, 1, dtype=torch.float32)
    offset = torch.zeros(1, dtype=torch.int64)
    state_names = ["cached_sub1", "cached_sub2", "cached_offset"]
    state_tensors = [c1, c2, offset]
    head_dim = cfg.d_model // cfg.n_heads
    for i in range(cfg.num_layers):
        state_names.extend([f"cached_k_{i}", f"cached_v_{i}", f"cached_conv_{i}"])
        state_tensors.extend([
            torch.zeros(1, cfg.n_heads, cfg.left_context, head_dim, dtype=torch.float32),
            torch.zeros(1, cfg.n_heads, cfg.left_context, head_dim, dtype=torch.float32),
            torch.zeros(1, cfg.d_model, cfg.conv_kernel - 1, dtype=torch.float32),
        ])

    enc_path = out_dir / "encoder.onnx"
    torch.onnx.export(
        enc_wrapper,
        (x_dummy, *state_tensors),
        str(enc_path),
        input_names=["x", *state_names],
        output_names=["encoder_out", *[f"new_{n}" for n in state_names]],
        opset_version=opset,
        dynamo=False,
    )
    _add_onnx_metadata(enc_path, {
        "T": str(cfg.chunk_frames),
        "decode_chunk_len": str(cfg.chunk_frames),
        "model_type": "khmer-asr-zipformer",
        "vocab_size": str(cfg.vocab_size),
    })

    # ---- 2. decoder.onnx --------------------------------------------------------
    dec_path = out_dir / "decoder.onnx"
    y_dummy = torch.zeros(1, cfg.context_size, dtype=torch.int64)
    torch.onnx.export(
        model.decoder.eval(),
        (y_dummy,),
        str(dec_path),
        input_names=["y"],
        output_names=["decoder_out"],
        dynamic_axes={"y": {0: "N"}, "decoder_out": {0: "N"}},
        opset_version=opset,
        dynamo=False,
    )

    # ---- 3. joiner.onnx ---------------------------------------------------------
    join_path = out_dir / "joiner.onnx"
    e_dummy = torch.zeros(1, cfg.joiner_dim, dtype=torch.float32)
    d_dummy = torch.zeros(1, cfg.joiner_dim, dtype=torch.float32)
    torch.onnx.export(
        model.joiner.eval(),
        (e_dummy, d_dummy),
        str(join_path),
        input_names=["encoder_out", "decoder_out"],
        output_names=["logit"],
        dynamic_axes={
            "encoder_out": {0: "N"},
            "decoder_out": {0: "N"},
            "logit": {0: "N"},
        },
        opset_version=opset,
        dynamo=False,
    )

    # ---- 4. tokens, bpe.model, config.json --------------------------------------
    shutil.copyfile(tokens, out_dir / "tokens.txt")
    if bpe_model is not None and bpe_model.is_file():
        shutil.copyfile(bpe_model, out_dir / "bpe.model")
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    # ---- 5. optional int8 quantization ------------------------------------------
    if quantize_int8:
        for name in ("encoder", "decoder", "joiner"):
            src = out_dir / f"{name}.onnx"
            dst = out_dir / f"{name}.int8.onnx"
            _quantize_int8(src, dst)
            if name == "encoder":
                _add_onnx_metadata(dst, {
                    "T": str(cfg.chunk_frames),
                    "decode_chunk_len": str(cfg.chunk_frames),
                    "model_type": "khmer-asr-zipformer",
                    "vocab_size": str(cfg.vocab_size),
                })

    print(f"[export] Exported Khmer ASR ONNX model to {out_dir}")
    return out_dir


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Export Khmer ASR checkpoint to streaming ONNX format")
    p.add_argument("--checkpoint", type=Path, required=True, help="path to best.pt or last.pt")
    p.add_argument("--tokens", type=Path, required=True, help="path to tokens.txt")
    p.add_argument("--bpe-model", type=Path, default=None, help="optional path to bpe.model")
    p.add_argument("--out-dir", type=Path, required=True, help="output model directory")
    p.add_argument("--quantize-int8", action="store_true", help="also generate .int8.onnx files")
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args(argv)
    export_checkpoint(args.checkpoint, args.tokens, args.out_dir, args.bpe_model, args.quantize_int8, args.opset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
