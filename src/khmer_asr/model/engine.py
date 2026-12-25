"""Streaming transducer recognition on onnxruntime.

The model is three ONNX files:
  encoder  feature frames + its own memory of the past -> one vector per 40 ms of audio
  decoder  the last two output tokens                  -> a vector summarising them
  joiner   encoder vector + decoder vector             -> a score for every token and for "nothing"

A stream is decoded one encoder chunk at a time (the chunk length is fixed in the model
file), so text is available while audio is still arriving.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .features import NUM_MEL, SAMPLE_RATE, OnlineFbank
from .resample import Resampler

BLANK = 0                      # token id of "nothing on this frame"
FRAME_SECONDS = 0.04           # one encoder output frame

_PROVIDERS = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider", "coreml": "CoreMLExecutionProvider"}


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def load_tokens(path) -> List[str]:
    table: Dict[int, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            piece, idx = line.rsplit(" ", 1)
            table[int(idx)] = piece
    return [table.get(i, "") for i in range(max(table) + 1)]


class Stream:
    """State of one audio stream: buffered features, encoder memory, hypotheses."""

    def __init__(self, rec: "Recognizer", context_graph=None, decoding_method: Optional[str] = None):
        self._rec = rec
        # search used for this stream; by default the one the recogniser was created with
        self.decoding_method = decoding_method or rec.decoding_method
        # hotwords of this stream; by default the ones the recogniser was created with
        self.context_graph = (context_graph or None) if context_graph is not None else rec.context_graph
        self._resampler: Optional[Resampler] = None
        self._fbank = OnlineFbank()
        self._frames = np.zeros((0, NUM_MEL), np.float32)   # features not yet given to the encoder
        self.enc_states = rec._initial_states()
        self.input_done = False
        self.frames_total = 0     # encoder frames decoded since the stream began (never reset)
        self.reset_decoding()

    def reset_decoding(self) -> None:
        """Start a new segment. The encoder keeps its memory of the audio so far."""
        # "no token yet" is -1 (the decoder ignores it), followed by one blank: as in training
        ctx = (-1,) * (self._rec.context_size - 1) + (BLANK,)
        # tokens -> (log prob, trailing blank frames, position in the hotword graph or None,
        #            the encoder frame each token was written on, counted from the stream start)
        graph = self.context_graph
        self.hyps: Dict[Tuple[int, ...], tuple] = {ctx: (0.0, 0, graph.root if graph else None, ())}
        self.frames_decoded = 0

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        x = np.asarray(samples, np.float32)
        if sample_rate != SAMPLE_RATE:
            if self._resampler is None:
                self._resampler = Resampler(sample_rate, SAMPLE_RATE)
            x = self._resampler.feed(x)
        self._push(self._fbank.feed(x))

    def input_finished(self) -> None:
        if self.input_done:
            return
        if self._resampler is not None:
            self._push(self._fbank.feed(self._resampler.flush()))
        self._push(self._fbank.flush())
        self.input_done = True

    def _push(self, feats: np.ndarray) -> None:
        if len(feats):
            self._frames = np.concatenate([self._frames, feats])

    def best(self) -> Tuple[Tuple[int, ...], tuple]:
        """The most likely hypothesis. A bonus held for a hotword that was never finished does not count."""
        return max(self.hyps.items(), key=lambda kv: kv[1][0] - (kv[1][2].total if kv[1][2] is not None else 0.0))


class Recognizer:
    def __init__(self, encoder, decoder, joiner, tokens, num_threads: int = 1,
                 decoding_method: str = "greedy_search", blank_penalty: float = 0.0,
                 max_active_paths: int = 4, provider: str = "cpu",
                 enable_endpoint_detection: bool = False,
                 rule1_min_trailing_silence: float = 2.4, rule2_min_trailing_silence: float = 1.2,
                 rule3_min_utterance_length: float = 20.0, context_graph=None):
        import onnxruntime as ort

        if decoding_method not in ("greedy_search", "modified_beam_search"):
            raise ValueError(f"decoding_method must be 'greedy_search' or 'modified_beam_search', got {decoding_method!r}")
        if context_graph is not None and decoding_method != "modified_beam_search":
            raise ValueError("hotwords need decoding_method='modified_beam_search'")
        if provider not in _PROVIDERS:
            raise ValueError(f"provider must be one of {sorted(_PROVIDERS)}, got {provider!r}")
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(num_threads))
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        providers = [_PROVIDERS[provider]] + (["CPUExecutionProvider"] if provider != "cpu" else [])
        self.encoder = ort.InferenceSession(str(encoder), so, providers=providers)
        self.decoder = ort.InferenceSession(str(decoder), so, providers=providers)
        self.joiner = ort.InferenceSession(str(joiner), so, providers=providers)
        meta = self.encoder.get_modelmeta().custom_metadata_map
        try:
            self.chunk_frames = int(meta["T"])                  # feature frames the encoder reads per call
            self.chunk_shift = int(meta["decode_chunk_len"])    # ... of which this many are new
        except KeyError as e:
            raise ValueError(f"{Path(str(encoder)).name} is not a streaming Khmer ASR encoder (missing {e} in its metadata)") from e
        self._enc_inputs = self.encoder.get_inputs()
        self._enc_outputs = [o.name for o in self.encoder.get_outputs()]
        self.context_size = int(self.decoder.get_inputs()[0].shape[1])
        self.tokens = load_tokens(tokens)
        self.decoding_method = decoding_method
        self.blank_penalty = float(blank_penalty)
        self.max_active_paths = int(max_active_paths)
        self.endpointing = bool(enable_endpoint_detection)
        self.rule1, self.rule2, self.rule3 = rule1_min_trailing_silence, rule2_min_trailing_silence, rule3_min_utterance_length
        self.context_graph = context_graph
        self._dec_cache: Dict[Tuple[int, ...], np.ndarray] = {}

    # ---- model calls ------------------------------------------------------------
    def _initial_states(self) -> Dict[str, np.ndarray]:
        """The encoder's memory starts as zeros (shapes come from the model file)."""
        return {i.name: np.zeros([1 if isinstance(d, str) else d for d in i.shape],
                                 np.int64 if "int64" in i.type else np.float32)
                for i in self._enc_inputs if i.name != "x"}

    def _decoder_out(self, context: Tuple[int, ...]) -> np.ndarray:
        v = self._dec_cache.get(context)
        if v is None:
            v = self.decoder.run(None, {"y": np.array([context], np.int64)})[0][0]
            if len(self._dec_cache) > 20000:
                self._dec_cache.clear()
            self._dec_cache[context] = v
        return v

    def _joiner_logits(self, enc_frame: np.ndarray, dec: np.ndarray) -> np.ndarray:
        """enc_frame [D], dec [N, D] -> logits [N, vocab]."""
        return self.joiner.run(None, {"encoder_out": np.repeat(enc_frame[None], len(dec), 0), "decoder_out": dec})[0]

    # ---- the stream API -----------------------------------------------------------
    def create_stream(self, context_graph=None, decoding_method: Optional[str] = None) -> Stream:
        method = decoding_method or self.decoding_method
        if method not in ("greedy_search", "modified_beam_search"):
            raise ValueError(f"decoding_method must be 'greedy_search' or 'modified_beam_search', got {method!r}")
        if context_graph and method != "modified_beam_search":
            raise ValueError("hotwords need decoding_method='modified_beam_search'")
        if method == "greedy_search":
            context_graph = context_graph if context_graph is not None else False   # no hotwords in greedy search
        return Stream(self, context_graph, method)

    def is_ready(self, s: Stream) -> bool:
        return len(s._frames) >= self.chunk_frames

    def decode_stream(self, s: Stream) -> None:
        """Run the encoder on one chunk and decode the frames it returns."""
        x = s._frames[: self.chunk_frames]
        s._frames = s._frames[self.chunk_shift:]
        out = self.encoder.run(self._enc_outputs, dict(s.enc_states, x=x[None]))
        s.enc_states = {name[len("new_"):]: v for name, v in zip(self._enc_outputs[1:], out[1:])}
        step = self._greedy_step if s.decoding_method == "greedy_search" else self._beam_step
        for frame in out[0][0]:
            step(s, frame)
            s.frames_decoded += 1
            s.frames_total += 1

    def _greedy_step(self, s: Stream, frame: np.ndarray) -> None:
        (toks, (lp, trailing, _, frames)), = s.hyps.items()
        logits = self._joiner_logits(frame, self._decoder_out(toks[-self.context_size:])[None])[0]
        if self.blank_penalty:
            logits = logits.copy()
            logits[BLANK] -= self.blank_penalty
        y = int(logits.argmax())
        s.hyps = ({toks: (lp, trailing + 1, None, frames)} if y == BLANK
                  else {toks + (y,): (lp, 0, None, frames + (s.frames_total,))})

    def _beam_step(self, s: Stream, frame: np.ndarray) -> None:
        """Keep the best few hypotheses; each may add at most one token per frame."""
        keys = list(s.hyps)
        dec = np.stack([self._decoder_out(k[-self.context_size:]) for k in keys])
        logits = self._joiner_logits(frame, dec)
        if self.blank_penalty:
            logits = logits.copy()
            logits[:, BLANK] -= self.blank_penalty
        scores = _log_softmax(logits) + np.array([s.hyps[k][0] for k in keys], np.float32)[:, None]
        vocab = scores.shape[1]
        graph = s.context_graph
        flat = scores.ravel()
        n = min(self.max_active_paths, flat.size)
        top = np.argpartition(-flat, n - 1)[:n]
        new: Dict[Tuple[int, ...], tuple] = {}
        for i in top:
            h, y = divmod(int(i), vocab)
            k = keys[h]
            lp, state, frames = float(scores[h, y]), s.hyps[k][2], s.hyps[k][3]
            if y == BLANK:
                nk, trailing = k, s.hyps[k][1] + 1
            else:
                nk, trailing, frames = k + (y,), 0, frames + (s.frames_total,)
                if graph is not None:
                    bonus, state = graph.step(state, y)
                    lp += bonus
            old = new.get(nk)
            if old is None:
                new[nk] = (lp, trailing, state, frames)
            else:   # the same text reached two ways: add the probabilities, keep the likelier timing
                new[nk] = (float(np.logaddexp(old[0], lp)), min(old[1], trailing), state,
                           frames if lp > old[0] else old[3])
        s.hyps = new

    def get_result(self, s: Stream) -> str:
        toks = s.best()[0][self.context_size:]
        return "".join(self.tokens[t] for t in toks).replace("▁", " ").strip()

    def get_tokens(self, s: Stream) -> List[Tuple[str, float]]:
        """The tokens of the current segment with the time each was written, in seconds
        from the start of the stream. Joined, the tokens give get_result() ("▁" is a space)."""
        toks, value = s.best()
        return [(self.tokens[t], f * FRAME_SECONDS) for t, f in zip(toks[self.context_size:], value[3])]

    def is_endpoint(self, s: Stream) -> bool:
        """A pause long enough to end the segment, or a segment that has run too long."""
        if not self.endpointing:
            return False
        toks, (_, trailing, _state, _frames) = s.best()
        silence = trailing * FRAME_SECONDS
        has_text = len(toks) > self.context_size
        return (silence >= self.rule1
                or (has_text and silence >= self.rule2)
                or s.frames_decoded * FRAME_SECONDS >= self.rule3)

    def reset(self, s: Stream) -> None:
        s.reset_decoding()
