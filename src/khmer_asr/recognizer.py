"""Streaming Khmer ASR: the public API. The recognition engine is in khmer_asr.model."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional, Union

import numpy as np

from .text import normalize_text
from .words import Token, Word, build_words

PathLike = Union[str, Path]


class _NoHotwords:
    """Stands for "no hotwords on this stream" (None would mean "use the recogniser's")."""
    root = None

    def __bool__(self):
        return False


_NO_HOTWORDS = _NoHotwords()
_TAIL_PADDING_S = 0.66  # silence appended at the end so the last chunk is decoded


@dataclass
class ModelFiles:
    encoder: Path
    decoder: Path
    joiner: Path
    tokens: Path


@dataclass
class Segment:
    """One endpoint-delimited stretch of speech (times in seconds from stream start)."""
    start: float
    end: float
    text: str
    # (token, seconds) pairs: each piece of text with the time the model wrote it
    tokens: List[Token] = field(default_factory=list, repr=False)
    _segmenter: Optional[Callable] = field(default=None, repr=False, compare=False)

    @property
    def words(self) -> List[Word]:
        """The words of this segment with start and end times (estimates, in 40 ms steps)."""
        return build_words(self.tokens, self.start, self.end, self._segmenter)


@dataclass
class Result:
    text: str
    duration: float          # seconds of audio
    elapsed: float           # seconds spent decoding
    segments: List[Segment] = field(default_factory=list)

    @property
    def words(self) -> List[Word]:
        """Every word with its start and end time in seconds."""
        return [w for s in self.segments for w in s.words]

    @property
    def rtf(self) -> float:
        """Real-time factor: processing time / audio duration."""
        return self.elapsed / self.duration if self.duration > 0 else float("nan")


DEFAULT_REPO = "mrryoutchengdev/khmer-asr-small"     # default Khmer streaming model on the Hugging Face Hub


def default_repo() -> str:
    """The Hub repo used when no model is given: $KHMER_ASR_REPO, else DEFAULT_REPO."""
    return os.environ.get("KHMER_ASR_REPO") or DEFAULT_REPO


def download_model(repo_id: Optional[str] = None, precision: str = "fp32", revision: Optional[str] = None) -> Path:
    """Fetch a model folder from the Hugging Face Hub (cached after the first time) and return its path."""
    repo_id = repo_id or default_repo()
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise ImportError("Downloading a model needs huggingface_hub: pip install huggingface_hub") from e
    # fetch only the files for the chosen precision
    # config.json is small; the Hub counts a model download by requests for it
    allow = ["*.int8.onnx" if precision == "int8" else "*.onnx", "tokens.txt", "bpe.model", "config.json"]
    ignore = None if precision == "int8" else ["*.int8.onnx", "*.fp16.onnx"]
    try:
        return Path(snapshot_download(repo_id, revision=revision, allow_patterns=allow, ignore_patterns=ignore))
    except Exception as e:
        raise FileNotFoundError(
            f"Could not download the model '{repo_id}' from the Hugging Face Hub ({type(e).__name__}: "
            f"{str(e)[:200]}). Check the repo name and your connection, pass a local model folder "
            f"instead, or set KHMER_ASR_REPO to another repo.") from e


def resolve_model(model: Optional[PathLike] = None, precision: str = "fp32", revision: Optional[str] = None) -> Path:
    """None -> the default Hub model; an existing folder -> that folder; "user/repo" -> that Hub repo."""
    if model is None or str(model) == "":
        return download_model(None, precision, revision)
    p = Path(model)
    if p.is_dir():
        return p
    s = str(model)
    looks_like_repo = s.count("/") == 1 and not s.startswith((".", "/", "~")) and not s.endswith("/")
    if looks_like_repo:
        return download_model(s, precision, revision)
    raise FileNotFoundError(f"Model directory not found: {p}")


def find_model_files(model_dir: PathLike, precision: str = "fp32") -> ModelFiles:
    """Locate encoder/decoder/joiner/tokens in an export directory.

    Accepts both short names (``encoder.int8.onnx``) and long export names
    (``encoder-epoch-30-avg-5-chunk-16-left-128.int8.onnx``).
    precision: "fp32" (full precision, the default) or "int8" (quantised: smaller and faster).
    """
    if precision not in ("int8", "fp32"):
        raise ValueError(f"precision must be 'int8' or 'fp32', got {precision!r}")
    d = Path(model_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"Model directory not found: {d}")

    def pick(part: str) -> Path:
        files = sorted(d.glob(f"{part}*.onnx"))
        int8 = [f for f in files if f.name.endswith(".int8.onnx")]
        fp32 = [f for f in files if not f.name.endswith((".int8.onnx", ".fp16.onnx"))]
        chosen = int8 if precision == "int8" else fp32
        if not chosen:
            raise FileNotFoundError(
                f"No {precision} {part} model in {d} (looked for {part}*"
                f"{'.int8' if precision == 'int8' else ''}.onnx; found: {[f.name for f in files] or 'nothing'})")
        if len(chosen) > 1:
            raise ValueError(f"Several {precision} {part} models in {d}: {[f.name for f in chosen]}. "
                             f"Keep one, or pass the files explicitly.")
        return chosen[0]

    tokens = d / "tokens.txt"
    if not tokens.is_file():
        raise FileNotFoundError(f"tokens.txt not found in {d}")
    return ModelFiles(pick("encoder"), pick("decoder"), pick("joiner"), tokens)


def _to_mono_float32(samples) -> np.ndarray:
    a = np.asarray(samples)
    if a.dtype.kind == "i":                        # signed integer PCM -> [-1, 1]
        a = a.astype(np.float32) / float(np.iinfo(a.dtype).max + 1)
    elif a.dtype.kind == "u":                      # unsigned integer PCM -> [-1, 1]
        mid = float(np.iinfo(a.dtype).max + 1) / 2.0
        a = (a.astype(np.float32) - mid) / mid
    else:
        a = a.astype(np.float32, copy=False)
    if a.ndim == 2:                                # (frames, channels) -> mono
        a = a.mean(axis=1)
    elif a.ndim != 1:
        raise ValueError(f"Expected 1-D samples or (frames, channels), got shape {a.shape}")
    return np.ascontiguousarray(a)


class Stream:
    """A live recognition stream. Feed audio as it arrives, read ``text`` any time."""

    def __init__(self, asr: "KhmerASR", context_graph=None, skipped_hotwords=(), decoding_method: Optional[str] = None):
        self._asr = asr
        self._rec = asr._recognizer
        self._stream = self._rec.create_stream(context_graph, decoding_method)
        self.skipped_hotwords = list(skipped_hotwords)   # hotwords with characters the model cannot write
        self._segments: List[Segment] = []
        self._fed = 0.0           # seconds of audio received
        self._seg_start = 0.0
        self._rate: Optional[int] = None   # sample rate of this stream's input
        self._finished = False

    def feed(self, samples, sample_rate: int = 16000) -> str:
        """Add audio (float in [-1, 1] or integer PCM; mono or (frames, channels)).
        Any sample rate works, but it must stay the same for the whole stream.
        Returns the transcript so far."""
        if self._finished:
            raise RuntimeError("Stream is finished; create a new one")
        sample_rate = int(sample_rate)
        if self._rate is None:
            self._rate = sample_rate
        elif sample_rate != self._rate:
            raise ValueError(f"Sample rate changed within a stream ({self._rate} -> {sample_rate}); "
                             f"resample first or start a new stream")
        a = _to_mono_float32(samples)
        if len(a):
            self._stream.accept_waveform(sample_rate, a)
            self._fed += len(a) / sample_rate
            self._decode()
        return self.text

    def _decode(self) -> None:
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        if self._asr.endpointing and self._rec.is_endpoint(self._stream):
            self._close_segment()

    def _close_segment(self) -> None:
        text = self._rec.get_result(self._stream).strip()
        if text:
            self._segments.append(self._segment(text))
        self._rec.reset(self._stream)
        self._seg_start = self._fed

    def _segment(self, text: str) -> Segment:
        return Segment(self._seg_start, self._fed, text, self._rec.get_tokens(self._stream),
                       self._asr._segment_khmer)

    @property
    def partial(self) -> str:
        """Text of the segment currently being spoken."""
        return "" if self._finished else self._rec.get_result(self._stream).strip()

    @property
    def segments(self) -> List[Segment]:
        """Segments closed so far (only grows when endpointing is on, or after finish())."""
        return list(self._segments)

    @property
    def text(self) -> str:
        parts = [s.text for s in self._segments]
        if self.partial:
            parts.append(self.partial)
        return " ".join(parts)

    @property
    def words(self) -> List[Word]:
        """Every word so far with its start and end time in seconds. The words of the
        segment still being spoken can change as more audio arrives."""
        words = [w for s in self._segments for w in s.words]
        if not self._finished:
            words += build_words(self._rec.get_tokens(self._stream), self._seg_start, self._fed,
                                 self._asr._segment_khmer)
        return words

    @property
    def duration(self) -> float:
        return self._fed

    def finish(self) -> str:
        """Signal end of audio, flush the decoder and return the final transcript."""
        if not self._finished:
            sr = self._rate or self._asr.sample_rate
            self._stream.accept_waveform(sr, np.zeros(int(_TAIL_PADDING_S * sr), dtype=np.float32))
            self._stream.input_finished()
            while self._rec.is_ready(self._stream):
                self._rec.decode_stream(self._stream)
            text = self._rec.get_result(self._stream).strip()
            if text:
                self._segments.append(self._segment(text))
            self._finished = True
        return self.text


class KhmerASR:
    """Khmer streaming speech recogniser.

    >>> asr = KhmerASR()                       # the default model, downloaded from the Hub once
    >>> asr = KhmerASR("path/to/model")        # or a local folder with *.onnx and tokens.txt
    >>> asr.transcribe("clip.wav").text
    >>> for partial in asr.stream_file("clip.wav"):
    ...     print(partial)
    """

    sample_rate = 16000

    def __init__(self, model: Optional[PathLike] = None, precision: str = "fp32", num_threads: int = 1,
                 decoding_method: str = "greedy_search", provider: str = "cpu",
                 endpointing: bool = False, endpoint_silence: float = 1.2,
                 hotwords: Optional[Iterable[str]] = None, hotwords_file: str = "", hotwords_score: float = 3.0,
                 blank_penalty: float = 0.0, revision: Optional[str] = None,
                 model_dir: Optional[PathLike] = None,
                 word_segmenter: Union[None, bool, Callable[[str], Iterable[str]]] = None):
        """
        model            optional. Left out: the default model (`mrryoutchengdev/khmer-asr-small`) is
                         downloaded from the Hugging Face Hub (once, then cached). Or a local folder
                         with encoder/decoder/joiner ``.onnx`` files and ``tokens.txt``, or a Hub
                         repo id such as ``"user/repo"``.
        revision         Hub branch, tag or commit, when the model comes from the Hub
        model_dir        older name for ``model``; still accepted
        precision        "fp32" (default) or "int8" (quantised: smaller and faster, slightly less exact)
        num_threads      CPU threads for the neural network
        decoding_method  "greedy_search" or "modified_beam_search"
        provider         onnxruntime provider: "cpu", "cuda" or "coreml"
        endpointing      split the transcript into segments at pauses (useful for long audio
                         and live microphones); off by default so one file gives one segment
        endpoint_silence seconds of trailing silence that ends a segment
        hotwords         words and phrases to lean towards, e.g. ``["ភ្នំពេញ", "អង្គរវត្ត", "សៀមរាប"]``:
                         names, places, terms the model would otherwise misspell. Needs modified_beam_search.
        hotwords_file    the same as a text file, one per line (``phrase :6`` sets its own strength)
        hotwords_score   bonus a complete hotword earns, whatever its length. 3 is gentle, 6 is firm;
                         higher values start writing hotwords that were not said
        blank_penalty    makes the model less eager to output "nothing" on a frame, so it drops
                         fewer characters. 0 = off. 1.5 with modified_beam_search works well.
        word_segmenter   used for word timestamps (``.words``): a function that splits Khmer text
                         without spaces into a list of words. Left out: the built-in splitter
                         (``khmer_asr.split_words``). ``False``: none, so Khmer is split only at
                         the spaces the model writes.
        """
        from .model import Recognizer

        self.model_dir = resolve_model(model if model is not None else model_dir, precision, revision)
        self.files = find_model_files(self.model_dir, precision)
        self.precision = precision
        self.endpointing = endpointing
        self.decoding_method = decoding_method
        self.hotwords_score = hotwords_score
        self._tokenizer = None
        self._word_segmenter = word_segmenter
        lines = list(hotwords or [])
        if hotwords_file:
            with open(hotwords_file, encoding="utf-8") as f:
                lines += f.read().splitlines()
        graph, self.hotwords, self.skipped_hotwords = self._hotword_graph(lines, hotwords_score)
        self._recognizer = Recognizer(
            encoder=self.files.encoder, decoder=self.files.decoder, joiner=self.files.joiner,
            tokens=self.files.tokens, num_threads=num_threads,
            decoding_method=decoding_method, blank_penalty=blank_penalty, provider=provider,
            enable_endpoint_detection=endpointing,
            rule1_min_trailing_silence=max(2.4, endpoint_silence),
            rule2_min_trailing_silence=endpoint_silence,
            rule3_min_utterance_length=20.0, context_graph=graph,
        )

    @classmethod
    def from_pretrained(cls, repo_id: str, revision: Optional[str] = None, **kwargs) -> "KhmerASR":
        """Load a model folder from a Hugging Face Hub repo."""
        return cls(download_model(repo_id, kwargs.get("precision", "fp32"), revision), **kwargs)

    def _segment_khmer(self, text: str):
        """Split a stretch of Khmer into words; None when there is no segmenter."""
        seg = self._word_segmenter
        if seg is None:                            # first use: the built-in splitter
            from .khmer_words import split_words
            seg = self._word_segmenter = split_words
        return seg(text) if seg else None

    def _hotword_graph(self, lines, score, decoding_method=None):
        """(graph or None, parsed hotwords, skipped ones) for a list of hotword lines."""
        from .model.hotwords import Tokenizer, build_graph, parse_hotwords

        parsed = parse_hotwords(lines or [], score)
        if not parsed:
            return None, [], []
        if (decoding_method or self.decoding_method) != "modified_beam_search":
            raise ValueError("hotwords need decoding_method='modified_beam_search'")
        if self._tokenizer is None:
            bpe = self.model_dir / "bpe.model"
            self._tokenizer = Tokenizer.from_files(self.files.tokens, bpe if bpe.is_file() else None)
        graph, skipped = build_graph(parsed, self._tokenizer, normalize_text)
        return (graph if graph.num_phrases else None), parsed, skipped

    def create_stream(self, hotwords: Optional[Iterable[str]] = None, hotwords_score: Optional[float] = None,
                      decoding_method: Optional[str] = None) -> Stream:
        """A new live stream. ``hotwords`` gives this stream its own list instead of the
        recogniser's; an empty list switches them off for this stream. ``decoding_method``
        picks the search for this stream only; greedy search uses no hotwords."""
        method = decoding_method or self.decoding_method
        if method == "greedy_search" and not hotwords:
            return Stream(self, _NO_HOTWORDS, decoding_method=method)
        if hotwords is None:
            return Stream(self, skipped_hotwords=self.skipped_hotwords, decoding_method=method)
        graph, _, skipped = self._hotword_graph(list(hotwords), self.hotwords_score if hotwords_score is None else hotwords_score, method)
        return Stream(self, graph if graph is not None else _NO_HOTWORDS, skipped, method)

    def transcribe(self, audio, sample_rate: Optional[int] = None, chunk_seconds: float = 1.0) -> Result:
        """Transcribe a file path or an array of samples.

        audio: path to an audio file (anything libsndfile reads: wav, flac, ogg, mp3),
               or a numpy array of samples together with ``sample_rate``.
        """
        samples, sr = self._load(audio, sample_rate)
        t0 = time.perf_counter()
        stream = self.create_stream()
        step = max(1, int(sr * chunk_seconds))
        for i in range(0, len(samples), step):
            stream.feed(samples[i:i + step], sr)
        text = stream.finish()
        return Result(text=text, duration=len(samples) / sr, elapsed=time.perf_counter() - t0,
                      segments=stream.segments)

    def stream_file(self, path: PathLike, chunk_seconds: float = 0.1) -> Iterator[str]:
        """Feed a file in small pieces, as a microphone would, yielding the
        transcript each time it changes. The last value is the final transcript."""
        samples, sr = self._load(path, None)
        stream = self.create_stream()
        step = max(1, int(sr * chunk_seconds))
        last = None
        for i in range(0, len(samples), step):
            text = stream.feed(samples[i:i + step], sr)
            if text != last:
                last = text
                yield text
        text = stream.finish()
        if text != last:
            yield text

    @staticmethod
    def _load(audio, sample_rate):
        if isinstance(audio, (str, Path)):
            import soundfile as sf

            samples, sr = sf.read(str(audio), dtype="float32", always_2d=True)
            return samples.mean(axis=1), sr
        if sample_rate is None:
            raise ValueError("sample_rate is required when passing samples instead of a file path")
        return _to_mono_float32(audio), int(sample_rate)
