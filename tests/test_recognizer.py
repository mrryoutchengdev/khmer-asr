"""Model tests run only when KHMER_ASR_MODEL (export folder) and
KHMER_ASR_WAV (a test clip) are set."""
import os

import numpy as np
import pytest

from khmer_asr import KhmerASR, find_model_files

MODEL = os.environ.get("KHMER_ASR_MODEL")
WAV = os.environ.get("KHMER_ASR_WAV")
needs_model = pytest.mark.skipif(not (MODEL and WAV), reason="set KHMER_ASR_MODEL and KHMER_ASR_WAV")


def test_missing_dir():
    with pytest.raises(FileNotFoundError):
        find_model_files("/no/such/dir")


def test_find_model_files(tmp_path):
    for n in ("encoder-epoch-9-avg-1.onnx", "encoder-epoch-9-avg-1.int8.onnx", "decoder.onnx",
              "decoder.int8.onnx", "joiner.onnx", "joiner.int8.onnx", "tokens.txt"):
        (tmp_path / n).write_text("x")
    assert find_model_files(tmp_path, "int8").encoder.name == "encoder-epoch-9-avg-1.int8.onnx"
    assert find_model_files(tmp_path, "fp32").encoder.name == "encoder-epoch-9-avg-1.onnx"
    assert find_model_files(tmp_path).encoder.name == "encoder-epoch-9-avg-1.onnx"      # fp32 is the default
    (tmp_path / "tokens.txt").unlink()
    with pytest.raises(FileNotFoundError):
        find_model_files(tmp_path)


def test_resolve_model(tmp_path, monkeypatch):
    """No argument -> the default Hub repo; "user/repo" -> that repo; a folder -> the folder."""
    import khmer_asr.recognizer as rec

    calls = []
    monkeypatch.setattr(rec, "download_model", lambda repo, precision, revision: calls.append((repo, precision, revision)) or tmp_path)
    monkeypatch.delenv("KHMER_ASR_REPO", raising=False)
    assert rec.resolve_model(None) == tmp_path and calls[-1] == (None, "fp32", None)
    assert rec.default_repo() == rec.DEFAULT_REPO
    monkeypatch.setenv("KHMER_ASR_REPO", "someone/other")
    assert rec.default_repo() == "someone/other"
    assert rec.resolve_model("user/repo", "fp32", "v1") == tmp_path and calls[-1] == ("user/repo", "fp32", "v1")
    n = len(calls)
    assert rec.resolve_model(tmp_path) == tmp_path and len(calls) == n      # a real folder is used as it is
    with pytest.raises(FileNotFoundError):
        rec.resolve_model("/no/such/dir")
    with pytest.raises(FileNotFoundError):
        rec.resolve_model("./relative/missing")


def test_missing_hub_repo_is_a_clear_error(monkeypatch):
    import huggingface_hub
    import khmer_asr.recognizer as rec

    def boom(*a, **k):
        raise RuntimeError("404 repo not found")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    with pytest.raises(FileNotFoundError, match="Could not download the model 'nobody/nothing'"):
        rec.download_model("nobody/nothing")


@needs_model
@pytest.mark.parametrize("precision", ["int8", "fp32"])
def test_transcribe_file_and_array(precision):
    import soundfile as sf

    asr = KhmerASR(MODEL, precision=precision)
    r = asr.transcribe(WAV)
    assert r.duration > 0 and r.rtf > 0 and isinstance(r.text, str)
    samples_f32, sr = sf.read(WAV, dtype="float32")
    peak = float(np.abs(samples_f32).max()) if samples_f32.size else 0.0
    scaled = samples_f32 / peak * 0.9 if (0 < peak < 0.1) else samples_f32
    samples_i16 = np.round(np.clip(scaled, -1.0, 1.0) * 32767.0).astype(np.int16)
    if peak >= 0.1:
        assert asr.transcribe(samples_i16, sample_rate=sr).text == r.text       # integer PCM input
    else:
        assert isinstance(asr.transcribe(samples_i16, sample_rate=sr).text, str)
    assert list(asr.stream_file(WAV))[-1:] in ([r.text], [])            # same final text when streamed


@needs_model
def test_stream_api():
    asr = KhmerASR(MODEL, endpointing=True)
    s = asr.create_stream()
    s.feed(np.zeros(8000, dtype=np.float32), 8000)                      # other sample rates are accepted
    assert s.duration == pytest.approx(1.0)
    with pytest.raises(ValueError):
        s.feed(np.zeros(10, dtype=np.float32), 16000)                   # but not a change mid-stream
    s.finish()
    with pytest.raises(RuntimeError):
        s.feed(np.zeros(10, dtype=np.float32))


@needs_model
@pytest.mark.parametrize("method", ["greedy_search", "modified_beam_search"])
def test_word_timestamps(method):
    import soundfile as sf

    samples, sr = sf.read(WAV, dtype="float32", always_2d=True)
    samples = np.concatenate([samples.mean(axis=1), np.zeros(2 * sr, np.float32), samples.mean(axis=1)])
    asr = KhmerASR(MODEL, decoding_method=method, endpointing=True, word_segmenter=False)
    stream = asr.create_stream()
    for i in range(0, len(samples), sr // 10):
        stream.feed(samples[i:i + sr // 10], sr)
        live = stream.words                                              # readable while audio arrives
        assert all(w.end <= stream.duration + 1e-6 for w in live)
    stream.finish()
    assert len(stream.segments) >= 2                                     # the 2 s pause splits the audio
    words = stream.words
    assert "".join(w.text for w in words) == stream.text.replace(" ", "")
    assert all(0 <= w.start < w.end <= stream.duration for w in words)
    assert all(b.start >= a.end for a, b in zip(words, words[1:]))
    for seg in stream.segments:                                          # times count from the stream start
        assert all(seg.start <= w.start and w.end <= seg.end for w in seg.words)
        assert "".join(p for p, _ in seg.tokens).replace("\u2581", " ").strip() == seg.text


@needs_model
def test_hotwords_run_and_need_beam_search():
    with pytest.raises(ValueError, match="modified_beam_search"):
        KhmerASR(MODEL, hotwords=["សៀមរាប"])
    asr = KhmerASR(MODEL, decoding_method="modified_beam_search", hotwords=["សៀមរាប", "中文", "អង្គរវត្ត :6"])
    assert asr.skipped_hotwords == ["中文"]                 # no tokens for these characters
    assert ("អង្គរវត្ត", 6.0) in [(normalize(h), s) for h, s in asr.hotwords]
    assert isinstance(asr.transcribe(WAV).text, str)


def normalize(text):
    from khmer_asr import normalize_text
    return normalize_text(text)
