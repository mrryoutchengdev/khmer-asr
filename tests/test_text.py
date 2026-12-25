import pytest

from khmer_asr import cer, normalize_text


def test_normalize():
    assert normalize_text("café") == "café"
    assert normalize_text("សួ​ស្តី") == "សួស្តី"
    assert normalize_text("សួស្តី។  អ្នក , សុខសប្បាយ ទេ?") == "សួស្តី អ្នក សុខសប្បាយ ទេ"
    assert normalize_text("ផ្សេងៗ ១២៣ 45") == "ផ្សេងៗ ១២៣ 45"
    assert normalize_text("Hello, World!") == "hello world"
    assert normalize_text(None) == "" and normalize_text("។ !") == ""


def test_cer():
    assert cer("ក ខ គ", "កខគ។") == 0.0
    assert cer("កខគឃ", "កខគ") == 25.0
    with pytest.raises(ValueError):
        cer("។", "ក")


def test_features_and_resampling():
    """The built-in audio front end: sizes are right and feeding in pieces changes nothing."""
    import numpy as np

    from khmer_asr.model.features import OnlineFbank, fbank
    from khmer_asr.model.resample import Resampler

    rng = np.random.default_rng(0)
    x = (rng.standard_normal(16000) * 0.1).astype(np.float32)
    whole = fbank(x)
    assert whole.shape == (100, 80) and np.isfinite(whole).all()          # 1 s -> 100 frames of 80 bands
    f = OnlineFbank()
    pieces = np.concatenate([f.feed(x[i:i + 777]) for i in range(0, len(x), 777)] + [f.flush()])
    assert np.allclose(pieces, whole, atol=1e-5)

    t = np.arange(48000) / 48000
    tone = np.sin(2 * np.pi * 1000 * t).astype(np.float32)                  # 1 kHz at 48 kHz
    r = Resampler(48000, 16000)
    y = np.concatenate([r.feed(tone[i:i + 1000]) for i in range(0, len(tone), 1000)] + [r.flush()])
    assert len(y) == 16000
    expected = np.sin(2 * np.pi * 1000 * np.arange(16000) / 16000)
    assert np.abs(y[200:-200] - expected[200:-200]).max() < 1e-2           # still a clean 1 kHz tone


def test_hotword_matcher():
    """A finished hotword keeps its bonus; an unfinished or broken one keeps nothing."""
    from khmer_asr.model.hotwords import ContextGraph, Tokenizer, parse_hotwords

    g = ContextGraph([((1, 2, 3), 6.0), ((7,), 3.0)])

    def total(seq):
        state, s = g.root, 0.0
        for t in seq:
            bonus, state = g.step(state, t)
            s += bonus
        return round(s - g.pending(state), 6)

    assert total([1, 2, 3]) == 6.0            # whole hotword
    assert total([9, 1, 2, 3, 9]) == 6.0      # ... inside other text
    assert total([1, 2]) == 0.0               # never finished
    assert total([1, 2, 9]) == 0.0            # broken
    assert total([7, 7]) == 6.0               # a one-token hotword said twice
    assert total([1, 1, 2, 3]) == 6.0         # a false start, then the real thing

    tok = Tokenizer(["<blk>", "<sos>", "<unk>", "▁", "a", "b", "ab", "c"], [0, 0, 0, -1.0, -3.0, -3.0, -2.0, -3.0])
    assert tok.encode("ab c") == [3, 6, 3, 7]          # "ab" as one token beats "a" + "b"
    assert tok.encode("ab", word_start=False) == [6]   # glued to the previous word: no boundary token
    assert tok.encode("xyz") is None                   # characters the model has no token for
    assert parse_hotwords(["# names", "", "cam", "siem reap :6"], 3.0) == [("cam", 3.0), ("siem reap", 6.0)]
