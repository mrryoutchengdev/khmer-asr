import pytest

from khmer_asr.words import MAX_TOKEN_SECONDS, build_words


def fake_segmenter(text):
    """Splits after every 'ា' so the tests do not need khmer-nltk."""
    out, cur = [], ""
    for c in text:
        cur += c
        if c in "ា។":
            out.append(cur)
            cur = ""
    return out + ([cur] if cur else [])


TOKENS = [("▁", 0.0), ("កា", 1.0), ("ខា", 1.2), ("។", 1.28), ("▁hel", 3.0), ("lo", 3.08), ("គា", 3.4)]


def test_text_is_kept_and_times_are_ordered():
    words = build_words(TOKENS, 0.0, 4.0, fake_segmenter)
    assert [w.text for w in words] == ["កា", "ខា។", "hello", "គា"]        # punctuation stays with its word
    assert all(w.end > w.start for w in words)
    assert all(b.start >= a.end for a, b in zip(words, words[1:]))


def test_a_word_ends_when_its_last_token_is_written():
    words = build_words(TOKENS, 0.0, 4.0, fake_segmenter)
    assert words[0].end == 1.0 and words[1].end == 1.28 and words[2].end == 3.08
    assert words[1].start == 1.0                                   # speech goes on: starts where the last ended
    assert words[0].start == pytest.approx(1.0 - MAX_TOKEN_SECONDS)   # after a pause
    assert words[2].start == pytest.approx(3.0 - MAX_TOKEN_SECONDS)


def test_without_a_segmenter_khmer_is_split_at_spaces_and_script_changes():
    assert [w.text for w in build_words(TOKENS, 0.0, 4.0)] == ["កាខា។", "hello", "គា"]


def test_a_token_that_spans_two_words_is_shared_between_them():
    words = build_words([("កាខា", 2.0)], 0.0, 3.0, fake_segmenter)
    assert [w.text for w in words] == ["កា", "ខា"]
    assert words[0].end == words[1].start == pytest.approx(2.0 - MAX_TOKEN_SECONDS / 2)


def test_a_segmenter_that_changes_the_text_is_ignored():
    assert [w.text for w in build_words([("កាខា", 2.0)], 0.0, 3.0, lambda t: ["x"])] == ["កាខា"]


def test_times_stay_inside_the_segment_and_empty_is_empty():
    words = build_words([("កា", 5.3), ("ខា", 5.3)], 5.0, 5.2, fake_segmenter)   # written during the end padding
    assert all(5.0 <= w.start < w.end <= 5.2 for w in words)
    assert build_words([], 0.0, 1.0) == []
