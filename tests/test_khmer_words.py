import json
from pathlib import Path

from khmer_asr import split_words
from khmer_asr.khmer_words import clusters

# text -> words, written by this splitter at the time it was checked against khmer-nltk 1.6
# (FLEURS Khmer test sentences and a few edge cases).
# The JavaScript library runs the same file.
CASES = json.loads(Path(__file__).with_name("data").joinpath("khmer_words_cases.json").read_text(encoding="utf-8"))


def test_same_words_as_the_reference():
    assert len(CASES) > 300
    for text, words in CASES:
        assert split_words(text) == words


def test_words_join_back_to_the_text():
    for text, _ in CASES:
        assert "".join(split_words(text)) == text


def test_clusters_keep_a_consonant_with_what_is_attached_to_it():
    assert clusters("ស្ត្រី") == ["ស្ត្រី"]              # subscript consonants stay with their base
    assert clusters("កាខា១២៣") == ["កា", "ខា", "១២៣"]      # a number is one cluster
    assert clusters("កKiriខ") == ["ក", "Kiri", "ខ"]       # so is a run of another script


def test_spaces_and_empty_text():
    assert split_words("") == [] and split_words("   ") == []
    assert split_words("សួស្តី ខ្ញុំឈ្មោះគីរី") == ["សួស្តី", "ខ្ញុំ", "ឈ្មោះ", "គីរី"]
