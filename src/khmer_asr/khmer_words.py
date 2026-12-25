"""Split Khmer text into words. Khmer is written without spaces between words.

No other package is needed: this file is the whole splitter, and its numbers are in
``data/khmer_words.json.gz``.

How it works
  1. The text is cut into clusters: a consonant with everything attached to it (subscript
     consonants, vowels, signs). A word never ends inside a cluster.
  2. For every cluster the model scores "a new word starts here" against "the word goes on",
     from the cluster itself and the three clusters on each side of it.
  3. The best sequence of decisions for the whole text is taken (Viterbi search).

The model is a linear-chain CRF. Its weights and the features in this file come from
khmer-nltk (https://github.com/VietHoang1512/khmer-nltk, Apache License 2.0) by Phan Viet
Hoang, whose approach follows Phylypo Tum's Khmer word segmentation with CRF. The decoder
here is our own; on 155,527 stretches of Khmer text it gave the same words as khmer-nltk in
all but 2. See NOTICE in the project root; scripts/export_khmer_words.py makes the data file.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_DATA = Path(__file__).with_name("data") / "khmer_words.json.gz"

_CONSONANTS = set("កខគឃងចឆជឈញដឋឌឍណតថទធនបផពភមយរលវឝឞសហឡអឣឤឥឦឧឨឩឪឫឬឭឮឯឰឱឲឳ")   # and independent vowels
_VOWELS = set("឴឵ាិីឹឺុូួើឿៀេែៃោៅំះៈ")
_SUBSCRIPT = "្"
_DIACRITICS = set("៉៊់៌៍៎៏័")
_SYMBOLS = set("៕។៛ៗ៚៙៘,.? ")
_NUMBERS = set("០១២៣៤៥៦៧៨៩0123456789")
_LATIN = set("abcdefghijklmnopqrstuvwxyz0123456789")

_model: Optional[Tuple[Dict[str, float], Tuple[float, float, float, float]]] = None


def _load():
    global _model
    if _model is None:
        with gzip.open(_DATA, "rt", encoding="utf-8") as f:
            data = json.load(f)
        _model = (data["weights"], tuple(data["transitions"]))
    return _model


def _is_khmer(ch: str) -> bool:
    return "ក" <= ch <= "៿" or ch in _SYMBOLS or "᧠" <= ch <= "᧿"


def _starts_cluster(ch: str) -> bool:
    if not _is_khmer(ch):
        return True
    return ch in _CONSONANTS or ch in _SYMBOLS or ch in _NUMBERS or "᧠" <= ch <= "᧿"


def clusters(text: str) -> List[str]:
    """Cut text without spaces into clusters. Runs of digits, and runs of other scripts, stay whole."""
    out: List[str] = []
    cur = ""
    for i, c in enumerate(text):
        cur += c
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if not _is_khmer(c) and nxt not in ("", " ") and not _is_khmer(nxt):
            continue
        if c in _NUMBERS and nxt in _NUMBERS:
            continue
        if not _is_khmer(c) or nxt in ("", " ") or (_starts_cluster(nxt) and c != _SUBSCRIPT):
            out.append(cur)
            cur = ""
    return out


def _char_type(ch: str) -> str:
    if ch.lower() in _LATIN:
        return "NS"
    if ch in _CONSONANTS:
        return "C"
    if ch in _VOWELS:
        return "W"
    if ch in _NUMBERS:
        return "NS"
    if ch == _SUBSCRIPT:
        return "S"
    if ch in _DIACRITICS:
        return "D"
    return "NS"


def _type(cluster: str) -> str:
    return _char_type(cluster) if len(cluster) == 1 else "K" + str(len(cluster))


def _no_space(cluster: str) -> bool:
    return _char_type(cluster[0]) == "NS"


def _features(k: List[str], i: int) -> List[str]:
    """The names of everything the model looks at for cluster i."""
    n = len(k)
    f = ["kcc:" + k[i], "t:" + _type(k[i])]
    if _no_space(k[i]):
        f.append("ns")
    if i >= 1:
        f += ["kcc[-1]:" + k[i - 1], "kcc[-1]t:" + _type(k[i - 1]), "kcc[-1:0]:" + k[i - 1] + k[i]]
        if _no_space(k[i - 1]):
            f.append("ns-1")
    else:
        f.append("BOS")
    if i >= 2:
        f += ["kcc[-2]:" + k[i - 2], "kcc[-2]t:" + _type(k[i - 2]), "kcc[-2:-1]:" + k[i - 2] + k[i - 1],
              "kcc[-2:0]:" + k[i - 2] + k[i - 1] + k[i]]
    if i >= 3:
        f += ["kcc[-3]:" + k[i - 3], "kcc[-3]t:" + _type(k[i - 3]),
              "kcc[-3:0]:" + k[i - 3] + k[i - 2] + k[i - 1] + k[i],
              "kcc[-3:-1]:" + k[i - 3] + k[i - 2] + k[i - 1], "kcc[-3:-2]:" + k[i - 3] + k[i - 2]]
    if i < n - 1:
        f += ["kcc[+1]:" + k[i + 1], "kcc[+1]t:" + _type(k[i + 1]), "kcc[+1:0]:" + k[i] + k[i + 1]]
        if _no_space(k[i + 1]):
            f.append("ns+1")
    else:
        f.append("EOS")
    if i < n - 2:
        f += ["kcc[+2]:" + k[i + 2], "kcc[+2]t:" + _type(k[i + 2]), "kcc[+1:+2]:" + k[i + 1] + k[i + 2],
              "kcc[0:+2]:" + k[i] + k[i + 1] + k[i + 2]]
        if _no_space(k[i + 2]):
            f.append("ns+2")
    if i < n - 3:
        f += ["kcc[+3]:" + k[i + 3], "kcc[+3]t:" + _type(k[i + 3]), "kcc[+2:+3]:" + k[i + 2] + k[i + 3],
              "kcc[+1:+3]:" + k[i + 1] + k[i + 2] + k[i + 3],
              "kcc[0:+3]:" + k[i] + k[i + 1] + k[i + 2] + k[i + 3]]
    return f


def _split_run(text: str) -> List[str]:
    k = clusters(text)
    if len(k) < 2:
        return k
    weights, (go_go, go_start, start_go, start_start) = _load()
    get = weights.get
    # how much each cluster favours "a new word starts here" over "the word goes on"
    favour = [sum(get(name, 0.0) for name in _features(k, i)) for i in range(len(k))]
    # Viterbi: best score of a path that ends in "goes on" (go) or in "starts" (start)
    go, start = 0.0, favour[0]
    back: List[Tuple[bool, bool]] = []          # for each cluster: was the one before a start, per ending
    for x in favour[1:]:
        a, b = go + go_go, start + start_go
        c, d = go + go_start, start + start_start
        back.append((b > a, d > c))
        go, start = max(a, b), max(c, d) + x
    is_start = start > go
    starts = [False] * len(k)
    for i in range(len(k) - 1, 0, -1):
        starts[i] = is_start
        is_start = back[i - 1][1 if is_start else 0]
    words = [k[0]]
    for i in range(1, len(k)):
        if starts[i]:
            words.append(k[i])
        else:
            words[-1] += k[i]
    return words


def split_words(text: str) -> List[str]:
    """Khmer text -> its words. Joined, the words give the text back (spaces are dropped).

    >>> split_words("សួស្តីខ្ញុំឈ្មោះគីរី")
    ['សួស្តី', 'ខ្ញុំ', 'ឈ្មោះ', 'គីរី']
    """
    words: List[str] = []
    for run in text.replace("​", " ").split():
        words += _split_run(run)
    return words
