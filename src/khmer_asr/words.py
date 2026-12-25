"""Word-level timestamps.

The model writes each token on one 40 ms frame of audio, so every token has a time. A word
is built from the tokens that spell it:

  * text is split at spaces, and where Khmer script meets Latin letters or digits;
  * a stretch of Khmer has no spaces between its words, so it goes through a Khmer word
    splitter (khmer_asr.khmer_words, or one you pass in). Without one, a stretch of Khmer
    between two spaces stays one unit;
  * punctuation stays with the word before it.

Times are estimates in 40 ms steps. A token is written once the model has heard it, so a
token's sound lies between the previous token's time and its own; a word runs from where
its first token begins to the time its last token was written.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

Token = Tuple[str, float]                       # (piece as in tokens.txt, seconds from stream start)
Segmenter = Callable[[str], Optional[Sequence[str]]]

# After a pause, a word is taken to begin this long before its first token is written. Measured on
# 60 FLEURS Khmer clips with kiri-asr-medium: the first token came a median 0.19 s after speech began.
MAX_TOKEN_SECONDS = 0.2
FRAME_SECONDS = 0.04


@dataclass
class Word:
    """One word with its place in the audio (seconds from the start of the stream)."""
    text: str
    start: float
    end: float


def is_khmer(ch: str) -> bool:
    return "ក" <= ch <= "៿" or "᧠" <= ch <= "᧿"


def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "PS"


def _char_times(tokens: Sequence[Token], start: float, end: float):
    """The text of the tokens, and for each character the time it begins and ends.
    A token's characters share the token's span evenly."""
    chars: List[str] = []
    begins: List[float] = []
    ends: List[float] = []
    prev = start                                   # when the previous token was written
    for piece, t in tokens:
        t = min(max(t, prev), end)
        t0 = max(prev, t - MAX_TOKEN_SECONDS)
        if t0 >= t:                                # two tokens on one frame, or a time past the end
            t0 = max(start, t - FRAME_SECONDS)
        text = piece.replace("▁", " ")
        n = sum(1 for c in text if c != " ") or 1
        i = 0
        for c in text:
            chars.append(c)
            if c == " ":
                begins.append(t0)
                ends.append(t0)
                continue
            begins.append(t0 + (t - t0) * i / n)
            i += 1
            ends.append(t0 + (t - t0) * i / n)
        prev = t
    return chars, begins, ends


def _spans(chars: Sequence[str]) -> List[Tuple[int, int, bool]]:
    """(first, past-last, is Khmer) for every stretch of one script between spaces.
    Punctuation never starts a new stretch."""
    out: List[Tuple[int, int, bool]] = []
    a: Optional[int] = None
    kind: Optional[bool] = None
    for i, c in enumerate(list(chars) + [" "]):
        if c.isspace():
            if a is not None:
                out.append((a, i, bool(kind)))
            a, kind = None, None
            continue
        k = None if _is_punct(c) else is_khmer(c)
        if a is None:
            a, kind = i, k
        elif k is not None and kind is not None and k != kind:
            out.append((a, i, kind))
            a, kind = i, k
        elif kind is None:
            kind = k
    return out


def _split_khmer(text: str, segmenter: Optional[Segmenter]) -> List[str]:
    """Split a stretch of Khmer into words. The pieces always join back to ``text``."""
    if segmenter is None:
        return [text]
    try:
        parts = [p for p in (segmenter(text) or []) if p and not p.isspace()]
    except Exception:
        return [text]
    if "".join(parts) != text:                     # a segmenter that changes the text cannot be mapped back
        return [text]
    words: List[str] = []
    lead = ""
    for p in parts:
        if all(_is_punct(c) for c in p):           # punctuation goes with the word before it
            if words:
                words[-1] += p
            else:
                lead += p
        else:
            words.append(lead + p)
            lead = ""
    if lead:
        words.append(lead)
    return words


def build_words(tokens: Sequence[Token], start: float, end: float,
                segmenter: Optional[Segmenter] = None) -> List[Word]:
    """Words with times from the tokens of one segment that spans ``start``..``end`` seconds."""
    if not tokens:
        return []
    end = max(end, start + FRAME_SECONDS)
    chars, begins, ends = _char_times(tokens, start, end)
    words: List[Word] = []
    for a, b, khmer in _spans(chars):
        text = "".join(chars[a:b])
        i = a
        for part in (_split_khmer(text, segmenter) if khmer else [text]):
            j = i + len(part)
            words.append(Word(part, round(begins[i], 2), round(max(ends[j - 1], begins[i] + 0.01), 2)))
            i = j
    return words
