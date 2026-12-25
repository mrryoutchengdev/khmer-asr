"""Khmer text normalisation and character error rate.

This is the same normalisation the model was trained with, so use it on
reference text before comparing with model output.
"""
import re
import unicodedata

# Zero-width / invisible format characters. U+200B is very common in Khmer text.
_ZERO_WIDTH = dict.fromkeys(
    [0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0xFEFF, 0x00AD], None
)
_SPACE_RE = re.compile(r"\s+")


def _is_punct_or_symbol(ch: str) -> bool:
    # P* = punctuation (includes Khmer ។ ៕ ៖), S* = symbols. The spoken
    # repetition sign U+17D7 is a letter (Lm) and is therefore kept.
    return unicodedata.category(ch)[0] in ("P", "S")


def normalize_text(text: str) -> str:
    """NFC -> drop zero-width chars -> punctuation/symbols to space ->
    lower-case (only affects Latin) -> collapse whitespace."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_ZERO_WIDTH)
    text = "".join(" " if _is_punct_or_symbol(c) else c for c in text)
    text = "".join(c for c in text if unicodedata.category(c)[0] != "C" or c.isspace())
    text = text.lower()
    return _SPACE_RE.sub(" ", text).strip()


def _chars(text: str):
    return [c for c in normalize_text(text) if not c.isspace()]


def _edit_distance(ref, hyp) -> int:
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate in percent, after normalisation, spaces ignored."""
    ref, hyp = _chars(reference), _chars(hypothesis)
    if not ref:
        raise ValueError("CER is undefined for an empty reference")
    return 100.0 * _edit_distance(ref, hyp) / len(ref)
