"""Hotwords: make the recogniser lean towards words and phrases you list.

Two parts, both plain Python:

Tokenizer      splits a hotword into the model's own tokens. It reads the token list and
               their scores straight from the model's ``bpe.model`` file and picks the
               best-scoring split, which is what the training tokeniser does.
ContextGraph   a trie of all hotwords with fall-back links (Aho-Corasick), so every
               hypothesis is matched against every hotword in one step per token.

How the bonus works: a hotword matched to its end earns its full bonus, once, whatever its
length. On the way there each token earns a small advance, so the hypothesis is not dropped
before the word is complete; the advance is always taken back when the match ends or breaks.
"""
from __future__ import annotations

import struct
import unicodedata
from collections import deque
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SPACE = "▁"       # how the tokeniser writes a word boundary


# ---- reading bpe.model (a protobuf file) without a protobuf library ---------------------
def _varint(buf: bytes, pos: int) -> Tuple[int, int]:
    value = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        value |= (b & 0x7F) << shift
        if not b & 0x80:
            return value, pos
        shift += 7


def _fields(buf: bytes):
    """Yield (field number, wire type, value) for one protobuf message."""
    pos = 0
    while pos < len(buf):
        key, pos = _varint(buf, pos)
        num, wire = key >> 3, key & 7
        if wire == 0:
            val, pos = _varint(buf, pos)
        elif wire == 1:
            val, pos = buf[pos:pos + 8], pos + 8
        elif wire == 2:
            n, pos = _varint(buf, pos)
            val, pos = buf[pos:pos + n], pos + n
        elif wire == 5:
            val, pos = buf[pos:pos + 4], pos + 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield num, wire, val


def read_pieces(path) -> List[Tuple[str, float]]:
    """(piece, score) for every token, in id order, from a sentencepiece model file."""
    pieces = []
    with open(path, "rb") as f:
        data = f.read()
    for num, wire, val in _fields(data):
        if num == 1 and wire == 2:                    # repeated SentencePiece pieces = 1
            piece, score = "", 0.0
            for n2, w2, v2 in _fields(val):
                if n2 == 1 and w2 == 2:
                    piece = v2.decode("utf-8")
                elif n2 == 2 and w2 == 5:
                    score = struct.unpack("<f", v2)[0]
            pieces.append((piece, score))
    if not pieces:
        raise ValueError(f"{path} does not look like a sentencepiece model")
    return pieces


# ---- text -> token ids --------------------------------------------------------------------
class Tokenizer:
    def __init__(self, pieces: Sequence[str], scores: Optional[Sequence[float]] = None, reserved: int = 3):
        """pieces: token strings in id order. scores: their log-probabilities; without them the
        split with the fewest tokens is used. The first ``reserved`` ids are control tokens."""
        self.ids: Dict[str, int] = {}
        self.score: Dict[str, float] = {}
        for i, p in enumerate(pieces):
            if i < reserved or not p:
                continue
            self.ids[p] = i
            self.score[p] = float(scores[i]) if scores is not None else -1.0
        self.max_len = max((len(p) for p in self.ids), default=1)

    @classmethod
    def from_files(cls, tokens_path, bpe_model_path=None) -> "Tokenizer":
        if bpe_model_path is not None:
            pairs = read_pieces(bpe_model_path)
            return cls([p for p, _ in pairs], [s for _, s in pairs])
        from .engine import load_tokens
        return cls(load_tokens(tokens_path))

    def encode(self, text: str, word_start: bool = True) -> Optional[List[int]]:
        """Token ids of ``text``, or None if it has a character the model has no token for.
        word_start=False gives the split used when the text follows another word with no space."""
        text = SPACE.join(unicodedata.normalize("NFKC", text).split())
        if not text:
            return None
        if word_start:
            text = SPACE + text
        n = len(text)
        best = [float("-inf")] * (n + 1)
        back = [0] * (n + 1)
        best[0] = 0.0
        for end in range(1, n + 1):
            for start in range(max(0, end - self.max_len), end):
                s = self.score.get(text[start:end])
                if s is not None and best[start] + s > best[end]:
                    best[end], back[end] = best[start] + s, start
        if best[n] == float("-inf"):
            return None
        out, end = [], n
        while end > 0:
            out.append(self.ids[text[back[end]:end]])
            end = back[end]
        return out[::-1]


# ---- matching hotwords while decoding ------------------------------------------------------
class _Node:
    __slots__ = ("next", "fail", "bonus", "total", "is_end", "reward", "final")

    def __init__(self):
        self.next: Dict[int, "_Node"] = {}
        self.fail: Optional["_Node"] = None
        self.bonus = 0.0       # advance for the token that leads here
        self.total = 0.0       # advances from the root to here: taken back when the match ends or breaks
        self.is_end = False
        self.final = 0.0       # full bonus of the hotword that ends here
        self.reward = 0.0      # kept for good on arriving here (a hotword, or one ending here, is complete)


class ContextGraph:
    def __init__(self, phrases: Iterable[Tuple[Sequence[int], float]], advance: float = 0.5):
        """phrases: (token ids, bonus for the whole phrase) for every hotword variant.
        advance: share of the bonus lent out token by token while a match is in progress."""
        self.root = _Node()
        self.root.fail = self.root
        self.num_phrases = 0
        for tokens, score in phrases:
            if not tokens:
                continue
            self.num_phrases += 1
            node = self.root
            per_token = advance * float(score) / len(tokens)
            for t in tokens:
                nxt = node.next.get(t)
                if nxt is None:
                    nxt = node.next[t] = _Node()
                nxt.bonus = max(nxt.bonus, per_token)
                nxt.total = node.total + nxt.bonus
                node = nxt
            node.is_end = True
            node.final = max(node.final, float(score))
        queue = deque()
        for child in self.root.next.values():
            child.fail = self.root
            queue.append(child)
        while queue:                                   # breadth first: parents before children
            node = queue.popleft()
            ended = node if node.is_end else None
            f = node.fail
            while ended is None and f is not self.root:
                if f.is_end:
                    ended = f
                f = f.fail
            node.reward = ended.final if ended is not None else 0.0
            for t, child in node.next.items():
                f = node.fail
                while t not in f.next and f is not self.root:
                    f = f.fail
                child.fail = f.next[t] if t in f.next and f.next[t] is not child else self.root
                queue.append(child)

    def step(self, state: _Node, token: int) -> Tuple[float, _Node]:
        """Bonus for adding ``token`` to a hypothesis in ``state``, and its new state."""
        nxt = state.next.get(token)
        if nxt is not None:
            return nxt.bonus + nxt.reward, nxt
        node = state.fail
        while token not in node.next and node is not self.root:
            node = node.fail
        node = node.next.get(token, self.root)
        return node.total - state.total + node.reward, node

    @staticmethod
    def pending(state: _Node) -> float:
        """Bonus a hypothesis is holding for a hotword it has not finished."""
        return state.total


def parse_hotwords(lines: Iterable[str], default_score: float) -> List[Tuple[str, float]]:
    """One hotword or phrase per line. Optional own strength: ``phrase :2.5``. '#' starts a comment."""
    out = []
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        score = default_score
        if " :" in line:
            head, tail = line.rsplit(" :", 1)
            try:
                score, line = float(tail), head.strip()
            except ValueError:
                pass
        if line:
            out.append((line, score))
    return out


def build_graph(hotwords: Sequence[Tuple[str, float]], tokenizer: Tokenizer, normalize=None, advance: float = 0.5):
    """Returns (graph, skipped). Each hotword is added as it appears at the start of a word and
    as it appears glued to the previous word, because Khmer is often written without spaces."""
    phrases, skipped = [], []
    for text, score in hotwords:
        clean = normalize(text) if normalize else text
        variants = {tuple(v) for v in (tokenizer.encode(clean, True), tokenizer.encode(clean, False)) if v}
        if not variants:
            skipped.append(text)
            continue
        phrases += [(v, score) for v in variants]
    return ContextGraph(phrases, advance), skipped
