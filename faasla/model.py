"""Word bigram language model used to score segmentations.

Interpolated absolute-discount bigram over an open-vocabulary unigram base.
Unknown words get probability from a geometric spelling model, so a long
unknown token is not automatically shredded into short known pieces.
"""
from __future__ import annotations

import functools
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

from .script import ZWJ, ZWNJ, is_mark, is_word_char

BOS = "<s>"
FORMAT = "faasla-model/1"

_FOLD = str.maketrans({"\u0643": "\u06a9", "\u064a": "\u06cc", "\u0649": "\u06cc", "\u0647": "\u06c1"})


def key(word: str) -> str:
    """Lookup key: no diacritics, no ZWNJ/ZWJ, Arabic look-alikes folded."""
    return "".join(ch for ch in word if not is_mark(ch) and ch not in (ZWNJ, ZWJ)).translate(_FOLD)


def word_runs(line: str) -> list[list[str]]:
    """Split a line into runs of Arabic-script words.

    Anything that is not an Arabic-script letter (digits, punctuation, Latin)
    ends a run, so the bigram context restarts after it.
    """
    runs: list[list[str]] = []
    cur: list[str] = []
    for tok in line.split():
        piece = ""
        for ch in tok:
            if is_word_char(ch):
                piece += ch
            else:
                if piece:
                    cur.append(piece)
                    piece = ""
                if cur:
                    runs.append(cur)
                    cur = []
        if piece:
            cur.append(piece)
    if cur:
        runs.append(cur)
    return runs


def read_corpus(path: str | Path) -> Iterator[str]:
    """Yield text lines from .txt, .conllu (``# text =`` lines) or .jsonl (``text`` field).

    Gzipped files (``.gz``) are read transparently. Frequency lists go through
    :func:`read_freq` instead.
    """
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    name = p.name[:-3] if p.suffix == ".gz" else p.name
    with opener(p, "rt", encoding="utf-8") as fh:
        if name.endswith(".conllu"):
            for line in fh:
                if line.startswith("# text = "):
                    yield line[9:].rstrip("\n")
        elif name.endswith(".jsonl"):
            for line in fh:
                line = line.strip()
                if line:
                    yield str(json.loads(line).get("text", ""))
        else:
            for line in fh:
                yield line.rstrip("\n")


class Model:
    def __init__(self, unigrams: Counter, bigrams: Counter, discount: float = 0.75,
                 unk_weight: float = 0.1, char_prob: float = 1 / 40, meta: dict | None = None):
        self.uni = unigrams
        self.bi = bigrams
        self.discount = discount
        self.unk_weight = unk_weight
        self.char_prob = char_prob
        self.meta = meta or {}
        self.total = sum(unigrams.values()) or 1
        self.ctx_count: Counter = Counter()
        self.ctx_types: Counter = Counter()
        for (a, _b), c in bigrams.items():
            self.ctx_count[a] += c
            self.ctx_types[a] += 1
        self._cache: dict[tuple[str, str], float] = {}

    # -- probabilities -------------------------------------------------
    def base_prob(self, w: str) -> float:
        known = self.uni.get(w, 0) / self.total
        spell = self.char_prob ** len(w) * (1 - self.char_prob)
        return (1 - self.unk_weight) * known + self.unk_weight * spell

    def logp(self, prev: str, word: str) -> float:
        """log P(word | prev) with keys already folded."""
        k = (prev, word)
        hit = self._cache.get(k)
        if hit is not None:
            return hit
        base = self.base_prob(word)
        cctx = self.ctx_count.get(prev, 0)
        if cctx:
            c = self.bi.get(k, 0)
            d = self.discount
            p = max(c - d, 0) / cctx + d * self.ctx_types[prev] / cctx * base
        else:
            p = base
        v = math.log(p)
        if len(self._cache) < 2_000_000:
            self._cache[k] = v
        return v

    def known(self, w: str) -> bool:
        return key(w) in self.uni

    # -- persistence ----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "format": FORMAT,
            "meta": self.meta,
            "params": {"discount": self.discount, "unk_weight": self.unk_weight, "char_prob": self.char_prob},
            "unigrams": dict(self.uni.most_common()),
            "bigrams": {f"{a} {b}": c for (a, b), c in self.bi.most_common()},
        }

    def save(self, path: str | Path) -> None:
        data = json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":")).encode()
        p = Path(path)
        if p.suffix == ".gz":
            with gzip.GzipFile(p, "wb", mtime=0) as fh:
                fh.write(data)
        else:
            p.write_bytes(data)

    @classmethod
    def from_dict(cls, d: dict) -> "Model":
        if d.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file")
        bi = Counter()
        for k, c in d.get("bigrams", {}).items():
            a, b = k.split(" ", 1)
            bi[(a, b)] = c
        return cls(Counter(d["unigrams"]), bi, meta=d.get("meta", {}), **d.get("params", {}))

    @classmethod
    def load(cls, path: str | Path) -> "Model":
        p = Path(path)
        raw = p.read_bytes()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return cls.from_dict(json.loads(raw.decode("utf-8")))


DEFAULT_META = {
    "name": "opensubtitles-ur-2018",
    "source": "https://github.com/hermitdave/FrequencyWords (content/2018/ur/ur_full.txt)",
    "license": "CC BY-SA 4.0",
    "penalty": 2.0,
    "min_log_odds": 2.0,
}


@functools.lru_cache(maxsize=1)
def _default_unigrams() -> Counter:
    from importlib.resources import files

    raw = files("faasla.data").joinpath("ur_full.txt").read_text(encoding="utf-8")
    return _freq_lines(raw.splitlines())


def default_model() -> Model:
    """The bundled lexicon: OpenSubtitles 2018 Urdu frequency list, unigrams only.

    Built on first use from the unmodified upstream list, with merged entries
    redistributed (``split_merged=20``).
    """
    return train([], extra_unigrams=_default_unigrams(), meta=dict(DEFAULT_META), split_merged=20.0)


def read_freq(path: str | Path) -> Counter:
    """Read a ``word<space or tab>count`` frequency list."""
    with open(path, encoding="utf-8") as fh:
        return _freq_lines(fh)


def _freq_lines(lines: Iterable[str]) -> Counter:
    c: Counter = Counter()
    for line in lines:
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            for run in word_runs(parts[0]):
                for w in run:
                    c[key(w)] += int(parts[1])
    return c


def split_merged_entries(uni: Counter, ratio: float) -> tuple[Counter, list[str]]:
    """Remove lexicon entries that are two frequent words glued at a hidden boundary.

    Real corpora contain merged tokens (ہوگیا, کردیا), and a model trained on
    them learns to keep merges. An entry ``w`` is moved onto ``a`` and ``b``
    when ``w = a + b`` at a cut after a non-joiner and both ``a`` and ``b`` are
    at least ``ratio`` times more frequent than ``w``. Longest entries first.
    """
    from .script import cut_points

    out = Counter(uni)
    moved: list[str] = []
    for w, c in sorted(uni.items(), key=lambda x: (-len(x[0]), x[0])):
        for i in cut_points(w):
            a, b = w[:i], w[i:]
            if len(a) >= 2 and len(b) >= 2 and out.get(a, 0) >= ratio * c and out.get(b, 0) >= ratio * c:
                out[a] += c
                out[b] += c
                del out[w]
                moved.append(w)
                break
    return out, moved


def train(lines: Iterable[str], min_bigram: int = 1, extra_unigrams: Counter | None = None,
          meta: dict | None = None, split_merged: float = 0.0) -> Model:
    """Count unigrams and bigrams from correctly spaced text."""
    uni: Counter = Counter()
    bi: Counter = Counter()
    n_lines = 0
    for line in lines:
        n_lines += 1
        for run in word_runs(line):
            prev = BOS
            for w in run:
                k = key(w)
                if not k:
                    continue
                uni[k] += 1
                bi[(prev, k)] += 1
                prev = k
    if extra_unigrams:
        uni.update(extra_unigrams)
    moved: list[str] = []
    if split_merged > 0:
        uni, moved = split_merged_entries(uni, split_merged)
    if min_bigram > 1:
        bi = Counter({k: c for k, c in bi.items() if c >= min_bigram})
    m = dict(meta or {})
    m.update({"lines": n_lines, "tokens": sum(uni.values()), "types": len(uni), "bigrams": len(bi)})
    if moved:
        m["split_merged"] = {"ratio": split_merged, "entries": len(moved)}
    return Model(uni, bi, meta=m)


__all__ = ["Model", "train", "default_model", "read_corpus", "read_freq", "key", "word_runs", "BOS"]
