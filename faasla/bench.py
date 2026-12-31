"""Measure space restoration on correctly spaced text.

Spaces are removed only where Urdu hides the omission (after a word that ends
in a non-joining letter, before a word that starts with a letter), which is
the error writers actually make. The system output is scored on the removed
positions, and separately on untouched text for spurious splits.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Iterable

from .script import ends_non_joining, is_letter


def boundaries(line: str) -> tuple[str, frozenset[int]]:
    """(non-space characters, set of word-boundary offsets into them)."""
    chars = []
    bounds = set()
    for tok in line.split():
        if chars:
            bounds.add(len(chars))
        chars.extend(tok)
    return "".join(chars), frozenset(bounds)


def corrupt(line: str, rate: float, rng: random.Random) -> str:
    toks = line.split()
    if not toks:
        return ""
    out = toks[0]
    for prev, nxt in zip(toks, toks[1:]):
        hidden = ends_non_joining(prev) and is_letter(nxt[0])
        if hidden and rng.random() < rate:
            out += nxt
        else:
            out += " " + nxt
    return out


@dataclass
class Score:
    restorable: int = 0
    tp: int = 0
    fp: int = 0
    lines: int = 0
    exact: int = 0
    words: int = 0
    clean_fp: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / self.restorable if self.restorable else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def to_dict(self) -> dict:
        return {
            "lines": self.lines, "restorable": self.restorable, "restored": self.tp,
            "wrong_splits": self.fp, "precision": round(self.precision, 4),
            "recall": round(self.recall, 4), "f1": round(self.f1, 4),
            "line_exact": round(self.exact / self.lines, 4) if self.lines else 0.0,
            "clean_false_splits_per_1k_words": round(1000 * self.clean_fp / self.words, 2) if self.words else 0.0,
        }


def evaluate(fix: Callable[[str], str], gold_lines: Iterable[str], rate: float = 1.0,
             seed: int = 13, clean: bool = True) -> Score:
    rng = random.Random(seed)
    s = Score()
    for g in gold_lines:
        g = " ".join(g.split())
        if not g:
            continue
        chars_g, bg = boundaries(g)
        c = corrupt(g, rate, rng)
        _, bc = boundaries(c)
        out = fix(c)
        chars_o, bo = boundaries(out)
        if chars_o != chars_g:
            raise AssertionError(f"system changed characters: {c!r} -> {out!r}")
        inserted = bo - bc
        restorable = bg - bc
        s.lines += 1
        s.restorable += len(restorable)
        s.tp += len(inserted & restorable)
        s.fp += len(inserted - bg)
        s.exact += bo == bg
        if clean:
            s.words += len(g.split())
            _, bclean = boundaries(fix(g))
            s.clean_fp += len(bclean - bg)
    return s


def max_match(lexicon, visible: bool = False) -> Callable[[str], str]:
    """Baseline: greedy longest known piece at every candidate cut point."""
    from .model import key
    from .segment import chunks
    from .script import cut_points

    def seg_word(w: str) -> str:
        pos = [0] + cut_points(w, visible) + [len(w)]
        out, i = [], 0
        while i < len(pos) - 1:
            j = next((j for j in range(len(pos) - 1, i, -1) if key(w[pos[i]:pos[j]]) in lexicon),
                     len(pos) - 1)
            out.append(w[pos[i]:pos[j]])
            i = j
        return " ".join(out)

    def fix(line: str) -> str:
        return "".join(seg_word(t) if k == "word" else t for k, t in chunks(line))

    return fix
