"""Restore spaces that were dropped between Urdu words."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .model import BOS, Model, key
from .script import cut_points, is_word_char

# One-letter Urdu words that can stand alone after a dropped space (و = 'and').
DEFAULT_PENALTY = 1.0
DEFAULT_MIN_LOG_ODDS = 2.0
SINGLE_LETTER_WORDS = frozenset({"\u0648"})


@dataclass
class Change:
    line: int          # 1-based line number (0 when not known)
    col: int           # 0-based character offset in the original line
    original: str
    replacement: str
    log_odds: float    # natural-log score of split vs. keeping the token whole

    def to_dict(self) -> dict:
        return {"line": self.line, "col": self.col, "original": self.original,
                "replacement": self.replacement, "log_odds": round(self.log_odds, 3)}


def chunks(line: str) -> list[tuple[str, str]]:
    """Split a line into ('word' | 'space' | 'other', text) chunks."""
    out: list[tuple[str, str]] = []
    for ch in line:
        kind = "word" if is_word_char(ch) else ("space" if ch.isspace() else "other")
        if out and out[-1][0] == kind:
            out[-1] = (kind, out[-1][1] + ch)
        else:
            out.append((kind, ch))
    return out


@dataclass
class Segmenter:
    model: Model
    penalty: float | None = None  # cost (nats) of every inserted space; None = model's own
    visible: bool = False         # also consider cuts after joining letters
    max_cuts: int = 24            # tokens with more candidate cuts are left alone
    protect: set[str] = field(default_factory=set)

    min_log_odds: float | None = None  # changes scoring below this are reverted; None = model's own
    min_unknown: int = 3          # unknown pieces shorter than this are never produced

    def __post_init__(self) -> None:
        if self.penalty is None:
            self.penalty = float(self.model.meta.get("penalty", DEFAULT_PENALTY))
        if self.min_log_odds is None:
            self.min_log_odds = float(self.model.meta.get("min_log_odds", DEFAULT_MIN_LOG_ODDS))

    def _piece_ok(self, k: str) -> bool:
        if len(k) == 1:
            return k in SINGLE_LETTER_WORDS
        return len(k) >= self.min_unknown or k in self.model.uni

    # -- decoding ------------------------------------------------------
    def _decode_run(self, words: list[str]) -> list[list[str]]:
        """Viterbi over a run of space-separated word chunks."""
        lp = self.model.logp
        # state: last key -> (score, back) ; back is a linked list of (parent, piece)
        states: dict[str, tuple[float, tuple | None]] = {BOS: (0.0, None)}
        for wi, w in enumerate(words):
            cuts = [] if key(w) in self.protect else cut_points(w, self.visible)
            if len(cuts) > self.max_cuts:
                cuts = []
            pos = [0] + cuts + [len(w)]
            # lattice inside the word: index into pos -> {lastkey: (score, back)}
            lat: list[dict[str, tuple[float, tuple | None]]] = [dict() for _ in pos]
            lat[0] = dict(states)
            for a in range(len(pos) - 1):
                if not lat[a]:
                    continue
                for b in range(a + 1, len(pos)):
                    piece = w[pos[a]:pos[b]]
                    k = key(piece)
                    if not k:
                        continue
                    if not (a == 0 and b == len(pos) - 1) and not self._piece_ok(k):
                        continue
                    extra = -self.penalty if a > 0 else 0.0
                    best_here = lat[b].get(k)
                    for prev, (sc, back) in lat[a].items():
                        s = sc + lp(prev, k) + extra
                        if best_here is None or s > best_here[0]:
                            best_here = (s, (back, (wi, pos[a], pos[b])))
                    if best_here is not None:
                        lat[b][k] = best_here
            states = lat[-1]
            if not states:  # word made only of marks/ZWNJ: keep context
                states = {BOS: max(lat[0].values(), key=lambda t: t[0])}
        _, back = max(states.values(), key=lambda t: t[0])
        cuts_per_word: list[list[int]] = [[] for _ in words]
        node = back
        while node is not None:
            node, (wi, a, _b) = node
            if a > 0:
                cuts_per_word[wi].append(a)
        out = []
        for w, cs in zip(words, cuts_per_word):
            cs.sort()
            bounds = [0] + cs + [len(w)]
            out.append([w[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)])
        return out

    def _log_odds(self, left: str, pieces: list[str], right: str | None) -> float:
        lp = self.model.logp
        keys = [key(p) for p in pieces]
        whole = key("".join(pieces))
        split = 0.0
        prev = left
        for k in keys:
            split += lp(prev, k)
            prev = k
        split -= self.penalty * (len(keys) - 1)
        keep = lp(left, whole)
        if right is not None:
            split += lp(prev, right)
            keep += lp(whole, right)
        return split - keep

    # -- public API ----------------------------------------------------
    def fix_line(self, line: str, lineno: int = 0) -> tuple[str, list[Change]]:
        parts = chunks(line)
        # group word chunks into runs separated only by whitespace
        runs: list[list[int]] = []
        cur: list[int] = []
        for i, (kind, _t) in enumerate(parts):
            if kind == "word":
                cur.append(i)
            elif kind == "other":
                if cur:
                    runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)

        replaced: dict[int, list[str]] = {}
        for run in runs:
            words = [parts[i][1] for i in run]
            seg = self._decode_run(words)
            for idx, pieces in zip(run, seg):
                replaced[idx] = pieces

        out: list[str] = []
        changes: list[Change] = []
        col = 0
        # context for log-odds: last key of previous word in the same run
        run_of = {i: r for r in runs for i in r}
        for i, (kind, text) in enumerate(parts):
            if kind == "word" and len(replaced.get(i, [text])) > 1:
                pieces = replaced[i]
                run = run_of[i]
                pos = run.index(i)
                left = key(replaced[run[pos - 1]][-1]) if pos > 0 else BOS
                right = key(replaced[run[pos + 1]][0]) if pos + 1 < len(run) else None
                new = " ".join(pieces)
                lo = self._log_odds(left, pieces, right)
                if lo < self.min_log_odds:
                    out.append(text)
                else:
                    changes.append(Change(lineno, col, text, new, lo))
                    out.append(new)
            else:
                out.append(text)
            col += len(text)
        return "".join(out), changes

    def fix(self, text: str) -> str:
        return "\n".join(self.fix_line(l)[0] for l in text.split("\n"))

    def fix_lines(self, lines: Iterable[str]):
        for n, line in enumerate(lines, 1):
            yield self.fix_line(line, n)
