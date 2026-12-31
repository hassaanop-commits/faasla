"""Command-line interface: fix, scan, train, bench, info."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from . import __version__
from .bench import evaluate
from .model import Model, default_model, read_corpus, read_freq, train
from .segment import Segmenter


def _model(path: str | None) -> Model:
    return Model.load(path) if path else default_model()


def _segmenter(args) -> Segmenter:
    protect = set()
    if getattr(args, "protect", None):
        from .model import key
        protect = {key(w) for w in Path(args.protect).read_text(encoding="utf-8").split()}
    return Segmenter(_model(args.model), penalty=args.penalty, min_log_odds=args.min_log_odds,
                     visible=args.visible, protect=protect)


def _lines(path: str):
    if path == "-":
        for line in sys.stdin:
            yield line.rstrip("\n")
    else:
        yield from read_corpus(path)


def cmd_fix(args) -> int:
    sg = _segmenter(args)
    out = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    log = open(args.changes, "w", encoding="utf-8") if args.changes else None
    n = 0
    try:
        for new, changes in sg.fix_lines(_lines(args.input)):
            out.write(new + "\n")
            n += len(changes)
            if log:
                for c in changes:
                    log.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    finally:
        if args.output:
            out.close()
        if log:
            log.close()
    print(f"faasla: {n} token(s) split", file=sys.stderr)
    return 0


def cmd_scan(args) -> int:
    sg = _segmenter(args)
    lines = words = affected = 0
    merges: Counter = Counter()
    example: dict[str, tuple[int, str]] = {}
    for new, changes in sg.fix_lines(_lines(args.input)):
        lines += 1
        words += len(new.split()) - sum(c.replacement.count(" ") for c in changes)
        affected += bool(changes)
        for c in changes:
            merges[(c.original, c.replacement)] += 1
            example.setdefault(c.original, (c.line, round(c.log_odds, 1)))
    total = sum(merges.values())
    report = {
        "lines": lines, "tokens": words, "merged_tokens": total,
        "merged_per_1k_tokens": round(1000 * total / words, 2) if words else 0.0,
        "lines_affected": affected,
        "top": [{"token": o, "split": r, "count": n, "first_line": example[o][0], "log_odds": example[o][1]}
                for (o, r), n in merges.most_common(args.top)],
    }
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    print(f"lines            {lines}")
    print(f"tokens           {words}")
    print(f"merged tokens    {total} ({report['merged_per_1k_tokens']} per 1k)")
    print(f"lines affected   {affected}")
    if report["top"]:
        print("\ncount  log-odds  line  token -> split")
        for t in report["top"]:
            print(f"{t['count']:>5}  {t['log_odds']:>8}  {t['first_line']:>4}  {t['token']} -> {t['split']}")
    return 0


def cmd_train(args) -> int:
    def lines():
        for p in args.corpus:
            yield from read_corpus(p)
    extra = Counter()
    for f in args.freq or []:
        extra.update(read_freq(f))
    meta = {"name": args.name or Path(args.output).name.split(".")[0], "sources": [Path(p).name for p in args.corpus + (args.freq or [])]}
    if args.penalty is not None:
        meta["penalty"] = args.penalty
    if args.min_log_odds is not None:
        meta["min_log_odds"] = args.min_log_odds
    m = train(lines(), min_bigram=args.min_bigram, extra_unigrams=extra or None, meta=meta,
              split_merged=args.split_merged)
    m.save(args.output)
    print(json.dumps(m.meta, ensure_ascii=False))
    return 0


def cmd_bench(args) -> int:
    sg = _segmenter(args)
    s = evaluate(sg.fix, read_corpus(args.gold), rate=args.rate, seed=args.seed).to_dict()
    print(json.dumps(s, indent=2))
    return 0


def cmd_info(args) -> int:
    m = _model(args.model)
    print(json.dumps({"meta": m.meta, "unigrams": len(m.uni), "bigrams": len(m.bi)}, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="faasla", description="Restore spaces dropped between Urdu words.")
    ap.add_argument("--version", action="version", version=f"faasla {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def seg_opts(p):
        p.add_argument("--model", help="model file from `faasla train` (default: bundled lexicon)")
        p.add_argument("--penalty", type=float, help="cost in nats of each inserted space")
        p.add_argument("--min-log-odds", type=float, help="keep a split only if it beats the whole token by this much")
        p.add_argument("--visible", action="store_true", help="also split after joining letters (visible merges)")
        p.add_argument("--protect", help="file of words never to split, whitespace separated")

    p = sub.add_parser("fix", help="write text with spaces restored")
    p.add_argument("input", help="text, .conllu or .jsonl file, or - for stdin")
    p.add_argument("-o", "--output")
    p.add_argument("--changes", help="write one JSON line per split token")
    seg_opts(p)
    p.set_defaults(func=cmd_fix)

    p = sub.add_parser("scan", help="report merged tokens without changing anything")
    p.add_argument("input")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--json", action="store_true")
    seg_opts(p)
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("train", help="build a model from correctly spaced text")
    p.add_argument("corpus", nargs="*", default=[])
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--freq", action="append", help="extra 'word count' frequency list (repeatable)")
    p.add_argument("--min-bigram", type=int, default=1)
    p.add_argument("--split-merged", type=float, default=0.0, metavar="RATIO",
                   help="drop lexicon entries that are two words each RATIO times more frequent (e.g. 20)")
    p.add_argument("--name")
    p.add_argument("--penalty", type=float, help="store a recommended penalty in the model")
    p.add_argument("--min-log-odds", type=float, help="store a recommended threshold in the model")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("bench", help="drop hidden spaces from gold text and score the repair")
    p.add_argument("gold")
    p.add_argument("--rate", type=float, default=1.0, help="share of hidden spaces to drop")
    p.add_argument("--seed", type=int, default=13)
    seg_opts(p)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("info", help="describe a model")
    p.add_argument("--model")
    p.set_defaults(func=cmd_info)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "train" and not args.corpus and not args.freq:
        print("faasla train: give a corpus or --freq", file=sys.stderr)
        return 2
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
