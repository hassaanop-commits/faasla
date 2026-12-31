"""Reproduce the README results table.

Downloads the Urdu UD treebank (CC BY-NC-SA 4.0, not redistributed here),
trains on its train split, and scores space restoration on its test split.

    python bench/run_benchmark.py [--data DIR]
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path

from faasla.bench import evaluate, max_match
from faasla.model import Model, default_model, read_corpus, train
from faasla.segment import Segmenter

UD = "https://raw.githubusercontent.com/UniversalDependencies/UD_Urdu-UDTB/{rev}/ur_udtb-ud-{split}.conllu"
REV = "r2.15"


def fetch(data: Path) -> None:
    data.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test"):
        p = data / f"ur_udtb-ud-{split}.conllu"
        if not p.exists():
            urllib.request.urlretrieve(UD.format(rev=REV, split=split), p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="bench/data")
    args = ap.parse_args()
    data = Path(args.data)
    fetch(data)
    ud = train(read_corpus(data / "ur_udtb-ud-train.conllu"), meta={"name": "ud-urdu-train"})
    uni_only = Model(ud.uni, Counter(), meta={"name": "ud-urdu-train-unigram"})
    bundled = default_model()
    combined = train(read_corpus(data / "ur_udtb-ud-train.conllu"), extra_unigrams=bundled.uni,
                     meta={"name": "ud-urdu-train+bundled"})
    test = list(read_corpus(data / "ur_udtb-ud-test.conllu"))
    systems = {
        "no repair": lambda s: s,
        "greedy longest match (UD lexicon)": max_match(ud.uni),
        "greedy longest match (bundled lexicon)": max_match(bundled.uni),
        "faasla, bundled lexicon (subtitles)": Segmenter(bundled).fix,
        "faasla, unigram (UD train)": Segmenter(uni_only).fix,
        "faasla, bigram (UD train)": Segmenter(ud).fix,
        "faasla, bigram (UD train + bundled lexicon)": Segmenter(combined).fix,
    }
    rows = []
    for rate in (1.0, 0.5):
        for name, fn in systems.items():
            t = time.perf_counter()
            s = evaluate(fn, test, rate=rate).to_dict()
            s.update({"system": name, "rate": rate, "seconds": round(time.perf_counter() - t, 2)})
            rows.append(s)
            print(json.dumps(s, ensure_ascii=False))
    Path("bench/results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
