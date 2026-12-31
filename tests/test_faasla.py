import json
import random
from collections import Counter
from pathlib import Path

import pytest

import faasla
from faasla.bench import boundaries, corrupt, evaluate, max_match
from faasla.cli import main
from faasla.model import Model, default_model, key, read_freq, split_merged_entries, train, word_runs
from faasla.script import cut_points, ends_non_joining, is_non_joiner
from faasla.segment import Segmenter, chunks

EX = Path(__file__).resolve().parent.parent / "examples"

CORPUS = [
    "وہ کل لاہور گیا اور واپس آیا۔",
    "ہم نے اردو مرکز میں کتاب پڑھی۔",
    "وزیر نے اعلان کیا کہ کام شروع ہو گا۔",
    "اردو مرکز کے لیے نئی عمارت بن رہی ہے۔",
    "وہ لاہور اور کراچی گیا۔",
] * 5


@pytest.fixture(scope="module")
def small():
    return train(CORPUS)


def test_non_joiners():
    for ch in "اآدڈذرڑزژوےۓء":
        assert is_non_joiner(ch), ch
    for ch in "بتکیہںمنلس":
        assert not is_non_joiner(ch), ch


def test_cut_points_only_after_non_joiners():
    w = "اردومرکز"
    assert cut_points(w) == [1, 2, 3, 4, 6]
    assert w[:4] == "اردو"
    assert cut_points("کتاب") == [3]  # after ا only
    assert len(cut_points("کتاب", visible=True)) == 3


def test_cut_points_skip_marks_and_zwnj():
    assert cut_points("دُور") == [2, 3]  # not between د and its pesh
    assert 2 not in cut_points("ہو\u200cگیا")  # no cut right after a ZWNJ
    assert ends_non_joining("دُو")


def test_key_folds_lookalikes_and_marks():
    assert key("كتاب") == "کتاب"
    assert key("دُور") == "دور"
    assert key("ہو\u200cگیا") == "ہوگیا"


def test_word_runs_break_on_punctuation():
    assert word_runs("وہ گیا۔ پھر آیا") == [["وہ", "گیا"], ["پھر", "آیا"]]
    assert word_runs("2025 میں") == [["میں"]]


def test_fix_restores_hidden_spaces(small):
    sg = Segmenter(small)
    out, changes = sg.fix_line("ہم نےاردومرکزمیں کتاب پڑھی۔")
    assert out == "ہم نے اردو مرکز میں کتاب پڑھی۔"
    assert [c.original for c in changes] == ["نےاردومرکزمیں"]
    assert changes[0].log_odds > 0


def test_fix_keeps_correct_text(small):
    sg = Segmenter(small)
    for line in CORPUS[:5]:
        assert sg.fix_line(line)[0] == line


def test_fix_never_changes_characters(small):
    sg = Segmenter(small)
    rng = random.Random(1)
    for line in CORPUS:
        c = corrupt(line, 1.0, rng)
        assert "".join(sg.fix(c).split()) == "".join(line.split())


def test_protect(small):
    assert Segmenter(small, protect={key("اردومرکز")}).fix("اردومرکز") == "اردومرکز"
    assert Segmenter(small).fix("اردومرکز") == "اردو مرکز"


def test_min_log_odds_reverts_weak_splits(small):
    assert Segmenter(small, min_log_odds=1e9).fix("اردومرکز") == "اردومرکز"


def test_single_letter_pieces_not_produced():
    m = train(["ب ا ر د"] * 10 + ["بارد"])
    assert Segmenter(m).fix("بارد") == "بارد"


def test_corrupt_only_hidden_boundaries():
    rng = random.Random(0)
    assert corrupt("کتاب میں ہے", 1.0, rng) == "کتاب میں ہے"  # ب and ں join: kept
    assert corrupt("اردو مرکز", 1.0, rng) == "اردومرکز"
    assert corrupt("وہ 2025 میں", 1.0, rng) == "وہ 2025 میں"


def test_boundaries():
    chars, b = boundaries("اردو مرکز میں")
    assert chars == "اردومرکزمیں" and b == {4, 8}


def test_evaluate_counts(small):
    s = evaluate(Segmenter(small).fix, CORPUS[:5])
    assert s.restorable > 0 and s.tp == s.restorable and s.fp == 0
    none = evaluate(lambda x: x, CORPUS[:5])
    assert none.tp == 0 and none.recall == 0.0


def test_max_match_baseline():
    fix = max_match(Counter({"اردو": 1, "مرکز": 1}))
    assert fix("اردومرکز") == "اردو مرکز"


def test_split_merged_entries():
    u = Counter({"ہو": 1000, "گیا": 800, "ہوگیا": 10, "مہربانی": 50})
    out, moved = split_merged_entries(u, 20)
    assert moved == ["ہوگیا"] and "ہوگیا" not in out and out["ہو"] == 1010
    assert "مہربانی" in out


def test_model_roundtrip(tmp_path, small):
    for name in ("m.json", "m.json.gz"):
        p = tmp_path / name
        small.save(p)
        m2 = Model.load(p)
        assert m2.uni == small.uni and m2.bi == small.bi


def test_default_model_loads():
    m = default_model()
    assert m.meta["license"] == "CC BY-SA 4.0"
    assert len(m.uni) > 5000 and not m.bi


def test_read_freq(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("ہے 10\nمیں 5\n، 3\n", encoding="utf-8")
    assert read_freq(p) == Counter({"ہے": 10, "میں": 5})


def test_chunks():
    assert chunks("وہ،گیا") == [("word", "وہ"), ("other", "،"), ("word", "گیا")]


def test_example_files_with_bundled_model():
    gold = (EX / "news_gold.txt").read_text(encoding="utf-8").splitlines()
    merged = (EX / "news_merged.txt").read_text(encoding="utf-8").splitlines()
    rng = random.Random(13)
    assert [corrupt(g, 1.0, rng) for g in gold] == merged
    s = evaluate(Segmenter(default_model()).fix, gold)
    assert (s.restorable, s.tp, s.fp) == (57, 51, 4)


def test_public_fix():
    assert faasla.fix("وزیرنے کہا") == "وزیر نے کہا"


def test_cli_fix_scan_train_bench(tmp_path, capsys):
    corpus = tmp_path / "c.txt"
    corpus.write_text("\n".join(CORPUS) + "\n", encoding="utf-8")
    model = tmp_path / "m.json.gz"
    assert main(["train", str(corpus), "-o", str(model)]) == 0
    src = tmp_path / "in.txt"
    src.write_text("ہم نےاردومرکزمیں کتاب پڑھی۔\n", encoding="utf-8")
    out, log = tmp_path / "out.txt", tmp_path / "ch.jsonl"
    assert main(["fix", str(src), "-o", str(out), "--changes", str(log), "--model", str(model)]) == 0
    assert out.read_text(encoding="utf-8") == "ہم نے اردو مرکز میں کتاب پڑھی۔\n"
    assert json.loads(log.read_text(encoding="utf-8").splitlines()[0])["replacement"] == "نے اردو مرکز میں"
    capsys.readouterr()
    assert main(["scan", str(src), "--model", str(model), "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["merged_tokens"] == 1 and rep["tokens"] == 4
    assert main(["bench", str(corpus), "--model", str(model)]) == 0
    assert json.loads(capsys.readouterr().out)["f1"] == 1.0
    assert main(["train", "-o", str(model)]) == 2
