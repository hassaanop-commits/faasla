# faasla

Restore the spaces Urdu writers drop between words, without changing a single character of the text.

`faasla` (فاصلہ, "gap") is a zero-dependency Python library and CLI that finds tokens such as `کےلیےنئی` or `کارڈاورتصویرجمع` and splits them back into words (`کے لیے نئی`, `کارڈ اور تصویر جمع`). It only considers cuts where Urdu script hides the missing space, scores them with a word bigram model you can train on your own text, and reports every change with a confidence score.

## The problem

Urdu letters are either dual-joining (ب ت ک ی ہ ...) or right-joining (ا د ڈ ذ ر ڑ ز ژ و ے ...). A word that ends in a right-joining letter does not connect to the next letter, so `اردو مرکز` and `اردومرکز` render identically. Writers drop these spaces because nothing on screen tells them to type one, which is the "space omission" problem described by [Durrani and Hussain (2010)](https://aclanthology.org/N10-1077/) and [Lehal (2010)](https://aclanthology.org/W10-3606/). [Zia et al. (2018)](https://arxiv.org/abs/1806.05432) give `اسدقافلے کے صدر کے طور پرگیا۔` as a typical example.

To a whitespace tokenizer, a BM25 index or a word-level model, `کےلیےنئی` is one unknown word. The merges also end up in lexicons built from web or subtitle text: the OpenSubtitles Urdu frequency list bundled here contained 212 entries such as `گرفتارکرتے`, `دیناچاہتے`, `بنایاگیا` and `کاشکریہ` (see [Bundled lexicon](#bundled-lexicon)).

Published fixes are research systems (CRF segmenters, [UNLT](https://eprints.lancs.ac.uk/165032/)) or [Urduhack](https://pypi.org/project/urduhack/), whose tokenizer needs TensorFlow and which supports Python 3.6–3.7. `faasla` is a small, inspectable alternative that runs on current Python with no dependencies and can be retrained on in-domain text in seconds.

## How it works

1. **Joiner-aware candidates.** Inside each Arabic-script token, a cut is proposed only after a right-joining or non-joining letter (Unicode joining types R and U), never before a combining mark and never next to a ZWNJ. A dropped space after a dual-joining letter changes the glyph shapes, so writers rarely make that mistake. `--visible` adds those positions too.
2. **Bigram scoring.** Each line is decoded with a Viterbi search over the candidate cuts, using an interpolated absolute-discount bigram model over an open-vocabulary unigram base. Unknown words get a geometric spelling probability, so a long unknown name is not cut into short known pieces by default. Letters are folded (ك→ک, ي→ی, ه→ہ) and diacritics ignored for lookup only.
3. **Guards.** Every inserted space costs a penalty (`--penalty`, in nats). One-letter pieces other than `و` and unknown pieces shorter than three letters are never produced. After decoding, a split is kept only if it beats keeping the token whole by `--min-log-odds` given its neighbours. Words in a `--protect` file are never split.
4. **Lexicon self-cleaning.** `faasla train --split-merged RATIO` removes lexicon entries that are two words glued at a hidden boundary when both words are RATIO times more frequent, so a model trained on noisy text does not learn to keep the merges.

The output always contains exactly the input characters in the same order. Only spaces are added.

## Results

Benchmark: the [Urdu UD treebank](https://github.com/UniversalDependencies/UD_Urdu-UDTB) (release r2.15, news text). Models are trained on its train split and scored on its 535-sentence test split. Spaces are removed only where Urdu hides them (after a word ending in a non-joiner, before a word starting with a letter), either all of them (5,291 positions) or a random half (2,673). Precision and recall are over inserted spaces. "Clean false splits" re-runs each system on the untouched test text and counts inserted spaces per 1,000 words. Reproduce with `python bench/run_benchmark.py`, which writes `bench/results.json`.

All hidden spaces removed:

| System | Restored | Wrong splits | Precision | Recall | F1 | Lines exact | Clean false splits / 1k words |
|---|---|---|---|---|---|---|---|
| No repair | 0 / 5,291 | 0 | – | 0.000 | 0.000 | 0.2% | 0.00 |
| Greedy longest match, UD lexicon | 4,815 / 5,291 | 390 | 0.925 | 0.910 | 0.918 | 41.1% | 23.98 |
| Greedy longest match, bundled lexicon | 4,500 / 5,291 | 1,753 | 0.720 | 0.851 | 0.780 | 9.5% | 128.34 |
| faasla, bundled lexicon | 4,395 / 5,291 | 291 | 0.938 | 0.831 | 0.881 | 23.2% | 15.14 |
| faasla, unigram, UD train | 5,105 / 5,291 | 155 | 0.971 | 0.965 | 0.968 | 62.1% | 7.15 |
| **faasla, bigram, UD train** | **5,125 / 5,291** | **138** | **0.974** | **0.969** | **0.971** | **64.9%** | **6.65** |
| faasla, bigram, UD train + bundled lexicon | 5,130 / 5,291 | 151 | 0.971 | 0.970 | 0.971 | 63.7% | 7.15 |

Half of the hidden spaces removed:

| System | Restored | Wrong splits | Precision | Recall | F1 | Lines exact |
|---|---|---|---|---|---|---|
| No repair | 0 / 2,673 | 0 | – | 0.000 | 0.000 | 3.9% |
| Greedy longest match, UD lexicon | 2,472 / 2,673 | 369 | 0.870 | 0.925 | 0.897 | 49.7% |
| faasla, bundled lexicon | 2,201 / 2,673 | 253 | 0.897 | 0.823 | 0.859 | 33.8% |
| **faasla, bigram, UD train** | **2,584 / 2,673** | **113** | **0.958** | **0.967** | **0.962** | **72.9%** |

What the numbers say:

- With the same lexicon, faasla beats greedy longest match by 5 F1 points on UD (0.968 vs 0.918) and by 10 on the bundled lexicon (0.881 vs 0.780). It also inserts 3.4x (UD) and 8.5x (bundled) fewer spurious spaces into clean text.
- In-domain training matters more than the decoder. The bundled subtitle lexicon is a general-purpose fallback. For news, legal or e-commerce text, train on a few thousand correctly spaced sentences from that domain.
- Many "wrong splits" on clean text are spacing conventions in the gold data rather than errors: the treebank writes `کرےگی`, `سکےگا`, `مقررکردہ` and `غیرمتحرک` as single tokens, and faasla splits them. Remaining true errors are mostly unknown names cut into known words (`جوگی` → `جو گی`, `اروناچل` → `ارونا چل`).
- Each system takes about 0.5–0.6 s to repair and re-score the 535 test sentences on one CPU core.

## Install

```bash
pip install git+https://github.com/hassaanop-commits/faasla
```

Python 3.10+ and no runtime dependencies.

## Usage

Repair a file (the example sentences were written for this repo, and `news_merged.txt` is `news_gold.txt` with every hidden space removed):

```console
$ faasla fix examples/news_merged.txt --changes changes.jsonl
پاکستان کے وزیر خزانہ نے آج قومی اسمبلی میں بجٹ پیش کیا۔
کراچی اور لاہور میں بارش کے بعد کئی سڑکیں پانی میں ڈوب گئیں۔
ادا رہ شمار یات کے مطابق مہنگائی کی شرح گزشتہ ماہ کم ہوگئی۔
حکومت نے برآمد کنندگان کے لیے نئی پالیسی کا اعلان کیا ہے۔
طلبہ کو داخلے کے لیے اپنا شناختی کارڈ اور تصویر جمع کرو انی ہوگی۔
ڈاکٹر نے مریض کود وادی اور آرام کرنے کا مشورہ دیا۔
ہم کل صبح اسلام آباد روانہ ہوں گے۔
اس منصوبے پر کام اگلے سال شروع ہو جائے گا۔
وزیراعظم نے کہا کہ ملک کی معیشت بہتر ہو رہی ہے۔
شہر کے بازار رات دیر تک کھلے رہے۔
آپ کا آرڈر کل تک آپ کے گھر پہنچا دیا جائے گا۔
پولیس نے واقعے کی تحقیقات شروع کردی ہیں۔
faasla: 30 token(s) split
$ head -3 changes.jsonl
{"line": 1, "col": 8, "original": "کےوزیرخزانہ", "replacement": "کے وزیر خزانہ", "log_odds": 10.441}
{"line": 1, "col": 20, "original": "نےآج", "replacement": "نے آج", "log_odds": 3.33}
{"line": 2, "col": 6, "original": "اورلاہورمیں", "replacement": "اور لاہور میں", "log_odds": 19.815}
```

The output above uses the bundled lexicon and is shown unedited, errors included. It wrongly splits `ادارہ`, `شماریات`, `کروانی` and `کودوادی`, and leaves `ہوگئی`, `ہوگی`, `وزیراعظم` and `کردی` merged. Low `log_odds` values flag the doubtful changes, so review those first or raise `--min-log-odds`.

Score it against the gold text:

```console
$ faasla bench examples/news_gold.txt
{
  "lines": 12,
  "restorable": 57,
  "restored": 51,
  "wrong_splits": 4,
  "precision": 0.9273,
  "recall": 0.8947,
  "f1": 0.9107,
  "line_exact": 0.5833,
  "clean_false_splits_per_1k_words": 22.39
}
```

Audit a corpus without changing it (`--json` for machine-readable output):

```console
$ faasla scan examples/news_merged.txt --top 5
lines            12
tokens           77
merged tokens    30 (389.61 per 1k)
lines affected   12

count  log-odds  line  token -> split
    1      10.4     1  کےوزیرخزانہ -> کے وزیر خزانہ
    1       3.3     1  نےآج -> نے آج
    1      19.8     2  اورلاہورمیں -> اور لاہور میں
    1       8.5     2  کےبعدکئی -> کے بعد کئی
    1       2.2     3  ادارہ -> ادا رہ
```

Train an in-domain model from correctly spaced text (`.txt`, `.jsonl` with a `text` field, or `.conllu`), optionally adding a `word count` frequency list:

```console
$ faasla train bench/data/ur_udtb-ud-train.conllu -o ud.json.gz
{"name": "ud", "sources": ["ur_udtb-ud-train.conllu"], "lines": 4043, "tokens": 103217, "types": 8812, "bigrams": 46974}
$ faasla fix input.txt --model ud.json.gz -o output.txt
```

From Python:

```python
import faasla

faasla.fix("وزیرنے کہا")                      # 'وزیر نے کہا'

from faasla import Segmenter, train, read_corpus
model = train(read_corpus("my_corpus.txt"), split_merged=20)
seg = Segmenter(model, min_log_odds=4.0)
text, changes = seg.fix_line("ڈاکٹرنےمریض کو دیکھا")
```

Useful options: `--penalty` (cost per inserted space), `--min-log-odds` (keep only confident splits), `--protect words.txt` (never split these), `--visible` (also consider cuts after joining letters).

## Limits

- **Space omission only.** Space insertion (`خوب صورت` for `خوبصورت`) and compound conventions are not changed. Whether `کرےگا` should be one token or two depends on your tokenizer's convention, and faasla follows the spacing of its training text.
- **Hidden boundaries only by default.** A dropped space after a joining letter (`میںنے`) is visible to the writer and less common, so it is not searched unless `--visible` is set. Precision with `--visible` was not benchmarked.
- **The bundled lexicon is weak.** It has 8,746 words from film subtitles and no bigrams, and it reaches F1 0.88 on news text. Train on your own domain for the ~0.97 figures.
- **The benchmark is synthetic deletion on real text.** Spaces were deleted from correctly spaced UD sentences. Real omissions cluster around frequent function words, which this setup reflects only partly. No hand-annotated corpus of naturally occurring omissions was available to test against.
- **Unknown proper nouns** that happen to be made of common words can still be split. Use `--protect` for names you know.
- Arabic-script text only. Roman Urdu has no joining behaviour and needs no space repair of this kind.

## Bundled lexicon

`faasla/data/ur_full.txt` is the unmodified Urdu list from [hermitdave/FrequencyWords](https://github.com/hermitdave/FrequencyWords) (OpenSubtitles 2018), licensed CC BY-SA 4.0 separately from the MIT-licensed code. The default model is built from it on first use (about 0.1 s), with merged entries redistributed as in `--split-merged 20`. See [`faasla/data/NOTICE.md`](faasla/data/NOTICE.md). The UD treebank used for benchmarking is CC BY-NC-SA 4.0 and is downloaded by the benchmark script, not redistributed.

## References

- N. Durrani and S. Hussain. [Urdu Word Segmentation](https://aclanthology.org/N10-1077/). NAACL-HLT 2010.
- G. S. Lehal. [A Word Segmentation System for Handling Space Omission Problem in Urdu Script](https://aclanthology.org/W10-3606/). WSSANLP 2010.
- H. M. Zia, A. Raza and A. Athar. [Urdu Word Segmentation using Conditional Random Fields (CRFs)](https://arxiv.org/abs/1806.05432). COLING 2018.
- Unicode [ArabicShaping.txt](https://www.unicode.org/Public/UCD/latest/ucd/ArabicShaping.txt) (joining types).
- [UD Urdu-UDTB](https://github.com/UniversalDependencies/UD_Urdu-UDTB) treebank.

## License

Code: MIT, Copyright 2026 Muhammad Hassaan. Bundled lexicon: CC BY-SA 4.0 (see above).
