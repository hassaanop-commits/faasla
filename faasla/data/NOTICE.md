# Bundled lexicon

`ur_full.txt` is the unmodified Urdu word frequency list from
[hermitdave/FrequencyWords](https://github.com/hermitdave/FrequencyWords)
(`content/2018/ur/ur_full.txt`, built from OpenSubtitles 2018), licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) by Hermit Dave.
It is redistributed under the same license.

At load time `faasla.default_model()` splits its tokens on non-Arabic-script
characters, folds Arabic look-alike letters to Urdu ones, and redistributes
212 entries that are two frequent words glued together onto those words
(the same as `faasla train --split-merged 20`).

The MIT license of this repository covers the code only.
