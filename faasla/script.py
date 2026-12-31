"""Arabic-script facts that decide where a missing space is invisible.

In Urdu, a word that ends in a right-joining letter (ا د ڈ ذ ر ڑ ز ژ و ے ...)
does not connect to the next letter. Deleting the space after such a word
leaves the rendered line unchanged, so writers drop it and nobody notices.
After a dual-joining letter (ب ت ک ی ہ ں ...) the letters would fuse into a
different shape, so a missing space there is visible and much rarer.

Joining types follow Unicode ArabicShaping.txt (type R or U = does not join
to the following letter).
"""
from __future__ import annotations

import unicodedata

# Joining type R (right-joining) and U (non-joining) letters in the Arabic
# block that appear in Urdu, Arabic and Persian text.
_NON_JOINERS = set(
    "\u0621"            # ء hamza (U)
    "\u0622\u0623\u0624\u0625\u0627"  # آ أ ؤ إ ا
    "\u0629"            # ة teh marbuta
    "\u062F\u0630\u0631\u0632"        # د ذ ر ز
    "\u0648"            # و
    "\u0671\u0672\u0673\u0675\u0676\u0677"
    "\u0688\u0689\u068A\u068B\u068C\u068D\u068E\u068F\u0690"  # ڈ and dal variants
    "\u0691\u0692\u0693\u0694\u0695\u0696\u0697\u0698\u0699"  # ڑ ژ and reh variants
    "\u06C0\u06C3\u06C4\u06C5\u06C6\u06C7\u06C8\u06C9\u06CA\u06CB\u06CD\u06CF"
    "\u06D2\u06D3\u06D5"  # ے ۓ ە
    "\u06EE\u06EF"
    "\u0759\u075A\u075B\u076B\u076C\u0771\u0778\u0779"
)

ZWNJ = "\u200c"
ZWJ = "\u200d"


def is_letter(ch: str) -> bool:
    """True for Arabic-script letters (not digits, punctuation or marks)."""
    o = ord(ch)
    if not (0x0620 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF):
        return False
    return unicodedata.category(ch) == "Lo"


def is_mark(ch: str) -> bool:
    """Combining marks (zer, zabar, pesh, shadda, superscript alef ...)."""
    return unicodedata.category(ch) == "Mn"


def is_word_char(ch: str) -> bool:
    return is_letter(ch) or is_mark(ch) or ch in (ZWNJ, ZWJ)


def is_non_joiner(ch: str) -> bool:
    return ch in _NON_JOINERS


def last_base(word: str) -> str:
    """Last letter of ``word``, skipping trailing combining marks."""
    for ch in reversed(word):
        if not is_mark(ch):
            return ch
    return ""


def ends_non_joining(word: str) -> bool:
    return is_non_joiner(last_base(word))


def cut_points(word: str, visible: bool = False) -> list[int]:
    """Indices where a space could have been dropped inside ``word``.

    A cut at ``i`` means ``word[:i] + " " + word[i:]``. By default only
    positions after a non-joining letter are returned (the invisible kind).
    With ``visible=True`` every letter boundary is a candidate. A cut is never
    placed before a combining mark or next to a ZWNJ/ZWJ, which writers use
    on purpose inside a word.
    """
    cuts = []
    n = len(word)
    for i in range(1, n):
        prev, nxt = word[i - 1], word[i]
        if not is_letter(nxt) or prev in (ZWNJ, ZWJ):
            continue
        base = last_base(word[:i])
        if not base or not is_letter(base):
            continue
        if visible or is_non_joiner(base):
            cuts.append(i)
    return cuts
