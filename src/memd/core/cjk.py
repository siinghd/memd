"""CJK segmentation for the lexical lanes, the hash embedder and dedup.

Chinese and Japanese put no spaces between words, and Korean puts them
between phrases, not words. A tokenizer that splits on spaces and ASCII
punctuation (FTS5's `ascii`, tantivy's `simple`) therefore saw a whole run
of CJK characters as ONE token: "東京タワーに行きました" was found only by
that exact run, never by "東京タワー".

Here a run of CJK letters (Han, Hiragana, Katakana, Hangul) becomes its
overlapping character bigrams, and a run of one character stays a unigram:
the approach of Lucene's CJKAnalyzer. It needs no dictionary and no model,
it is the same on every platform, and a query finds the text that shares a
two-character sequence with it. CJK punctuation (、。「」！ and the other
full-width forms) separates runs and is never a term.

The index side and the query side call these same functions, so the two
always agree. Text with no CJK character passes through unchanged: the
English token stream (and so its ranking) is exactly what it was.

Known limit: a one-character query matches only a one-character run (猫 in
"猫、犬"), not a character inside a longer run (猫 in "猫が好き").
"""
from __future__ import annotations

import re

# CJK letters: the characters that form runs (and so bigrams). Each one is a
# letter or a number in Unicode (str.isalnum), so tantivy's tokenizer keeps it
# in a token too.
_LETTERS = (
    "\u1100-\u11ff"            # Hangul Jamo
    "\u3005-\u3007"            # iteration mark, closing mark, ideographic zero
    "\u3021-\u3029"            # Hangzhou numerals
    "\u3031-\u3035"            # kana repeat marks
    "\u3038-\u303c"
    "\u3041-\u3096\u309d-\u309f"  # Hiragana (the voiced sound marks are not letters)
    "\u30a1-\u30fa\u30fc-\u30ff"  # Katakana, with the long vowel mark (the middle dot is punctuation)
    "\u3131-\u318e"            # Hangul Compatibility Jamo
    "\u31f0-\u31ff"            # Katakana Phonetic Extensions
    "\u3400-\u4dbf"            # Han Extension A
    "\u4e00-\u9fff"            # Han
    "\ua960-\ua97f"            # Hangul Jamo Extended-A
    "\uac00-\ud7af"            # Hangul Syllables
    "\ud7b0-\ud7ff"            # Hangul Jamo Extended-B
    "\uf900-\ufaff"            # CJK Compatibility Ideographs
    "\uff66-\uff9f"            # halfwidth Katakana
    "\uffa0-\uffdc"            # halfwidth Hangul
    "\U0001b000-\U0001b16f"    # Kana Supplement and extensions
    "\U00020000-\U000323af"    # Han Extensions B-H, Compatibility Supplement
)
# CJK punctuation and full-width forms: separators, never terms
_PUNCT = (
    "\u3000-\u3004"            # ideographic space, 、 。 and two marks
    "\u3008-\u3020"            # brackets 「」『』【】《》 ..., 〜
    "\u302a-\u3030"            # ideographic tone marks, wavy dash
    "\u303d-\u303f"
    "\u30a0\u30fb"             # double hyphen, middle dot ・
    "\ufe10-\ufe1f\ufe30-\ufe4f"  # vertical and compatibility forms
    "\uff01-\uff0f\uff1a-\uff20\uff3b-\uff40\uff5b-\uff65"  # full-width punctuation ！（），：？［］｛｝～ ...
    "\uffe0-\uffee"            # full-width signs ￥ ￡ ...
)
_ANY = re.compile(f"[{_LETTERS}{_PUNCT}]")
_RUN = re.compile(f"[{_LETTERS}]+")
# a CJK run (group 1) or one CJK separator
_SEG = re.compile(f"([{_LETTERS}]+)|[{_PUNCT}]")
# what splits the non-CJK pieces next to CJK: anything but a letter, digit, _ or -
_NONWORD = re.compile(r"[^\w-]+")
# what FTS5's `ascii` tokenizer splits on: every ASCII character but [0-9A-Za-z]
# (every non-ASCII character is a token character to it)
_ASCII_SEP = re.compile(r"[\x00-\x2f\x3a-\x40\x5b-\x60\x7b-\x7f]+")


def has_cjk(text: str) -> bool:
    """Whether `text` holds a CJK letter or CJK punctuation. ASCII text is
    answered without the regex (19 ns against 9 us for 800 bytes): this
    runs on every write and every query term."""
    return not text.isascii() and _ANY.search(text) is not None


def is_term(t: str) -> bool:
    """Whether `t` is a CJK term (a bigram or unigram of CJK letters)."""
    return _RUN.fullmatch(t) is not None


def bigrams(run: str) -> list[str]:
    """The overlapping bigrams of a CJK run; a one-character run is its unigram."""
    if len(run) < 2:
        return [run] if run else []
    return [run[i:i + 2] for i in range(len(run) - 1)]


def terms(text: str) -> list[str]:
    """The CJK terms of `text`, in order (repeats kept). [] without CJK."""
    if not has_cjk(text):
        return []
    out: list[str] = []
    for run in _RUN.findall(text):
        out += bigrams(run)
    return out


def split(text: str) -> list[str]:
    """`text` as terms: each CJK run as its bigrams, the text between runs
    split on whatever is not a letter, digit, _ or - (kept as is, not
    lowercased). CJK punctuation separates and is dropped."""
    out: list[str] = []
    pos = 0
    for m in _SEG.finditer(text):
        if m.start() > pos:
            out += [w for w in _NONWORD.split(text[pos:m.start()]) if w]
        if m.group(1):
            out += bigrams(m.group(1))
        pos = m.end()
    if pos < len(text):
        out += [w for w in _NONWORD.split(text[pos:]) if w]
    return out


def fts_terms(content: str) -> str | None:
    """The `records.cjk` column that FTS5 indexes beside `content`: None
    for text with no CJK, so a store of other text pays nothing.

    FTS5's `ascii` tokenizer keeps every non-ASCII character in a token, so
    it indexes "東京タワーに行きました。" or "我在Google工作" as one token.
    For each such token this column holds its segmentation (split()), with
    the terms the content column misses: the bigrams and the Latin words
    beside them ("我在 Google 工作"). A token that is already a whole CJK
    run of one or two characters (東京, 猫) is a correct term in the content
    column, so it is not repeated here (it would count twice in bm25)."""
    if not has_cjk(content):
        return None
    out: list[str] = []
    for tok in _ASCII_SEP.split(content):
        if not tok or not _ANY.search(tok):
            continue
        if len(tok) <= 2 and _RUN.fullmatch(tok):
            continue
        out += split(tok)
    return " ".join(out) or None


def _sub(m: re.Match) -> str:
    return f" {' '.join(bigrams(m.group(1)))} " if m.group(1) else " "


def lexical_text(content: str) -> str:
    """`content` with each CJK run replaced by its bigrams and CJK
    punctuation by a space: the text the tantivy accelerator indexes (its
    tokenizer then sees the same terms as FTS5). Unchanged without CJK."""
    if not has_cjk(content):
        return content
    return _SEG.sub(_sub, content)
