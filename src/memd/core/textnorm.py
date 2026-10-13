"""Text normalization for the lexical lanes, the hash embedder, dedup and
entity keys: width and case folding, and CJK segmentation.

Folding. FTS5's `ascii` tokenizer lowercases ASCII only, so "Москва",
"Αθήνα" or "Ärger" in a record matched no query term (the query side
lowercases everything), and full-width or half-width forms (Ｇｏｏｇｌｅ,
ｶﾀｶﾅ) never matched their usual forms. fold() applies NFKC (width and
compatibility forms) and casefold (Unicode case, ß -> ss), on the index
side and on the query side.

CJK segmentation. Chinese and Japanese put no spaces between words, and
Korean puts them between phrases, not words. A tokenizer that splits on
spaces and ASCII punctuation (FTS5's `ascii`, tantivy's `simple`) therefore
saw a whole run of CJK characters as ONE token: "東京タワーに行きました"
was found only by that exact run, never by "東京タワー". Here a run of CJK
letters (Han, Hiragana, Katakana, Hangul) becomes its overlapping
character bigrams, and a run of one character stays a unigram: the
approach of Lucene's CJKAnalyzer (with its width folding). It needs no
dictionary and no model, it is the same on every platform, and a query
finds the text that shares a two-character sequence with it. CJK
punctuation (、。「」！ and the other full-width forms) separates runs and
is never a term.

Only a token with a non-ASCII letter or digit, or CJK punctuation, is
folded and segmented (needs_fold); the index side and the query side call
these same functions, so the two always agree. Every other token - all
ASCII text, and a token whose only non-ASCII characters are punctuation
such as ’ “ ” — - passes through unchanged: its terms (and so its
ranking) are exactly what they were.

Known limits: a one-character query matches only a one-character run (猫
in "猫、犬"), not a character inside a longer run (猫 in "猫が好き"). A
combining mark that NFKC cannot compose (the dot of İ after casefold, an
Indic vowel sign) separates a word, on both backends alike.
"""
from __future__ import annotations

import re
import unicodedata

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
# a token that is folded and segmented: one with CJK punctuation or a
# non-ASCII letter or digit (\w that is not ASCII)
_NEEDS_FOLD = re.compile(rf"[{_PUNCT}]|(?![\x00-\x7f])\w")
# a word of any script, for the hash embedder and dedup: letters and digits,
# not _ and not a CJK letter (a CJK run gives its bigrams instead)
_WORDS = re.compile(rf"(?:(?![{_LETTERS}])[^\W_])+")
_ASCII_WORDS = re.compile(r"[a-z0-9]+")
# what splits the text between CJK runs: anything but a letter, digit, _ or -
_NONWORD = re.compile(r"[^\w-]+")
# a token of FTS5's `ascii` tokenizer: it splits on every ASCII character but
# [0-9A-Za-z], and every non-ASCII character is a token character to it
_TOKEN = re.compile(r"[0-9A-Za-z\x80-\U0010ffff]+")
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def fold(text: str) -> str:
    """NFKC and casefold: Ｇｏｏｇｌｅ -> google, ｶﾀｶﾅ -> カタカナ, Москва ->
    москва, Straße -> strasse. NFKC again after casefold, so the result is
    stable (fold(fold(x)) == fold(x)). ASCII text is only lowercased."""
    if text.isascii():
        return text.lower()
    return unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", text).casefold())


def needs_fold(token: str) -> bool:
    """Whether a token is folded and segmented: it holds a non-ASCII letter
    or digit, or CJK punctuation. ASCII is answered without the regex (19 ns
    against microseconds): this runs on every write and every query term."""
    return not token.isascii() and _NEEDS_FOLD.search(token) is not None


def words(text: str) -> list[str]:
    """The words of `text` (fold it first), in every script: Москва, αθήνα,
    القاهرة, דוד, दिल्ली (a combining mark NFKC cannot compose splits a word).
    All-ASCII text gives exactly the [a-z0-9]+ words it always gave."""
    return _ASCII_WORDS.findall(text) if text.isascii() else _WORDS.findall(text)


def has_cjk(text: str) -> bool:
    """Whether `text` holds a CJK letter or CJK punctuation."""
    return not text.isascii() and _ANY.search(text) is not None


def is_cjk_term(t: str) -> bool:
    """Whether `t` is a CJK term (a bigram or unigram of CJK letters)."""
    return _RUN.fullmatch(t) is not None


def bigrams(run: str) -> list[str]:
    """The overlapping bigrams of a CJK run; a one-character run is its unigram."""
    if len(run) < 2:
        return [run] if run else []
    return [run[i:i + 2] for i in range(len(run) - 1)]


def cjk_terms(text: str) -> list[str]:
    """The CJK terms of `text` as it is (fold it first if needed), in order,
    repeats kept. [] without CJK."""
    if not has_cjk(text):
        return []
    out: list[str] = []
    for run in _RUN.findall(text):
        out += bigrams(run)
    return out


def split(text: str) -> list[str]:
    """`text` as terms: each CJK run as its bigrams, the text between runs
    split on whatever is not a letter, digit, _ or - (kept as is). CJK
    punctuation separates and is dropped. Callers fold first."""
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


def fts_folded(content: str) -> str | None:
    """The `records.folded` column that FTS5 indexes beside `content`: None
    for text with no token to fold, so all-ASCII text pays nothing.

    The content column indexes each `ascii` token whole and lowercases only
    its ASCII letters: "Москва", "Ｇｏｏｇｌｅで働いています" or
    "東京タワーに行きました。" is one term that no query term matches. For
    each token that needs_fold(), this column holds split(fold(token)): the
    folded words and CJK bigrams that the content column misses ("москва",
    "google で働 働い ..."). A token whose terms are just the content
    column's own term (москва, café, 東京, 猫) is not repeated here: it
    would count twice in bm25."""
    if content.isascii():
        return None
    out: list[str] = []
    for tok in _TOKEN.findall(content):
        if not needs_fold(tok):
            continue
        pieces = split(fold(tok))
        if pieces == [tok.translate(_ASCII_LOWER)]:
            continue
        out += pieces
    return " ".join(out) or None


def _fold_token(m: re.Match) -> str:
    tok = m.group()
    return f" {' '.join(split(fold(tok)))} " if needs_fold(tok) else tok


def tantivy_text(content: str) -> str:
    """`content` with each token that needs_fold() replaced by
    split(fold(token)): the text the tantivy accelerator indexes, so its
    tokenizer sees the terms FTS5 indexes. Unchanged when no token needs it."""
    if content.isascii():
        return content
    return _TOKEN.sub(_fold_token, content)
