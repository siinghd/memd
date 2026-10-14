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
# combining marks: in decomposed (NFD) text "café" is "cafe" and U+0301,
# which NFKC composes again
_MARKS = "\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f\u3099\u309a"
# a token that is folded and segmented: one with CJK punctuation, a combining
# mark, or a non-ASCII letter or digit (\w that is not ASCII)
_NEEDS_FOLD = re.compile(rf"[{_PUNCT}{_MARKS}]|(?![\x00-\x7f])\w")
# a word of any script, for the hash embedder and dedup: letters and digits,
# not _ and not a CJK letter (a CJK run gives its bigrams instead)
_WORDS = re.compile(rf"(?:(?![{_LETTERS}])[^\W_])+")
_ASCII_WORDS = re.compile(r"[a-z0-9]+")
# what splits the text between CJK runs: anything but a letter, digit, _ or -
_NONWORD = re.compile(r"[^\w-]+")
# a compound of FTS5 `ascii` tokens: the tokenizer splits on every ASCII
# character but [0-9A-Za-z] (every non-ASCII character is a token character
# to it), and a query term such as "covid-19" is a phrase of the tokens that
# - or _ joins, so a compound keeps those joins: "COVID-19疫情" is one
_COMPOUND = re.compile(r"[0-9A-Za-z\x80-\U0010ffff]+(?:[-_]+[0-9A-Za-z\x80-\U0010ffff]+)*")
# the folded terms of a record are at most this many times its UTF-8 size:
# NFKC can expand a character up to 18 times ("ﷺ"), CJK bigrams take ~2.3
FOLD_BUDGET = 4
# one FTS5 `ascii` token (a compound is one or more of them)
_ATOKEN = re.compile(r"[0-9A-Za-z\x80-\U0010ffff]+")
# a code point that UTF-8 cannot hold: half of a UTF-16 surrogate pair
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def lone_surrogate(s: str) -> int:
    """The index of the first lone surrogate in `s`, or -1. A lone surrogate
    is half of a UTF-16 pair (JSON's "\\ud83d" escape without its partner):
    it is not valid Unicode, and UTF-8 - SQLite, the logs - cannot hold it."""
    if s.isascii():
        return -1
    m = _LONE_SURROGATE.search(s)
    return m.start() if m else -1


def require_unicode(value, field: str) -> None:
    """Raise ValueError when a string in `value` (a str, or the dicts and
    lists that hold one, keys included) has a lone surrogate. The message
    names the field ("meta.tag", "events[2].content") and the index."""
    if isinstance(value, str):
        i = lone_surrogate(value)
        if i >= 0:
            raise ValueError(f"field {field!r} has a lone surrogate at index {i}; send valid Unicode")
    elif isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str) and lone_surrogate(k) >= 0:
                raise ValueError(f"field {field!r} has a lone surrogate at index {lone_surrogate(k)} "
                                 f"of one of its keys; send valid Unicode")
            require_unicode(v, f"{field}.{k}" if field else str(k))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            require_unicode(v, f"{field}[{i}]")


def fold(text: str) -> str:
    """NFKC and casefold: Ｇｏｏｇｌｅ -> google, ｶﾀｶﾅ -> カタカナ, Москва ->
    москва, Straße -> strasse. NFKC again after casefold, so the result is
    stable (fold(fold(x)) == fold(x)). ASCII text is only lowercased."""
    if text.isascii():
        return text.lower()
    return unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", text).casefold())


def needs_fold(token: str) -> bool:
    """Whether a token is folded and segmented: it holds a non-ASCII letter
    or digit, a combining mark, or CJK punctuation. ASCII is answered without the regex (19 ns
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
            out += [w for w in _NONWORD.split(text[pos:m.start()]) if w.strip("-_")]
        if m.group(1):
            out += bigrams(m.group(1))
        pos = m.end()
    if pos < len(text):
        out += [w for w in _NONWORD.split(text[pos:]) if w.strip("-_")]
    return out


def spread(items: list, k: int) -> list:
    """`k` of `items`, spread evenly from the first to the last, in order
    (all of them if there are no more than k). Deterministic."""
    n = len(items)
    if n <= k:
        return list(items)
    return [items[i * (n - 1) // (k - 1)] for i in range(k)]


def _utf8_len(s: str) -> int:
    return len(s.encode("utf-8", "surrogatepass"))


def _pieces(compound: str) -> list[str] | None:
    """split(fold(compound)) for a compound that needs_fold(), or None: it
    needs no fold, or its terms are the content column's own term."""
    if not needs_fold(compound):
        return None
    pieces = split(fold(compound))
    return None if pieces == [compound.translate(_ASCII_LOWER)] else pieces


def fts_folded(content: str) -> str | None:
    """The `records.folded` column that FTS5 indexes beside `content`: None
    for text with no token to fold, so all-ASCII text pays nothing.

    The content column indexes each `ascii` token whole and lowercases only
    its ASCII letters: "Москва", "Ｇｏｏｇｌｅで働いています" or
    "東京タワーに行きました。" is one term that no query term matches. For
    each compound (_COMPOUND) that needs_fold(), this column holds
    split(fold(compound)): the folded words and CJK bigrams that the content
    column misses ("москва", "google で働 働い ..."), and the ASCII parts
    that - or _ joins to them ("covid-19 疫情 ...": the phrase covid 19 is
    then in one column). Those ASCII parts are in both columns, so they
    count twice in bm25 ("covid" in "COVID-19疫情": once in content, once
    here). A compound whose terms are just the content column's own term
    (москва, café, 東京, 猫) is not repeated here: it would count twice too.
    The column is at most FOLD_BUDGET times the size of the content, cut
    between two terms."""
    if content.isascii():
        return None
    budget = FOLD_BUDGET * _utf8_len(content)
    used = 0
    out: list[str] = []
    for comp in _COMPOUND.findall(content):
        for p in _pieces(comp) or ():
            used += _utf8_len(p) + 1
            if used > budget:
                return " ".join(out) or None
            out.append(p)
    return " ".join(out) or None


def tantivy_text(content: str) -> str:
    """`content` with each compound that needs_fold() replaced by
    split(fold(compound)): the text the tantivy accelerator indexes, so its
    tokenizer sees the terms FTS5 indexes. The replacements stop where
    fts_folded() stops (the same budget, the same terms). Past that point a
    compound keeps only the terms that FTS5's content column holds for it
    and a query can match: its ASCII tokens, and a token that is its own
    folded term. Unchanged when no compound needs a fold."""
    if content.isascii():
        return content
    budget = FOLD_BUDGET * _utf8_len(content)
    used = 0
    out: list[str] = []
    pos = 0
    for m in _COMPOUND.finditer(content):
        comp = m.group()
        if not needs_fold(comp):
            continue
        out.append(content[pos:m.start()])
        pos = m.end()
        pieces = split(fold(comp))
        if pieces == [comp.translate(_ASCII_LOWER)]:
            out.append(f" {pieces[0]} ")  # the content column's own term: no budget
            continue
        kept = []
        for p in pieces:
            if used <= budget:
                used += _utf8_len(p) + 1
                if used <= budget:
                    kept.append(p)
        if len(kept) < len(pieces):  # cut by the budget: as FTS5 holds it
            kept += [t for t in _ATOKEN.findall(comp)
                     if t.isascii() or split(fold(t)) == [t.translate(_ASCII_LOWER)]]
        out.append(f" {' '.join(kept)} ")
    out.append(content[pos:])
    return "".join(out)
