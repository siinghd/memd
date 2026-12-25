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

Combining marks. A vowel sign, a virama or a tone mark that NFKC cannot
compose (दिल्ली, เสื้อ, مُحَمَّد) is part of its word, on both backends and in
dedup and entity keys. `\\w` excludes these marks, and a word cut at each
mark is a set of single letters: a one-word forget() then deleted every
record that shared one of them. MARKS is the one list of them.

Known limits: a one-character query matches only a one-character run (猫
in "猫、犬"), not a character inside a longer run (猫 in "猫が好き"). Thai,
Lao, Khmer and Burmese put no spaces between words and get no bigrams: an
unspaced run is one term, which only that exact run finds.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice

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
# the kana voiced sound marks: NFKC composes them with their kana, and one
# that it cannot compose is no letter (a separator, as in a CJK run)
_VOICED = "\u3099\u309a"
# characters inside a word that only choose a glyph: the grapheme joiner,
# variation selectors, and the zero width joiner (Sinhala ශ්‍රී). fold() drops
# them: a word is the same word with and without them
_GLYPH = "\u034f\u180b-\u180d\u180f\u200d\ufe00-\ufe0f\U000e0100-\U000e01ef"


def _mark_ranges() -> list[tuple[int, int]]:
    """The combining marks (categories Mn and Mc) that are part of a word,
    as code point ranges: not the CJK separators above, not _GLYPH.
    Read from unicodedata, so the list is that of this Python's Unicode, as
    \\w is. The blocks of Han and Hangul syllables hold no mark: skipping
    them keeps the import cost at a few ms."""
    other = re.compile(f"[{_PUNCT}{_VOICED}{_GLYPH}]")
    out: list[tuple[int, int]] = []
    for lo, hi in ((0x300, 0x3400), (0xa000, 0xac00), (0xfb00, 0x1f000)):
        for cp in range(lo, hi):
            if unicodedata.category(chr(cp)) in ("Mn", "Mc") and not other.match(chr(cp)):
                if out and out[-1][1] == cp - 1:
                    out[-1] = (out[-1][0], cp)
                else:
                    out.append((cp, cp))
    return out


MARK_RANGES = _mark_ranges()
# the marks of words, for a character class: [\w{MARKS}] is a letter, a
# digit, _ or a mark
MARKS = "".join(chr(a) if a == b else f"{chr(a)}-{chr(b)}" for a, b in MARK_RANGES)
_MARK = re.compile(f"[{MARKS}]")
_ALNUM = re.compile(r"[^\W_]")
# a token that is folded and segmented: one with CJK punctuation, a combining
# mark (an enclosing one too: it separates), or a non-ASCII letter or digit
# (\w that is not ASCII)
_NEEDS_FOLD = re.compile(rf"[{_PUNCT}{_VOICED}{MARKS}\u20d0-\u20ff]|(?![\x00-\x7f])\w")
# Runs of combining marks. NFKC sorts each run by combining class in
# quadratic time, with the GIL held (60,000 marks: 4 s), so fold() keeps the
# first MAX_MARKS of a run, the limit of Unicode's Stream-Safe Text Format;
# no language comes near it. _MARK_RUN only finds where to look: a mark is
# never \w, but the halfwidth voiced marks are. A character decomposes to at
# most 3 marks, so a run of fewer than 10 characters is below the limit.
MAX_MARKS = 30
_MARK_RUN = re.compile("(?:[^\\w\x00-\x7f]|[\uff9e\uff9f]){10,}")
_DROP_GLYPH = re.compile(f"[{_GLYPH}]")
# A zero width non-joiner after a mark (a virama: क्‌ष) is inside a word. After
# a letter it is a separator: Persian writes affixes with it (کتاب‌ها), and
# "کتاب" must find that word (Lucene's Persian filter reads it as a space).
_DROP_ZWNJ = re.compile(f"(?<=[{MARKS}])\u200c+")
# a word of any script, for the hash embedder and dedup: letters and digits,
# not _ and not a CJK letter (a CJK run gives its bigrams instead), each
# with its combining marks
_WORDS = re.compile(rf"(?:(?![{_LETTERS}])[^\W_][{MARKS}]*)+")
_ASCII_WORDS = re.compile(r"[a-z0-9]+")
# what splits the text between CJK runs: anything but a letter (with its
# marks), digit, _ or -
_NONWORD = re.compile(rf"[^\w{MARKS}-]+")
# a compound of FTS5 `ascii` tokens: the tokenizer splits on every ASCII
# character but [0-9A-Za-z] (every non-ASCII character is a token character
# to it), and a query token such as "covid-19" or "иван@пример.рф" is a
# phrase of the tokens that ASCII punctuation joins (phrase_term), so a
# compound keeps those joins: "COVID-19疫情" is one. A quote is no join: the
# query side splits at it.
_COMPOUND = re.compile(r"[0-9A-Za-z\x80-\U0010ffff]+"
                       r"(?:[!#-/:-@\[-`{-~]+[0-9A-Za-z\x80-\U0010ffff]+)*")
# Stands in records.folded for the words that only the content column holds,
# between two compounds: without it "Иван" and "Петров" from two ends of a
# record were neighbours there, and the phrase "иван-петров" matched. It is
# one FTS5 token, and never a query term (it is no letter).
_GAP = "\u00a6"
# the folded terms of a record are at most this many times its UTF-8 size:
# NFKC can expand a character up to 18 times ("ﷺ"), CJK bigrams take ~2.3
FOLD_BUDGET = 4
# one FTS5 `ascii` token (a compound is one or more of them)
_ATOKEN = re.compile(r"[0-9A-Za-z\x80-\U0010ffff]+")
# a code point that UTF-8 cannot hold: half of a UTF-16 surrogate pair
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
# full-width sentence punctuation ！（），：；？［］｛｝: it separates, although NFKC
# makes it ASCII punctuation, which joins (phrase_term). ＠ ． ／ and the rest
# join: a full-width email is one phrase
_WIDE_STOPS = str.maketrans({c: " " for c in "！（），：；？［］｛｝"})
# FTS5 reads the posting list of each word of a phrase: "a.a.a..." of 10,000
# characters took 2.3 s on 300 records. A record with the first 64 words of a
# token in order has that token.
MAX_PHRASE_WORDS = 64
_PHRASE_WORD = re.compile(r"[^-_]+")
_POSSESSIVE = re.compile(r"['’]s$")
# joined_terms(): the longest token that people also write as one word (a URL
# or a long path is not), a comma that groups digits (50,000), a time (9:30),
# punctuation between two digits, and the contractions that make another word
# without the apostrophe (we'll, I'd, we're)
MAX_JOINED = 64
_DIGIT_GROUP = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_CLOCK = re.compile(r"(\d{1,2}):(\d{2})")
_NUMBER_PUNCT = re.compile(rf"\d[^\w{MARKS}-]+\d")
_OTHER_WORD = re.compile(r"['’](?:ll|d|re)$")


def lone_surrogate(s: str) -> int:
    """The index of the first lone surrogate in `s`, or -1. A lone surrogate
    is half of a UTF-16 pair (JSON's "\\ud83d" escape without its partner):
    it is not valid Unicode, and UTF-8 - SQLite, the logs - cannot hold it."""
    if s.isascii():
        return -1
    m = _LONE_SURROGATE.search(s)
    return m.start() if m else -1


def _holds_lone_surrogate(value) -> bool:
    # lone_surrogate() written out for the strings of a dict or a list: every
    # write reads some ten of them per event, nearly all ASCII
    if isinstance(value, str):
        return lone_surrogate(value) >= 0
    if isinstance(value, dict):
        for k in value:
            if isinstance(k, str) and not k.isascii() and lone_surrogate(k) >= 0:
                return True
        value = value.values()
    elif not isinstance(value, (list, tuple)):
        return False
    for v in value:
        if v is None:
            continue
        if isinstance(v, str):
            if not v.isascii() and lone_surrogate(v) >= 0:
                return True
        elif _holds_lone_surrogate(v):
            return True
    return False


def require_unicode(value, field: str) -> None:
    """Raise ValueError when a string in `value` (a str, or the dicts and
    lists that hold one, keys included) has a lone surrogate. The message
    names the field ("meta.tag", "events[2].content") and the index."""
    if _holds_lone_surrogate(value):   # (a field name per element is half the cost of a write)
        _name_lone_surrogate(value, field)


def _name_lone_surrogate(value, field: str) -> None:
    if isinstance(value, str):
        i = lone_surrogate(value)
        if i >= 0:
            raise ValueError(f"field {field!r} has a lone surrogate at index {i}; send valid Unicode")
    elif isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str) and lone_surrogate(k) >= 0:
                raise ValueError(f"field {field!r} has a lone surrogate at index {lone_surrogate(k)} "
                                 f"of one of its keys; send valid Unicode")
            _name_lone_surrogate(v, f"{field}.{k}" if field else str(k))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _name_lone_surrogate(v, f"{field}[{i}]")


def fold(text: str) -> str:
    """NFKC and casefold: Ｇｏｏｇｌｅ -> google, ｶﾀｶﾅ -> カタカナ, Москва ->
    москва, Straße -> strasse. NFKC again after casefold, so the result is
    stable (fold(fold(x)) == fold(x)). ASCII text is only lowercased.
    Characters that only choose a glyph are dropped (_GLYPH), and a run of
    combining marks is cut at MAX_MARKS, so the cost is linear."""
    if text.isascii():
        return text.lower()
    text = _cap_marks(_DROP_GLYPH.sub("", text))
    text = unicodedata.normalize("NFKC", text).casefold()
    if "\u200c" in text:
        text = _cap_marks(_DROP_ZWNJ.sub("", text))  # two runs can be one now
    return unicodedata.normalize("NFKC", text)


def _cap_marks(text: str) -> str:
    """`text` with at most MAX_MARKS combining marks in a run, in one pass.
    A mark is a character with a non-zero combining class, counted in the
    decomposed form: a precomposed letter brings its own marks, and some
    characters of class 0 (U+0F73, the halfwidth ﾞ) decompose to marks."""
    if _MARK_RUN.search(text) is None:
        return text
    out: list[str] = []
    pos = 0
    counts: dict[str, tuple[bool, int]] = {}  # char -> (has a base, marks at its end)

    def count(ch: str) -> tuple[bool, int]:
        got = counts.get(ch)
        if got is None:
            d = unicodedata.normalize("NFKD", ch)
            n = len(d)
            while n and unicodedata.combining(d[n - 1]):
                n -= 1
            got = counts[ch] = (n > 0, len(d) - n)
        return got

    for m in _MARK_RUN.finditer(text):
        out.append(text[pos:m.start()])
        run = count(text[m.start() - 1])[1] if m.start() else 0
        for ch in m.group():
            base, marks = count(ch)
            if base:
                run = marks
            elif run + marks > MAX_MARKS:
                continue
            else:
                run += marks
            out.append(ch)
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


def cut(text: str, n: int) -> str:
    """The first `n` characters of `text`, but never a letter without its
    marks (दि cut to द is another word): that letter goes too."""
    if len(text) <= n or _MARK.match(text[n]) is None:
        return text[:n]
    i = n
    while i > 0 and _MARK.match(text[i]):
        i -= 1
    return text[:i] or text[:n]


def needs_fold(token: str) -> bool:
    """Whether a token is folded and segmented: it holds a non-ASCII letter
    or digit, a combining mark, or CJK punctuation. ASCII is answered without the regex (19 ns
    against microseconds): this runs on every write and every query term."""
    return not token.isascii() and _NEEDS_FOLD.search(token) is not None


def words(text: str) -> list[str]:
    """The words of `text` (fold it first), in every script: Москва, αθήνα,
    القاهرة, דוד, दिल्ली (a combining mark belongs to the letter before it).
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


def segments(text: str) -> Iterator[tuple[bool, str]]:
    """`text` cut into its CJK runs (True, run) and the text between them
    (False, text). CJK punctuation separates and is dropped."""
    pos = 0
    for m in _SEG.finditer(text):
        if m.start() > pos:
            yield False, text[pos:m.start()]
        if m.group(1):
            yield True, m.group(1)
        pos = m.end()
    if pos < len(text):
        yield False, text[pos:]


def split(text: str) -> list[str]:
    """`text` as terms: each CJK run as its bigrams, the text between runs
    split on whatever is not a letter (with its marks), digit, _ or - (kept
    as is). A piece with no letter or digit is dropped. Callers fold first."""
    out: list[str] = []
    for cjk, part in segments(text):
        out += bigrams(part) if cjk else [w for w in _NONWORD.split(part) if _ALNUM.search(w)]
    return out


def phrase_term(token: str) -> str:
    """One query token as one term: the punctuation around it stripped, each
    run of punctuation inside it one "-". Both lexical backends split a
    record at punctuation and read a quoted term with a "-" as a phrase, so
    jane.doe@example.com is the phrase `jane doe example com`: the address,
    not each record that has one of its words. A possessive 's is dropped:
    "Alice's" finds "Alice" as well as "Alice's". The phrase is the first
    MAX_PHRASE_WORDS words. Lowercase or fold first."""
    term = "-".join(p for p in _NONWORD.split(_POSSESSIVE.sub("", _strip(token))) if p)
    if len(term) > 2 * MAX_PHRASE_WORDS:
        m = next(islice(_PHRASE_WORD.finditer(term), MAX_PHRASE_WORDS, None), None)
        if m is not None:
            term = term[:m.start()].rstrip("-_")
    return term


def _strip(token: str) -> str:
    """`token` without the punctuation around it (- and _ stay)."""
    n = len(token)
    a = _NONWORD.match(token)
    i = a.end() if a else 0
    while n > i and _NONWORD.match(token[n - 1]):
        n -= 1
    return token[i:n]


def joined_terms(token: str) -> list[str]:
    """The other spellings of a token with punctuation inside it: its parts
    as one word (Ph.D. -> phd, Node.js -> nodejs, 1990's -> 1990 and 1990s).
    Such a term holds every part, so it is no weaker evidence than the
    phrase. Punctuation between two digits is part of the number and stays:
    1.2.3 is not 123, and 10.42.7.19 is not 1042719. Only a comma that
    groups digits (50,000) and the colon of a time (9:30) can go. Lowercase
    or fold first."""
    if len(token) > 4 * MAX_JOINED:
        return []
    token = _strip(token)
    if len(token) > MAX_JOINED or _NONWORD.search(token) is None or _OTHER_WORD.search(token):
        return []
    out = []
    for t in dict.fromkeys((_POSSESSIVE.sub("", token), token)):
        t = _DIGIT_GROUP.sub("", _CLOCK.sub(r"\1\2", t) if _CLOCK.fullmatch(t) else t)
        out.append(_NONWORD.sub("-" if _NUMBER_PUNCT.search(t) else "", t))
    return out


def token_terms(token: str) -> list[str]:
    """The terms of one query token without CJK: its phrase_term() first,
    then its joined_terms(). Lowercase or fold first."""
    return list(dict.fromkeys(t for t in (phrase_term(token), *joined_terms(token)) if t))


def query_terms(token: str) -> list[list[str]]:
    """The terms of one query token that needs_fold(), folded: a list for
    each CJK bigram, and the token_terms() of each text between CJK runs."""
    out: list[list[str]] = []
    for chunk in fold(token.translate(_WIDE_STOPS)).replace('"', " ").split():
        for cjk, part in segments(chunk):
            if cjk:
                out += [[b] for b in bigrams(part)]
            elif _ALNUM.search(part):
                out.append(token_terms(part))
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


def _own_terms(compound: str, pieces: list[str]) -> bool:
    """Whether `pieces`, the folded terms of `compound`, are just the terms
    that FTS5's content column holds for it (москва, café.com, 東京, 猫)."""
    return ([t for p in pieces for t in _ATOKEN.findall(p)]
            == _ATOKEN.findall(compound.translate(_ASCII_LOWER)))


@dataclass(frozen=True)
class _Folded:
    """A compound that needs_fold(): its place in the content and its terms."""

    start: int
    end: int
    pieces: list[str]   # split(fold(compound))
    own: bool           # the content column holds the same terms (_own_terms)
    kept: list[str]     # the pieces within the budget
    gap: bool           # _GAP stands before it


def _folded(content: str) -> Iterator[_Folded]:
    """The compounds of `content` that need a fold. Both backends read this
    one list, so the budget cuts the same terms from both."""
    budget = FOLD_BUDGET * _utf8_len(content)
    used = 0
    last = None      # the last kept term
    skipped = False  # words since then that only the content column holds
    for m in _COMPOUND.finditer(content):
        comp = m.group()
        pieces = split(fold(comp)) if needs_fold(comp) else None
        if pieces is None:
            skipped = True
            continue
        if _own_terms(comp, pieces):
            skipped = True
            yield _Folded(m.start(), m.end(), pieces, True, pieces, False)
            continue
        # a CJK term is never part of a phrase: only words need the gap
        gap = bool(skipped and last and pieces and not is_cjk_term(last) and not is_cjk_term(pieces[0]))
        if gap and used <= budget:
            used += _utf8_len(_GAP) + 1
        kept = []
        for p in pieces:
            if used <= budget:
                used += _utf8_len(p) + 1
                if used <= budget:
                    kept.append(p)
        if kept:
            last, skipped = kept[-1], False
        yield _Folded(m.start(), m.end(), pieces, False, kept, gap)


def fts_folded(content: str) -> str | None:
    """The `records.folded` column that FTS5 indexes beside `content`: None
    for text with no token to fold, so all-ASCII text pays nothing.

    The content column indexes each `ascii` token whole and lowercases only
    its ASCII letters: "Москва", "Ｇｏｏｇｌｅで働いています" or
    "東京タワーに行きました。" is one term that no query term matches. For
    each compound (_COMPOUND) that needs_fold(), this column holds
    split(fold(compound)): the folded words and CJK bigrams that the content
    column misses ("москва", "google で働 働い ..."), and the other parts
    that ASCII punctuation joins to them ("covid-19 疫情 ...": the phrase
    covid 19 is then in one column, as a phrase cannot cross two). Those
    parts are in both columns, so they count twice in bm25 ("covid" in
    "COVID-19疫情": once in content, once here). A compound whose terms are
    just the content column's own terms (_own_terms) is not repeated here:
    it would count twice too. _GAP stands between two compounds that words
    of the content column separate. The column is at most FOLD_BUDGET times
    the size of the content, cut between two terms."""
    if content.isascii():
        return None
    out: list[str] = []
    for f in _folded(content):
        if f.own:
            continue
        if f.gap and f.kept:
            out.append(_GAP)
        out += f.kept
        if len(f.kept) < len(f.pieces):
            break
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
    out: list[str] = []
    pos = 0
    for f in _folded(content):
        out.append(content[pos:f.start])
        pos = f.end
        kept = f.kept
        if len(kept) < len(f.pieces):  # cut by the budget: as FTS5 holds it
            kept = kept + [t for t in _ATOKEN.findall(content[f.start:f.end])
                           if t.isascii() or _own_terms(t, split(fold(t)))]
        out.append(f" {' '.join(kept)} ")
    out.append(content[pos:])
    return "".join(out)
