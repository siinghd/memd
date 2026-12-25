"""Extractor contract: raw segments -> candidate facts.

Contract rules:
  - Extraction is a *derived index build*: re-runnable, versioned, never the
    only copy of information (raw lane is retained).
  - Every fact carries `entity_keys` (normalized cluster keys) and `lineage`
    (the raw record ids it came from).
  - Trust-tier propagation: facts inherit the *cap* of their sources'
    tiers - extraction from untrusted raw can never mint higher-trust facts.
  - Conservative by default: precision over recall; consolidation resolves
    conflicts cluster-locally via supersedence, never globally.

Providers: LLMExtractor (BYO OpenAI-compatible key) and HeuristicExtractor
(high-precision patterns; keeps the fact lane functional with zero keys).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from memd.core import textnorm
from memd.core.schema import ExtractorInfo, MemoryRecord, Source

PROMPT_VERSION = "v2"
# the key of a fact that has no entity key: never a cluster (two keyless facts
# are unrelated: see consolidation._cluster_keys)
GENERIC_ENTITY_KEY = "fact.general"
DEFAULT_MAX_TOKENS = 4096   # output tokens per extraction call
DEFAULT_TIMEOUT_S = 120.0   # an extraction call is cut off after this (LLMExtractor._complete)
DEFAULT_MAX_RESPONSE_BYTES = 4 * 1024 * 1024  # a reply larger than this is refused unread


@dataclass
class ExtractedFact:
    content: str
    entity_keys: list[str] = field(default_factory=list)
    lineage: list[str] = field(default_factory=list)
    # the extractor that made it, when not the configured one (a failed LLM
    # call's turns go through the pattern extractor)
    extractor: ExtractorInfo | None = None
    # the keys under which 0.5.2 filed this statement, when they are others:
    # places to look for its old form (HeuristicExtractor.keys_of_old_form)
    old_keys: list[str] = field(default_factory=list)


class Extraction(list):
    """The facts of one extract() call, plus `errors`: the reason of each
    provider call that failed, `failed_records`: the turns of those calls
    (they went through the pattern extractor instead), and
    `failed_by_reason`: those turns by failure reason. An extractor that
    returns a plain list had none."""

    def __init__(self, facts=(), errors=()):
        super().__init__(facts)
        self.errors: list[str] = list(errors)
        self.failed_records = 0
        self.failed_by_reason: dict[str, int] = {}


# The failure reasons of a call that got a reply from the provider. The
# provider can bill such a call, so the hosted meter counts its turns. The
# other reasons (http_status, transport, timeout, error) have no billable
# reply.
REPLY_FAILURES = frozenset({"malformed", "empty", "truncated", "oversize"})


# what a key part is not made of; a vowel sign is part of its letter: "दिन"
# (day) and "दान" (donation) were both "द_न", so one superseded the other
_NOT_KEY = re.compile(rf"[^\w.{textnorm.MARKS}-]+")
_NOT_SLUG = re.compile(rf"(?:_|[^\w{textnorm.MARKS}])+")


class ExtractionError(Exception):
    """A provider reply with no usable facts; `reason` is a metric label."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def normalize_entity_key(key: str) -> str:
    """A cluster key: folded (NFKC, casefold), letters (of any script, with
    their combining marks), digits, ".", "_" and "-" kept, every other run
    of characters one "_". All-ASCII keys come out exactly as before ("User.Employer" ->
    "user.employer"). Non-ASCII letters used to become "_" and be stripped,
    so two different CJK keys ("用户.城市", "用户.名字") were both "." and a
    new fact on one superseded the other. A key with no letter or digit is
    "": the callers drop it, so it is in no cluster."""
    k = textnorm.fold(key.strip())
    k = _NOT_KEY.sub("_", k)
    k = re.sub(r"_+", "_", k).strip("_")
    k = textnorm.cut(k, 120)
    return k if any(ch.isalnum() for ch in k) else ""


def slug(s: str, max_len: int = 40) -> str:
    """`s` folded (NFKC, casefold) as a key part: letters (with their
    combining marks) and digits of any script, every other run of characters
    one "_". All-ASCII text gives what it always gave ("Vim/Neovim!!" -> "vim_neovim"). It kept only [a-z0-9],
    so "I prefer чай" and "I prefer 寿司" both had the key user.pref. and
    superseded each other."""
    s = _NOT_SLUG.sub("_", textnorm.fold(s.strip())).strip("_")
    return textnorm.cut(s, max_len)


class Extractor(ABC):
    name: str = "base"
    prompt_version: str = "v1"

    @abstractmethod
    def extract(self, records: list[MemoryRecord]) -> list[ExtractedFact]: ...

    def cap_source_tier(self, facts: list[ExtractedFact], sources: list[MemoryRecord]) -> list[ExtractedFact]:
        return facts


def min_source_tier(records: list[MemoryRecord]) -> Source:
    if not records:
        return Source.IMPORT
    return min((r.provenance.source for r in records), key=lambda s: int(s))


def _value_slug(s: str, max_len: int) -> str:
    """slug(s, max_len), with a hash of the whole text when it is cut: two
    long statements with the same start must not share a key."""
    full = slug(s, len(s) * 4)  # folding can lengthen a text
    if len(full) <= max_len:
        return full
    return f"{full[:max_len]}_{hashlib.sha256(full.encode()).hexdigest()[:8]}"


def _flat(text: str) -> str:
    """`text` with each run of whitespace as one space, or one line break. A
    run that several parts of a pattern can match ("\\s+.{1,100}?\\s+") took
    quadratic time: 10 s for a turn of 2 KB."""
    # a single space, by far the most frequent run, stays as it is: a function
    # call for each one took a third of the time of the extractor
    return re.sub(r"\s{2,}|[^\S ]", lambda m: "\n" if "\n" in m.group() else " ", text.strip())


def _folded(flat: str) -> str:
    """_flat text for the _WORDS_OF check: casefold as re.I compares (ſ is
    s, the Kelvin sign is k), and one kind of space."""
    return flat.casefold().replace("\n", " ")


# The patterns read _flat text and the length of each value is bounded, so
# their time is linear in the length of a turn.
_TEXT = r".{1,400}?"
# the end of a value: punctuation only before a space, so that "python3.12"
# and "./ship.sh" are not cut at their dot
_END = r"(?:[.,;!](?=[\s\"'`)\]]|$)|$)"
# "my editor is now Emacs": the adverb is not the value
_NOW = r"(?:(?:now|currently|still)\s+)?"
# the words that may stand between "I" and "work": all others ("not", "no
# longer", "used to", "would love to") make it no statement of a current job
_AT_WORK = (r"(?:(?:now|currently|presently|still|just|recently|also|actually|really|mainly|mostly|"
            r"do|(?:have )?been|(?:started|began)(?: to)?)\s+){0,3}?")
_NAME = r"[A-Z][\w'-]*"
# capitalised words after "call me" / "my name is" that are not a name
_NOT_A_NAME = frozenset("""
    monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thur thurs fri sat sun
    today tonight tomorrow later soon now again back asap anytime sometime whenever when if once after before
    at on in by from maybe please not no never
""".split())
# a value that starts with one of these is no value ("my editor is not vim",
# "I work for a bank", "I moved to the new office")
_NEGATIONS = frozenset("not no never none neither now currently still".split())
_DETERMINERS = frozenset("a an the my your his her its our their this that these those".split())
# "I work at home", "at night", "for free", "for myself": no employer
_NOT_AN_EMPLOYER = frozenset("""
    home work school night nights noon midnight dawn weekends times first last least most all once both
    free fun money cash peanuts myself himself herself ourselves me us you him them it people clients customers
    different several many some two three various multiple hours days weeks months years
""".split())
_CLOCK_TIME = re.compile(r"\d+(?:am|pm)?", re.I)
_PRONOUNS = frozenset("it this that them these those".split())
# "... for CI now" states the same purpose as "... for CI": with the adverb in
# the key, the update did not replace the old tool
_TIME_WORDS = (r"(?:right )?now|currently|nowadays|these days|from now on|going forward|"
               r"at (?:the moment|present)|any ?more")
_QUALIFIER = re.compile(
    rf"(?:^|[ ,]+)(?:{_TIME_WORDS}|today|since .+|instead(?: of .+)?|rather than .+)$", re.I)
# At the end of a rule, only words that cannot change which rule it is: "use
# const instead of var" and "use const instead of let" are two rules, and so
# are "never deploy" and "never deploy today"
_SINCE_DATE = (r"since (?:(?:early|late|mid|last|this|the (?:start|beginning|end) of)[ -]){0,2}"
               r"(?:(?:jan|febr?)(?:uary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|"
               r"oct(?:ober)?|(?:nov|dec)(?:ember)?|(?:mon|tues|wednes|thurs|fri|satur|sun)day|"
               r"spring|summer|autumn|fall|winter|week|month|quarter|year|yesterday|today|q[1-4]|v?\d[\w./-]*)"
               r"(?:,? \d[\w./-]*){0,2}")
_RULE_QUALIFIER = re.compile(rf"[ ,]+(?:{_TIME_WORDS}|{_SINCE_DATE})$", re.I)
# "Slack for alerts and PagerDuty for on-call": the key of Slack ends at the
# "and". A capital letter tells the second tool from a longer purpose ("Kafka
# for logs and metrics for the platform"), and it has the same preposition as
# the first tool ("Terraform for AWS and GCP to manage infra" names one tool).
_NEXT_TOOL = re.compile(r"[ \n]+(?:and|but|while|plus|&)[ \n]+(?:(?i:(?:also[ \n]+)?we[ \n]+(?:also[ \n]+)?use)\b|"
                        r"[A-Z][\w.+#-]*(?:[ \n]+[\w.+#-]+){0,3}?[ \n]+(?P<prep>for|to)\b)")
# "calls with Alice and Bob for sales": the "and" joins two names
_JOINS_NAMES = re.compile(r"\b(?:with|between|from|by)[ \n]+[A-Z][\w.+#-]*$")
_ENDED = re.compile(r"\b(?:no (?:more|longer)|any ?more)$", re.I)
_NOT = r"\b(?:not|never|cannot|dont|doesnt|didnt)|n['’]t"
_NEGATED_BEFORE = re.compile(rf"(?:{_NOT})\s+(?:\w+\s+)?$", re.I)
# "I do not think I work at X", "if we use X for Y": not stated as true
_DOUBT_BEFORE = re.compile(
    rf"(?:(?:{_NOT})\s+(?:\w+\s+)?(?:think|believe|say|said|claim|mean)(?:\s+that)?|"
    r"\b(?:if|unless|whether|wish|imagine|suppose|pretend))(?:\s+\w+){0,2}\s+$", re.I)
# "always"/"never" is a rule at the start of a clause and after the words
# below. After another word it is a remark: "tests never pass on CI", "I
# always forget my keys", "you can always call me". "and", "but" and similar
# words start a rule only where a sentence starts: "I like Vim, but never use
# it at work" is a remark.
_ALSO = r"(?:(?:also|then|just)\s+)*"
_MODAL = r"(?:should|must|shall|will|(?:need|have)\s+to)"
_PEOPLE = (r"(?:team|(?:ai\s+|coding\s+)?agents?|assistants?|bots?|developers?|devs?|engineers?|contributors?|"
           r"reviewers?|maintainers?|members?|everyone|everybody)")
_RULE_BEFORE = re.compile(
    r"(?:"
    # the start of a sentence, and words that can come first in it
    r"(?:^|\n|[^\w\s'’,]\s*)(?:(?:and|but|just|ok|okay|yes|yeah|so|then|also|please),?\s+)*"
    r"|,\s*(?:(?:so|then|also|please)\s+)*"
    r"|['’]"
    r"|\b(?:(?:please|let['’]?s|so"
    rf"|we(?:\s+{_MODAL})?|you\s+(?:should|must|(?:need|have)\s+to)"
    r"|(?:remember|sure|want\s+you)\s+to"
    r"|(?:i|we)\s+(?:(?:also|just|really)\s+)?need\s+you\s+to"
    r"|(?:would|(?<=['’])d)\s+(?:(?:also|just|really)\s+)?like\s+you\s+to"
    rf"|it(?:\s+is|['’]s)\s+(?:(?:also|very|really|extremely)\s+)?important\s+to)\s+{_ALSO})"
    rf"|(?:^|\n|[^\w\s'’]\s*)(?:(?:and|but|so|also|all|of|the|our|every|each)\s+)*{_PEOPLE}\s+(?:should|must)\s+{_ALSO}"
    r")(?:(?:do|try\s+to)\s+)?$", re.I)
# "once the tests pass then always tag": "if" and "when" can be anywhere in the
# clause, the others only at its start ("it broke once and then always failed")
_CONDITION_BEFORE = re.compile(
    r"(?:\b(?:if|when|whenever|unless)"
    r"|(?:^|\n|[^\w\s'’]\s*)(?:(?:and|but|just|ok|okay|yes|yeah|so|also|please)\s+)*(?:once|after|before))\b"
    rf"[^.,;:!?\n]*(?<!\bi)(?<!\bhe)(?<!\bshe)(?<!\bthey)\sthen\s+{_ALSO}$", re.I)
_THEN_BEFORE = re.compile(rf"\bthen\s+{_ALSO}$", re.I)
# "I don't want you to always ask", "it is not important to always rebase". The
# negated clause ends at punctuation, a dash, a bracket or a slash ("don't use
# npm - always use pnpm"), and before a new instruction ("don't guess and
# please always ask"). Quotes, "**", "(yet)" and "dev/ops" do not end it.
_CLAUSE_PART = r"(?:[^\S\n]|[\w'’\"“”*`]|\([^()\n]*\)|(?<=\w)[-/](?=\w))"
_NOT_A_RULE_BEFORE = re.compile(
    rf"(?:{_NOT})\b(?:-\Z"
    # "I don't think we can wait and we should always deploy": all of it
    rf"|\s+(?:\w+\s+)?(?:think|believe|say|mean|claim)\b(?:(?!\b(?:so|then|please|but)\b){_CLAUSE_PART})*\Z"
    r"|(?:(?!\b(?:so|then|please|but)\b|\band\s+(?:remember|(?:make|be)\s+sure|let|"
    rf"(?:you|we)\s+(?:must|should|need|have))\b){_CLAUSE_PART})*\Z)", re.I)
# "It builds. But always fails on CI": after these words, "always" and "never"
# also start a remark without a subject. A rule has an imperative there: not
# an article, not a verb with "-s".
_LOOSE_START = re.compile(rf"\b(?:and|but|just|ok|okay|yes|yeah|then),?\s+{_ALSO}$", re.I)
_NOT_AN_IMPERATIVE = re.compile(
    r"(?:a|an|the|my|your|his|her|its|our|their|this|that|these|those|in|once|is|was|has|will|would|can|could|"
    r"quite|too|very|so|enough|happy|glad|good|nice|great|fun|late|slow|easy|\w+[^\Waius]s)(?![\w-])", re.I)
# "we never used Jenkins", "we never had one": the past, not a rule
_PAST = re.compile(r"(?:have|had|been|was|were|got|did|went|saw|said|made|found|knew|thought|heard|"
                   r"(?!embed\b|shed\b)\w*[^\We]ed)\b", re.I)

# the clause of a match is a question: "do I work at Initech?" states nothing
_QUESTION = re.compile(r"(?:[^.,;!?\n]|[.,;!?](?!\s|$)){0,400}\?(?:\s|$)")


def _rule_key(rule: str) -> str:
    """A policy is keyed on the whole rule, without "always"/"never": "never
    X" replaces "always X", and no other rule. "never X anymore" too."""
    return "policy." + _value_slug(HeuristicExtractor._without_qualifier(rule, _RULE_QUALIFIER), 40)


def _old_value(value: str) -> str:
    """`value` as 0.5.2 stored it: cut at the first punctuation."""
    return re.sub(r"(?<=.)[.,;!].*", "", value, flags=re.S).strip()


def _old_key(key: str, groups: list[str]) -> str | None:
    """The key of a statement in 0.5.2, for the keys whose form changed."""
    if key == "repo.":
        return "repo.build_cmd"
    if key == "tool.":
        word = re.match(r"\w+", groups[1])
        part, n = word.group() if word else "", 40
    elif key == "policy.":
        part, n = _old_value(groups[1]).split()[0], 16
    elif key in ("user.pref.", "user.avoid."):
        part, n = _old_value(groups[0]), 24
    else:
        return None
    return (key + re.sub(r"[^a-z0-9]+", "_", part.lower()).strip("_")[:n]).strip("_")


class HeuristicExtractor(Extractor):
    """High-precision pattern extraction. Zero keys, zero network.

    Facts are rewritten as standalone third-person statements (same contract
    as the LLM prompt) keyed to canonical entity keys so supersedence works
    out of the box. Original wording kept in meta.verbatim."""

    name = "heuristic"

    # (pattern, entity key). A key that ends with "." is completed with the
    # statement (_full_key). The names are case-sensitive: with re.I,
    # "call me tomorrow" made "tomorrow" the user's name.
    _PATTERNS: list[tuple[re.Pattern, str]] = [
        # identity
        (re.compile(rf"\b(?i:my name is)[ \t]+({_NAME}(?:[ \t](?!I\b){_NAME})?)"), "user.name"),
        (re.compile(rf"\b(?i:call me|i(?:['’]m| am) called)[ \t]+({_NAME})"), "user.name"),
        # employment
        (re.compile(rf"\bi(?:\s+am|['’](?:m|ve))?\s+{_AT_WORK}work(?:ing)?\s+(?:at|for)\s+([A-Za-z0-9&.-]+)",
                    re.I), "user.employer"),
        (re.compile(rf"\bmy employer is\s+{_NOW}([A-Za-z0-9&.-]+)", re.I), "user.employer"),
        # location
        (re.compile(rf"\bi\s+{_NOW}(?:live|moved|relocated)\s+(?:to|in)\s+([A-Za-z .'-]{{1,100}}?){_END}",
                    re.I), "user.city"),
        # deployment / tooling
        (re.compile(rf"\bwe\s+(?:deploy|ship|release)\s+(?:with|using|via)\s+({_TEXT}){_END}", re.I), "team.deploy_cmd"),
        (re.compile(rf"\bthe\s+(?:deploy|deployment)\s+command\s+is\s+{_NOW}({_TEXT}){_END}", re.I),
         "team.deploy_cmd"),
        (re.compile(rf"\bthe\s+(build|test|run)\s+command\s+is\s+{_NOW}({_TEXT}){_END}", re.I), "repo."),
        # editors
        (re.compile(rf"\bmy editor is\s+{_NOW}([\w.-]+)", re.I), "user.editor"),
        (re.compile(r"\b(?:i|we)\s+(?:switched|moved)\s+(?:my |our )?editor\s+to\s+([\w.-]+)", re.I), "user.editor"),
        (re.compile(rf"\bi\s+{_NOW}use\s+([\w.-]+)\s+as\s+my\s+editor", re.I), "user.editor"),
        # preferences
        (re.compile(rf"\bwe\s+{_NOW}use\s+(?!(?:for|to)\b)(.{{1,100}}?)\s+(?:for|to)\s+(.{{1,200}}?){_END}",
                    re.I), "tool."),
        (re.compile(rf"\b(?:i|we)\s+(?:prefer|like)\s+({_TEXT}){_END}", re.I), "user.pref."),
        (re.compile(rf"\b(?:i|we)\s+(?:hate|dislike|avoid|don['’]t like|do not like)\s+({_TEXT}){_END}", re.I),
         "user.avoid."),
        (re.compile(rf"\b(always|never)\s+(?!mind\b|again(?:[.,;!?]|$))([a-z].{{0,400}}?){_END}", re.I), "policy."),
        # contact / environment
        (re.compile(rf"\bmy\s+(?:email|e-mail)\s+is\s+{_NOW}(\S+@\S+)", re.I), "user.email"),
        (re.compile(rf"\bmy\s+(?:timezone|tz)\s+is\s+{_NOW}([\w/+_-]+)", re.I), "user.timezone"),
        (re.compile(r"\bi\s+use\s+(?:a\s+)?([\w-]+)\s+(?:laptop|machine|computer)", re.I), "user.machine"),
    ]

    # For each pattern, words of which a match has at least one (_folded).
    # Most turns state no fact: this check is much cheaper than the pattern.
    _WORDS_OF: list[tuple[str, ...]] = [
        ("my name is",), ("call me", " called"),
        ("work",), ("my employer is",),
        ("live ", "moved ", "relocated "),
        ("we deploy ", "we ship ", "we release "), ("command is ",), ("command is ",),
        ("my editor is",), ("editor to ",), ("as my editor",),
        ("we use ", "we now use ", "we currently use ", "we still use "),
        ("i prefer ", "we prefer ", "i like ", "we like "),
        ("i hate ", "we hate ", "dislike ", "avoid ", "t like "),
        ("always ", "never "),
        ("mail is ",), ("timezone is ", "tz is "), (" laptop", " machine", " computer"),
    ]

    def extract(self, records: list[MemoryRecord]) -> list[ExtractedFact]:
        facts: list[ExtractedFact] = []
        # resolve display names within the batch so facts read as standalone
        # third-person statements about the person, not opaque user ids
        texts = [_flat(rec.content) for rec in records]
        name_map = self._batch_names(records, texts)
        for rec, text in zip(records, texts):
            if not text or rec.kind not in ("raw_event", "procedure"):
                continue
            subject_id = rec.scope.user or rec.scope.agent or rec.scope.org or "the user"
            subject = name_map.get(subject_id, subject_id)
            low = _folded(text)
            for (pat, key), words in zip(self._PATTERNS, self._WORDS_OF):
                groups = self._first_statement(pat, key, text) if any(w in low for w in words) else None
                if groups is None:
                    continue
                old_key = _old_key(key, groups)
                key = self._full_key(key, groups)
                nkey = normalize_entity_key(key) if key else ""
                ekeys = [nkey] if nkey else []
                content = self._third_person(nkey, subject, groups)
                facts.append(
                    ExtractedFact(content=content, entity_keys=ekeys, lineage=[rec.id],
                                  old_keys=[old_key] if old_key and old_key != nkey else [])
                )
        # a repeat of the latest value on its key adds nothing; a value that
        # comes back after another one is a change, and one user's statement
        # is not a repeat of another's
        scopes = {r.id: (r.scope.org, r.scope.agent, r.scope.user) for r in records}
        latest: dict[tuple, str] = {}
        out = []
        for f in facts:
            slot = (scopes[f.lineage[0]], tuple(f.entity_keys))
            if latest.get(slot) == f.content:
                continue
            latest[slot] = f.content
            out.append(f)
        return out

    @staticmethod
    def _without_qualifier(value: str, qualifier: re.Pattern = _QUALIFIER) -> str:
        while (m := qualifier.search(value)) is not None:
            value = value[:m.start()]
        return value

    @staticmethod
    def _first_purpose(purpose: str, preposition: str) -> str:
        """The part of a tool's purpose before a second tool. Only the key
        uses it: the fact keeps the full text."""
        cut = _NEXT_TOOL.search(purpose)
        if cut is None:
            return purpose
        prep = cut.group("prep")
        if prep and (prep != preposition or _JOINS_NAMES.search(purpose, 0, cut.start())):
            return purpose
        return purpose[:cut.start()]

    @classmethod
    def _first_statement(cls, pat: re.Pattern, key: str, text: str) -> list[str] | None:
        """The groups of the first match in `text` that states a fact (for a
        tool also the purpose for its key: _first_purpose). A
        match that a word around it turns into another meaning is skipped:
        no fact is better than a wrong one, which would supersede the right
        one (the raw turn is kept in any case)."""
        for m in pat.finditer(text):
            groups = [g.strip() for g in m.groups() if g and g.strip()]
            ended = bool(groups) and key != "policy." and _ENDED.search(groups[-1]) is not None
            if key == "tool." and len(groups) == 2:
                groups.append(cls._first_purpose(groups[1], text[m.end(1):m.start(2)].strip().lower()))
            if key in ("tool.", "user.city"):
                groups = [cls._without_qualifier(g) for g in groups]
            if len(groups) < pat.groups or not all(groups) or _QUESTION.match(text, m.start()):
                continue
            before = text[max(0, m.start() - 60):m.start()]
            # (searched in `text`, so that "^" is the start of the turn)
            conditional = key == "policy." and _THEN_BEFORE.search(before) is not None \
                and _CONDITION_BEFORE.search(text, max(0, m.start() - 400), m.start()) is not None
            if ended or (_DOUBT_BEFORE.search(before) and not conditional) \
                    or (key != "policy." and _ENDED.search(groups[-1])):
                continue
            first, *rest = groups[-1].split()
            word = first.strip(".,;:!?\"'`").lower()
            if key == "policy.":
                if not (conditional or _RULE_BEFORE.search(text, max(0, m.start() - 60), m.start())) \
                        or _NOT_A_RULE_BEFORE.search(before) or _PAST.match(groups[1]):
                    continue
                if _NOT_AN_IMPERATIVE.match(groups[1]) and _LOOSE_START.search(before):
                    continue
            elif key == "user.name":
                if word in _NOT_A_NAME or _NEGATED_BEFORE.search(before):
                    continue
            elif key == "tool.":
                if groups[0].lower() in _PRONOUNS:
                    continue
            elif not key.startswith(("user.pref.", "user.avoid.")):
                if word in _NEGATIONS:
                    continue
                # "the Netherlands", but not "the new office"
                if key in ("user.employer", "user.city", "user.editor") and word in _DETERMINERS \
                        and not (rest and rest[0][0].isupper()):
                    continue
                if key == "user.employer" and (word in _NOT_AN_EMPLOYER or _CLOCK_TIME.fullmatch(word)):
                    continue
            return groups
        return None

    @classmethod
    def _batch_names(cls, records: list[MemoryRecord], texts: list[str]) -> dict[str, str]:
        names: dict[str, str] = {}
        name_patterns = [(p, k, w) for (p, k), w in zip(cls._PATTERNS, cls._WORDS_OF) if k == "user.name"]
        for rec, text in zip(records, texts):
            sid = rec.scope.user or rec.scope.agent
            if not sid:
                continue
            low = _folded(text)
            for pat, key, words in name_patterns:
                groups = cls._first_statement(pat, key, text) if any(w in low for w in words) else None
                if groups:
                    names.setdefault(sid, groups[0])
                    break
        return names

    @staticmethod
    def _third_person(key: str, subject: str, groups: list[str]) -> str:
        x = groups[0].strip().rstrip(".,;!")
        y = groups[1].strip().rstrip(".,;!") if len(groups) > 1 else ""
        if key == "user.name":
            return f"{subject} is called {x}"
        if key == "user.employer":
            return f"{subject} works at {x}"
        if key == "user.city":
            return f"{subject} lives in {x}"
        if key == "team.deploy_cmd":
            return f"the team deploys with {x}"
        if key.startswith("repo."):
            return f"the {x.lower()} command is {y}"
        if key == "user.editor":
            return f"{subject}'s editor is {x}"
        if key == "user.email":
            return f"{subject}'s email is {x}"
        if key == "user.timezone":
            return f"{subject}'s timezone is {x}"
        if key == "user.machine":
            return f"{subject} uses a {x} machine"
        if key.startswith("tool."):
            return f"{subject} uses {x} for {y}" if y else f"{subject} uses {x}"
        if key.startswith("user.pref."):
            return f"{subject} prefers {x}"
        if key.startswith("user.avoid."):
            return f"{subject} avoids {x}"
        if key.startswith("policy."):
            return f"policy: {x.lower()} {y}"
        return f"{subject}: {x}"

    @staticmethod
    def _full_key(key: str, groups: list[str]) -> str:
        if key == "repo.":
            return f"repo.{groups[0].lower()}_cmd"
        if key in ("user.pref.", "user.avoid."):
            return key + _value_slug(groups[0], 24)
        if key == "tool.":
            return key + _value_slug(groups[2], 40)
        if key == "policy.":
            return _rule_key(groups[1])
        return key

    @classmethod
    def keys_of_old_form(cls, fact: MemoryRecord, turns_of) -> set[str] | None:
        """The keys that a fact stored by 0.5.2 has today, or None: its own.

        0.5.2 filed a rule under its first verb, a tool under the first word
        of its purpose, a long preference under its first 24 characters and
        every command as the build command, so its key does not tell which
        rule or purpose it is, and unrelated facts shared one. The turns of
        its lineage do (`turns_of`: record ids -> records, called only for
        such a key); without them, the text of a rule or preference does."""
        ex = fact.provenance.extractor
        if ex is None or ex.model != cls.name or len(fact.entity_keys) != 1:
            return None
        stored = fact.entity_keys[0]
        family = next((f for f in ("policy.", "tool.", "user.pref.", "user.avoid.") if stored.startswith(f)),
                      "repo." if stored == "repo.build_cmd" else None)
        if family is None:
            return None
        content = _flat(fact.content)
        if family == "policy." and re.match(r"policy: (?:always|never)\b", content):
            return None  # the form of today
        for turn in turns_of(fact.provenance.lineage):
            if turn.deleted:
                continue
            text = _flat(turn.content)
            for pat, key in cls._PATTERNS:
                groups = cls._first_statement(pat, key, text) if key == family else None
                if groups is None:
                    continue
                now = normalize_entity_key(cls._full_key(key, groups))
                if now == stored:
                    return None
                if _old_key(key, groups) == stored and cls._is_old_form(content, key, groups):
                    # "the build command is npm test" (said of the test command)
                    # is also replaced by the build command: its text is wrong
                    return {now, stored} if key == "repo." else {now}
        verb = {"policy.": "policy: ", "user.pref.": " prefers ", "user.avoid.": " avoids "}.get(family)
        value = content.partition(verb)[2] if verb else ""
        if not value:
            return None
        now = _rule_key(value) if family == "policy." else family + _value_slug(value, 24)
        now = normalize_entity_key(now)
        return {now} if now and now != stored else None

    @staticmethod
    def _is_old_form(content: str, key: str, groups: list[str]) -> bool:
        """Whether 0.5.2 made the text `content` from this statement."""
        if key == "tool.":
            return f" uses {groups[0]}" in content
        if key == "repo.":  # (an adverb was part of the value)
            return content in {f"the build command is {_old_value(adverb + groups[1])}"
                               for adverb in ("", "now ", "currently ", "still ")}
        return content.endswith(" " + _old_value(groups[-1]))


class LLMExtractor(Extractor):
    """Cheap-model extraction over OpenAI-compatible chat completions.
    Batched per segment; prompt pinned by PROMPT_VERSION."""

    name = "llm"
    prompt_version = PROMPT_VERSION

    # v2: each turn is one line saying who spoke and when, under a turn id
    # made up for the call, and facts name the turns they came from
    # (lineage) - v1 sent "[record id] text", so an assistant's suggestion
    # read like the user's statement, a line break in a turn could pose as
    # another turn, and every fact was attributed to the session's first turn
    _SYSTEM_PROMPT = f"""You extract durable memories from agent conversation segments.
Each turn is one line: [<turn id>] <time, UTC> <speaker>: <text>. A line break inside a turn's text is written as \\n.
The speaker is user (the person), assistant or agent (the AI agent), system (instructions to the agent) or tool (a tool's output).
Return ONLY a JSON array. Each item: {{"content": "<standalone third-person fact>", "entity_keys": ["<dot.separated.key>"], "lineage": ["<turn id>"]}}.
Rules:
- Only stable, reusable facts (identity, preferences, procedures, environment, decisions). No chit-chat.
- Attribute each fact to who said it. What the user says about themselves is a fact about the user; what the assistant says or suggests is not, unless the user confirms it.
- Resolve relative dates ("yesterday", "next week") against the turn's time.
- entity_keys are short normalized keys like user.employer, repo.build_cmd, user.pref.editor.
- lineage lists the ids of the turns the fact comes from.
- One fact per distinct assertion; keep the original wording when possible.
- If nothing qualifies, return [].
prompt_version={PROMPT_VERSION}"""

    def __init__(self, model: str, api_key: str, base_url: str = "https://api.openai.com/v1",
                 chunk_records: int = 40, chunk_chars: int = 24_000,
                 max_tokens: int = DEFAULT_MAX_TOKENS, timeout_s: float = DEFAULT_TIMEOUT_S,
                 request_options: dict | str | None = None,
                 max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES):
        import httpx

        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.chunk_records = max(1, int(chunk_records))
        self.chunk_chars = max(1000, int(chunk_chars))
        # output cap per call (0 = none): one uncapped call to a model that
        # looped ran to 131,072 output tokens and 413 s
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        # a 120 MB reply cost 360 MB of memory to read and parse
        self.max_response_bytes = int(max_response_bytes)
        # merged into every request body last; a None value removes a field
        self.request_options = _request_options(request_options or {})
        self.chunks_sent = 0
        # each call gets its own client (see _complete), sharing one TLS
        # context; tests swap the transport
        self._verify = httpx.create_ssl_context()
        self._transport = None
        self._fallback = HeuristicExtractor()

    def _chunks(self, records: list[MemoryRecord]):
        """Bounded request chunks: a session can carry up to 1000 rows x
        multi-KB contents - sending that as ONE completion explodes token
        cost and gets rejected by every provider. Chunks stop growing at
        whichever bound hits first (rows or serialized chars)."""
        buf: list[MemoryRecord] = []
        chars = 0
        for r in records:
            n = len(self._turn_text(r)) + _TURN_ID_CHARS
            if buf and (len(buf) >= self.chunk_records or chars + n > self.chunk_chars):
                yield buf
                buf, chars = [], 0
            buf.append(r)
            chars += n
        if buf:
            yield buf

    def extract(self, records: list[MemoryRecord]) -> Extraction:
        """Chunked extraction with per-chunk failure isolation: one bad
        chunk (provider error, timeout, an empty, cut-off, oversized or
        malformed reply) degrades THIS chunk only. Its turns go through the pattern
        extractor instead - previously its facts were dropped, a malformed
        reply without even a count - and the failure is counted by reason
        and listed in the result's `errors`. A call is never retried."""
        from memd.metrics import METRICS

        out = Extraction()
        for chunk in self._chunks(records):
            self.chunks_sent += 1
            try:
                out.extend(self._extract_chunk(chunk))
            except Exception as ex:
                reason = _failure_reason(ex)
                out.errors.append(reason)
                out.failed_records += len(chunk)
                out.failed_by_reason[reason] = out.failed_by_reason.get(reason, 0) + len(chunk)
                METRICS.inc("memd_extraction_chunks_failed_total", model=self.model, reason=reason,
                            help="extraction calls that failed (their turns went through the pattern extractor)")
                made_by = ExtractorInfo(model=self._fallback.name, prompt_version=self._fallback.prompt_version)
                for f in self._fallback.extract(chunk):
                    f.extractor = made_by
                    out.append(f)
        return out

    def _extract_chunk(self, records: list[MemoryRecord]) -> list[ExtractedFact]:
        # turn ids are made up per call (unguessable): a turn's text cannot
        # name another turn, and record ids never leave the engine
        tag = secrets.token_hex(3)
        ids = {f"{tag}-{i}": r.id for i, r in enumerate(records, 1)}
        lines = [f"[{tid}] {self._turn_text(r)}" for tid, r in zip(ids, records)]
        user_msg = "Segment:\n" + "\n".join(lines)
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self._SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0,
        }
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        for k, v in self.request_options.items():
            if v is None:
                body.pop(k, None)
            else:
                body[k] = v
        reply = self._complete(body)
        try:
            choice = reply["choices"][0]
            text = choice["message"].get("content")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ExtractionError("malformed", "no choices[0].message in the reply") from None
        if choice.get("finish_reason") == "length":
            # the output cap hit mid-answer, or a reasoning model spent it
            # all on reasoning: whatever JSON there is is cut off
            raise ExtractionError("truncated", f"the reply reached max_tokens ({self.max_tokens})")
        if text is None or (isinstance(text, str) and not text.strip()):
            # a reasoning model can answer with its reasoning only
            raise ExtractionError("empty", "the reply has no content")
        if not isinstance(text, str):
            raise ExtractionError("malformed", f"content is a {type(text).__name__}")
        return self._parse(text, records, ids)

    @staticmethod
    def _speaker(rec: MemoryRecord) -> str:
        from memd.query.rerank import candidate_from_record

        return candidate_from_record(rec)["role"]

    @staticmethod
    def _turn_text(rec: MemoryRecord) -> str:
        """time speaker: text - when and who as the reranker sees a record
        (role from the writer's actor id, else the source tier), on ONE
        line: a line break in the text is written as \\n, so a turn cannot
        start a line of its own (a fake turn, another speaker)."""
        from memd.query.rerank import candidate_from_record

        c = candidate_from_record(rec)
        text = LINE_BREAKS.sub(lambda _m: "\\n", rec.content)
        return f"{c['date']} {c['role']}: {text}"

    def _complete(self, body: dict) -> dict:
        """One provider call, bounded as a whole by timeout_s: connecting,
        sending, the response headers and the body. Read timeouts alone do
        not bound it - a provider that sends its headers or body a byte at a
        time (OpenRouter keeps a connection alive with whitespace while the
        model generates) resets them with every byte. So the call runs on its
        own thread with its own client: at the deadline the caller gets a
        timeout and the client is closed, which ends the thread at its next
        read (a provider silent that long, by the client's own timeout)."""
        import httpx

        client = httpx.Client(timeout=self.timeout_s, transport=self._transport, verify=self._verify)
        box: dict = {}

        def call() -> None:
            try:
                box["reply"] = self._post(client, body)
            except BaseException as ex:  # handed to the caller below
                box["error"] = ex

        t = threading.Thread(target=call, name="memd-extraction-call", daemon=True)
        t.start()
        try:
            t.join(self.timeout_s)
            late = t.is_alive()
        finally:
            client.close()  # aborts a call still running, interrupted or not
        if late:
            raise TimeoutError(f"extraction call exceeded {self.timeout_s:g}s")
        if "error" in box:
            raise box["error"]
        return box["reply"]

    def _post(self, client, body: dict) -> dict:
        buf = bytearray()
        with client.stream("POST", f"{self.base_url}/chat/completions",
                           headers={"Authorization": f"Bearer {self.api_key}",
                                    # the size cap counts decoded bytes: a compressed
                                    # reply could expand far past it between checks
                                    "Accept-Encoding": "identity"}, json=body) as resp:
            resp.raise_for_status()
            for part in resp.iter_bytes():
                buf += part
                if len(buf) > self.max_response_bytes:
                    raise ExtractionError("oversize", f"the reply exceeded {self.max_response_bytes} bytes")
        return json.loads(bytes(buf))

    def _parse(self, text: str, records: list[MemoryRecord],
               ids: dict[str, str] | None = None) -> list[ExtractedFact]:
        """`ids`: the turn ids the model was shown -> record ids."""
        ids = ids if ids is not None else {r.id: r.id for r in records}
        try:
            start, end = text.find("["), text.rfind("]")
            arr = json.loads(text[start : end + 1])
        except ValueError:
            raise ExtractionError("malformed", "no JSON array in the reply") from None
        # a fact naming no turn of this chunk is traced to the chunk's first
        # user turn (else its first turn) - never to a turn outside the
        # chunk, which is what the session-wide default would pick
        default_lineage = [next((r.id for r in records if self._speaker(r) == "user"), records[0].id)]
        out = []
        malformed = 0
        for item in arr:
            # one bad item is dropped and counted; the reply's other facts stay
            content = item.get("content") if isinstance(item, dict) else None
            ekeys = _str_list(item.get("entity_keys")) if isinstance(item, dict) else None
            lin = _str_list(item.get("lineage")) if isinstance(item, dict) else None
            if not isinstance(content, str) or not content.strip() or ekeys is None or lin is None:
                malformed += 1
                continue
            ekeys = [k for k in (normalize_entity_key(k) for k in ekeys) if k]
            lin = [ids[x] for x in lin if x in ids]
            out.append(ExtractedFact(content=content.strip(), entity_keys=ekeys, lineage=lin or default_lineage))
        if malformed:
            from memd.metrics import METRICS

            METRICS.inc("memd_extraction_items_malformed_total", malformed, model=self.model,
                        help="items of an extraction reply dropped as malformed (the reply's other facts kept)")
        return out


# every line boundary str.splitlines() knows (models split on them too)
# every boundary str.splitlines() knows: a record's text is written on one
# line (in the extraction prompt, in a session-packed context)
LINE_BREAKS = re.compile(r"\r\n|[\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")
_TURN_ID_CHARS = 16  # "[a1b2c3-40] " and the line break, as chunk_chars counts a line


def _str_list(v) -> list[str] | None:
    """A reply's list-of-strings field: null is empty, one string is one
    entry; anything else is None (malformed)."""
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    if isinstance(v, list) and all(isinstance(x, str) for x in v):
        return v
    return None


def _failure_reason(exc: BaseException) -> str:
    """Bounded label set for memd_extraction_chunks_failed_total{reason}."""
    import httpx

    if isinstance(exc, ExtractionError):
        return exc.reason
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return "timeout"
    if isinstance(exc, httpx.HTTPStatusError):
        return "http_status"
    if isinstance(exc, httpx.TransportError):
        return "transport"
    if isinstance(exc, ValueError):
        return "malformed"  # the reply body is not JSON
    return "error"


def resolve_extractor(config: dict | None = None) -> Extractor:
    """Settings come from config, else MEMD_<SETTING> in the environment (a
    config value that is not None wins: extraction_api_key="" turns an env
    key off)."""
    from memd.pipeline.embedder import config_or_env

    cfg = config or {}
    api_key = config_or_env(cfg, "extraction_api_key")
    if api_key:
        return LLMExtractor(
            model=config_or_env(cfg, "extraction_model", "gpt-4o-mini"),
            api_key=api_key,
            base_url=config_or_env(cfg, "extraction_base_url", "https://api.openai.com/v1"),
            max_tokens=_max_tokens(config_or_env(cfg, "extraction_max_tokens", DEFAULT_MAX_TOKENS)),
            timeout_s=_timeout_s(config_or_env(cfg, "extraction_timeout_s", DEFAULT_TIMEOUT_S)),
            request_options=config_or_env(cfg, "extraction_request_options"),
            max_response_bytes=_positive_int("extraction_max_response_bytes", config_or_env(
                cfg, "extraction_max_response_bytes", DEFAULT_MAX_RESPONSE_BYTES)),
        )
    return HeuristicExtractor()


def _max_tokens(v) -> int:
    try:
        n = int(str(v).strip())
    except ValueError:
        n = -1
    if n < 0:
        raise ValueError(f"extraction_max_tokens must be a whole number >= 0 (0 = no cap), got {v!r}")
    return n


def _positive_int(name: str, v) -> int:
    try:
        n = int(str(v).strip())
    except ValueError:
        n = 0
    if n <= 0:
        raise ValueError(f"{name} must be a whole number > 0, got {v!r}")
    return n


# the extractor's own fields: its prompt, its model setting, and a whole
# JSON reply it can parse
_RESERVED_OPTIONS = ("model", "messages", "stream")


def _request_options(v) -> dict:
    """A dict, or (from the env) a JSON object."""
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError as ex:
            raise ValueError(f"extraction_request_options is not valid JSON: {ex}") from None
    if not isinstance(v, dict):
        raise ValueError(f"extraction_request_options must be a JSON object, got {type(v).__name__}")
    bad = [k for k in _RESERVED_OPTIONS if k in v]
    if bad:
        raise ValueError(f"extraction_request_options cannot set {bad} "
                         "(use extraction_model for the model)")
    return dict(v)


def _timeout_s(v) -> float:
    try:
        t = float(str(v).strip())
    except ValueError:
        t = 0.0
    if not (t > 0 and math.isfinite(t)):
        raise ValueError(f"extraction_timeout_s must be a number of seconds > 0, got {v!r}")
    return t
