"""Shared input/output normalization for transliteration candidates."""

import re
from collections import Counter
import unicodedata
from typing import Optional

from ._mini.utn61 import normalize, is_valid


MAX_INPUT_CHARS = 160
MAX_INPUT_TOKENS = 24
MAX_TOKEN_CHARS = 40

_ROMAN_SEPARATORS = re.compile(r"[\s_]+", re.UNICODE)
_COLLAPSE_SPACES = re.compile(r"[\s\u00a0\u3000]+", re.UNICODE)
_INVISIBLE = {"\u17b4", "\u17b5", "\u200b", "\u2060", "\ufeff"}


class TransliterationInputError(ValueError):
    """A stable, user-facing validation error."""


def number_syntax(text: str) -> str:
    """Validate normalized numeric syntax before any separator is discarded."""
    text = text.translate(_DIGITS).replace("−", "-")
    if not re.search("[0-9]", text):
        return text
    if re.search(r"(?<!^)(?<![\s:;?!,])[+-]|[+-](?![0-9])", text):
        raise TransliterationInputError("use a separate signed number such as -12.50")
    if re.search(r"[0-9]\s*[.,]\s+[0-9]|[0-9]\s+[.,][0-9]|(?<![0-9])[.,][0-9]", text):
        raise TransliterationInputError("ambiguous number separator; use 0.50 or 5,000")
    for number in _NUMBER.findall(text):
        if not (_GROUPED.fullmatch(number) or re.fullmatch(r"[+-]?[0-9]+(?:[.,][0-9]+)?", number)):
            raise TransliterationInputError("ambiguous number format")
    return text


def normalize_roman(text: str) -> str:
    """Return a lowercase ASCII lookup key while accepting Latin diacritics."""
    if not isinstance(text, str):
        raise TransliterationInputError("'text' must be a string")
    if len(text) > MAX_INPUT_CHARS:
        raise TransliterationInputError(f"'text' must be at most {MAX_INPUT_CHARS} characters")
    raw = unicodedata.normalize("NFKC", text.replace("\u200b", " ")).strip()
    if not raw:
        raise TransliterationInputError("'text' must not be empty")
    if len(raw) > MAX_INPUT_CHARS:
        raise TransliterationInputError(f"'text' must be at most {MAX_INPUT_CHARS} characters")

    folded = "".join(
        ch for ch in unicodedata.normalize("NFKD", raw.casefold())
        if not unicodedata.combining(ch)
    )
    folded = re.sub(r"[’'`´‛′＇]", "'", folded)
    folded = re.sub(r"(?<=[a-z])\s*-\s*(?=[a-z])", " ", folded)
    folded = number_syntax(folded)
    folded = _ROMAN_SEPARATORS.sub(" ", folded).strip()
    folded = re.sub(r"((?<!\d)[,.]|[,.](?!\d)|[;:?!])", r" \1 ", folded)
    folded = " ".join(folded.split())
    if (not re.search("[a-z]", folded) or not re.fullmatch(r"[a-z0-9 '.,;:?!+\-]+", folded)
            or re.search(r"[+-](?![0-9])", folded)):
        raise TransliterationInputError("'text' must contain Roman letters, with optional digits and punctuation")
    if any("'" in token and not re.fullmatch(r"[a-z]+(?:'[a-z]+)+[0-9]*", token)
           for token in folded.split()):
        raise TransliterationInputError("apostrophes are only supported inside words")
    if len(folded) > MAX_INPUT_CHARS + 2 * MAX_INPUT_TOKENS:
        raise TransliterationInputError("normalized input too long")
    tokens = folded.split(" ")
    if len(tokens) > MAX_INPUT_TOKENS:
        raise TransliterationInputError(f"'text' must contain at most {MAX_INPUT_TOKENS} words")
    if any(len(token) > MAX_TOKEN_CHARS for token in tokens):
        raise TransliterationInputError(f"each word must be at most {MAX_TOKEN_CHARS} characters")
    return folded


def try_normalize_roman(text: object) -> Optional[str]:
    try:
        return normalize_roman(text) if isinstance(text, str) else None
    except TransliterationInputError:
        return None


# From Samdei Type 1.0.2 text.py (Apache-2.0).
_COMMA = re.compile(r" *(?:(?<!\d),|,(?!\d)) *")


def drop_commas(text: str) -> str:
    """The output convention: Khmer marks a pause with a space, so a comma copied from the romanized input becomes
    a space. A comma between two digits (5,000) stays."""
    if "," not in text and "  " not in text:
        return text.strip(" ")
    return re.sub(r" {2,}", " ", _COMMA.sub(" ", text)).strip(" ")


def normalize_khmer(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").replace("ឣ", "អ").replace("ឤ", "អា")
    clean = "".join(c for c in text if c not in _INVISIBLE)
    return normalize(_COLLAPSE_SPACES.sub(" ", drop_commas(clean)).strip())


_DIGITS = {0x17E0 + i: str(i) for i in range(10)}
_NUMBER = re.compile(r"[+-]?[0-9]+(?:[.,][0-9]+)*")
_GROUPED = re.compile(r"[+-]?[1-9][0-9]{0,2}(?:,[0-9]{3})+(?:\.[0-9]+)?")
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*")
_REPEAT = re.compile(r"(?<![a-z0-9'])[a-z]+(2)(?![a-z0-9']|[.,]\d)")
_EVENT = re.compile(_NUMBER.pattern + "|ៗ")
# UTN checks the Khmer syllables. Separately constrain the rest of the
# output to the supported scripts, numbers and common punctuation.
_SUPPORTED = re.compile(
    r"""[a-zA-Z0-9 \u1780-\u17dd\u17e0-\u17e9\u200c.,;:!?'’"“”‘()+\-…]+"""
)


def _number_key(value):
    return value.replace(",", "") if _GROUPED.fullmatch(value) else value


def _words(text):
    return Counter(w.lower().replace("’", "'") for w in _WORD.findall(text) if not w.isdecimal())


def _numbers_match(source, output):
    """Numbers are ordered strings. Only a chat suffix 2 can become ៗ."""
    expected = list(_NUMBER.finditer(source))
    if not expected:
        return _NUMBER.search(output) is None
    repeats = {m.start(1) for m in _REPEAT.finditer(source)}
    if not repeats:
        return ([_number_key(m.group()) for m in expected] ==
                [_number_key(n) for n in _NUMBER.findall(output)])
    # A marker can also be ordinary Khmer repetition. Keep both readings.
    positions = {0}
    for token in _EVENT.findall(output):
        if token == "ៗ":
            positions |= {i + 1 for i in positions
                          if i < len(expected) and expected[i].start() in repeats}
        else:
            positions = {i + 1 for i in positions if i < len(expected)
                         and _number_key(expected[i].group()) == _number_key(token)}
            if not positions:
                return False
    return len(expected) in positions


def matches_input(source: str, output: str) -> bool:
    """Check a model piece or full path. Source is normalized Roman text."""
    if not _SUPPORTED.fullmatch(output):
        return False
    source = source.translate(_DIGITS).lower().replace("−", "-")
    output = output.translate(_DIGITS)
    if re.search(r"[+-](?![0-9])", output):
        return False
    if re.search("[A-Za-z]", output) and _words(output) - _words(source):
        return False
    return _numbers_match(source, output)


def canonical_candidate_key(text: str) -> str:
    """Compare normalized spellings while preserving the winning display form."""
    value = drop_commas(text).translate(_DIGITS)
    if _NUMBER.search(value):
        value = _NUMBER.sub(lambda m: _number_key(m.group()), value)
        value = re.sub(r"(?<=\d)\s+(?=\d)", "|", value)
    value = "".join(value.split()).casefold()
    return value.replace("្ដ", "្ត").replace("ឲ", "ឱ")


def registered_spelling(text: str) -> Optional[str]:
    if not isinstance(text, str) or len(text) > 160:
        return None
    if any(not ("ក" <= c <= "្" or c in ("ៗ", "\u17dd", "\u200c", "\u200b")
                or unicodedata.category(c) == "Zs")
           for c in text):
        return None
    value = normalize_khmer(text)
    if not value or len(value) > 80 or not valid_candidate(value):
        return None
    return value


def valid_candidate(text: str) -> bool:
    # UTN #61 checks Khmer structure but permits arbitrary non-Khmer characters.
    # Permit mixed Latin words and only structurally valid Khmer ZWNJ.
    return (len(text) <= 640 and _SUPPORTED.fullmatch(text) is not None
            and any("ក" <= c <= "ឳ" for c in text)
            and is_valid(text))
