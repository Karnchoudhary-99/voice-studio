"""Spoken-form expansion for text-to-speech input.

:func:`~voice_studio.tts.normalize_text` spells bare digits one at a
time ("42" -> "four two"), which is right for codes and phone
numbers but wrong for the structured forms people actually write in
prose: amounts, dates, times, ordinals, years and grouped numbers.
This module expands those forms into words *before* the digit pass
runs, so "Dec 3, 2026 at 3:45 pm, $12.50" becomes "december third
twenty twenty six at three forty five p m, twelve dollars fifty
cents" instead of a digit soup.

Every helper is pure and total over its domain (bad input raises
:class:`ValueError` instead of guessing), and :func:`expand_spoken_forms`
is idempotent: running it over already-expanded text changes nothing,
so a caller can apply it safely without tracking whether it ran.
"""

from __future__ import annotations

import re

_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)

_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)

# Last-word replacements when turning a cardinal into an ordinal:
# "one" -> "first" (not "oneth"), "five" -> "fifth", and so on.
_ORDINAL_LAST_WORD = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
    "twenty": "twentieth",
    "thirty": "thirtieth",
    "forty": "fortieth",
    "fifty": "fiftieth",
    "sixty": "sixtieth",
    "seventy": "seventieth",
    "eighty": "eightieth",
    "ninety": "ninetieth",
    "hundred": "hundredth",
    "thousand": "thousandth",
}

# Largest cardinal this module spells: below one million, which covers
# every grouped number, year, amount and ordinal the studio speaks.
MAX_CARDINAL = 999_999

# Currency symbols and their (singular, plural) spoken names. Amounts
# are read the way people say them: "$12.50" -> "twelve dollars fifty
# cents", "$1" -> "one dollar", "$0.50" -> "fifty cents".
_CURRENCIES = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
    "€": ("euro", "euros", "cent", "cents"),
    "₹": ("rupee", "rupees", "paisa", "paise"),
}

_CURRENCY_RE = re.compile(
    r"([$£€₹])\s?(\d[\d,]*)(?:\.(\d{1,2}))?(?![\d.])"
)


def _expand_currency(match: re.Match) -> str:
    symbol, whole_raw, cents_raw = match.group(1), match.group(2), match.group(3)
    whole = int(whole_raw.replace(",", ""))
    cents = int(cents_raw.ljust(2, "0")) if cents_raw else 0
    singular, plural, cent_singular, cent_plural = _CURRENCIES[symbol]
    parts: list[str] = []
    if whole:
        parts.append(f"{spell_cardinal(whole)} {singular if whole == 1 else plural}")
    if cents:
        parts.append(f"{spell_cardinal(cents)} {cent_singular if cents == 1 else cent_plural}")
    if not parts:  # "$0.00" — still say something.
        return f"zero {plural}"
    return " ".join(parts)


def spell_cardinal(n: int) -> str:
    """Spell a cardinal number as words (0..999,999).

    >>> spell_cardinal(0)
    'zero'
    >>> spell_cardinal(42)
    'forty two'
    >>> spell_cardinal(1234)
    'one thousand two hundred thirty four'
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"spell_cardinal needs an int, got {n!r}")
    if n < 0 or n > MAX_CARDINAL:
        raise ValueError(f"cannot spell {n}: out of range 0..{MAX_CARDINAL}")
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] if ones == 0 else f"{_TENS[tens]} {_ONES[ones]}"
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return _ONES[hundreds] + " hundred" + (f" {spell_cardinal(rest)}" if rest else "")
    thousands, rest = divmod(n, 1000)
    return spell_cardinal(thousands) + " thousand" + (f" {spell_cardinal(rest)}" if rest else "")


def expand_spoken_forms(text: str) -> str:
    """Expand structured written forms in ``text`` into spoken words.

    Only the cardinal-number helper exists so far; currency, dates,
    times, ordinals, years and abbreviations land in later commits.
    The input is expected to be lower-cased already (as
    :func:`~voice_studio.tts.normalize_text` provides); matching is
    case-insensitive either way.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = _CURRENCY_RE.sub(_expand_currency, text)
    return text
