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

_CURRENCY_RE = re.compile(r"([$£€₹])\s?(\d[\d,]*)(?:\.(\d{1,2}))?(?![\d]|\.\d)")


def _spell_year(year: int) -> str:
    """Spell a four-digit year the way people say it.

    >>> _spell_year(2026)
    'twenty twenty six'
    >>> _spell_year(2005)
    'two thousand five'
    >>> _spell_year(1900)
    'nineteen hundred'
    """
    if year < 1000 or year > 2999:
        return spell_cardinal(year)
    if year % 100 == 0:
        if year in (1000, 2000):
            return f"{spell_cardinal(year // 1000)} thousand"
        return f"{spell_cardinal(year // 100)} hundred"
    if 2000 <= year < 2010:
        return f"two thousand {spell_cardinal(year % 100)}"
    return f"{spell_cardinal(year // 100)} {spell_cardinal(year % 100)}"


_MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
_MONTH_NAMES = {
    1: "january",
    2: "february",
    3: "march",
    4: "april",
    5: "may",
    6: "june",
    7: "july",
    8: "august",
    9: "september",
    10: "october",
    11: "november",
    12: "december",
}
_MONTH_WORD = "|".join(sorted(_MONTHS, key=len, reverse=True))

# "Dec 3, 2026", "December 3rd 2026", "3 Dec 2026", "3rd of December 2026"
_MONTH_FIRST_RE = re.compile(rf"\b({_MONTH_WORD})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b")
_DAY_FIRST_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_WORD})\.?,?\s+(\d{{4}})\b"
)
# ISO dates: "2026-12-02" (numeric slash dates are skipped — day/month
# order is ambiguous, so they stay digits rather than risk a wrong read).
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")


def _expand_month_first(match: re.Match) -> str:
    month = _MONTHS[match.group(1)]
    day, year = int(match.group(2)), int(match.group(3))
    if not 1 <= day <= 31:
        return match.group(0)
    return f"{_MONTH_NAMES[month]} {spell_ordinal(day)} {_spell_year(year)}"


def _expand_day_first(match: re.Match) -> str:
    day = int(match.group(1))
    month = _MONTHS[match.group(2)]
    year = int(match.group(3))
    if not 1 <= day <= 31:
        return match.group(0)
    return f"{_MONTH_NAMES[month]} {spell_ordinal(day)} {_spell_year(year)}"


def _expand_iso_date(match: re.Match) -> str:
    year, month, day = (int(match.group(n)) for n in (1, 2, 3))
    if not 1 <= month <= 12 or not 1 <= day <= 31:
        return match.group(0)
    return f"{_MONTH_NAMES[month]} {spell_ordinal(day)} {_spell_year(year)}"


# Clock times: "3:45 pm", "14:30", "9:05am". Minutes of 00 read as
# "o clock" when no am/pm follows ("3:00" -> "three o clock"); with
# am/pm the marker is spoken ("3:00 pm" -> "three p m").
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?\b")


def _expand_time(match: re.Match) -> str:
    hour, minute = int(match.group(1)), int(match.group(2))
    marker = match.group(3)
    if hour > 23 or minute > 59:
        return match.group(0)
    if minute == 0:
        spoken = f"{spell_cardinal(hour)} o clock"
    elif minute < 10:
        spoken = f"{spell_cardinal(hour)} oh {spell_cardinal(minute)}"
    else:
        spoken = f"{spell_cardinal(hour)} {spell_cardinal(minute)}"
    if marker:
        # Drop a bare "o clock" before the marker: "3:00 pm" is
        # "three p m", not "three o clock p m".
        if minute == 0:
            spoken = spell_cardinal(hour)
        spoken = f"{spoken} {' '.join(marker)}"
    return spoken


# Standalone ordinals: "1st", "2nd", "3rd", "21st". Runs after dates
# and times (which consume their own ordinal suffixes first), so a
# date like "December 3rd 2026" is never double-expanded.
_ORDINAL_RE = re.compile(r"\b(\d+)(st|nd|rd|th)\b")


def _expand_ordinal(match: re.Match) -> str:
    n = int(match.group(1))
    if n < 1 or n > MAX_CARDINAL:
        return match.group(0)
    return spell_ordinal(n)


# Comma-grouped numbers: "1,234" -> "one thousand two hundred thirty
# four". A bare four-digit number in the year range reads as a year
# ("2026" -> "twenty twenty six") — prose almost always means a year
# there, and a code like "room 2026" still reads naturally. Other bare
# numbers are left for the per-digit pass in normalize_text, which
# keeps the historic "42" -> "four two" behaviour for codes. The year
# regex refuses a year preceded by "/" so a slash date ("12/02/2026")
# is never half-expanded — its ambiguity is documented, not guessed at.
_GROUPED_NUMBER_RE = re.compile(r"\b\d{1,3}(?:,\d{3})+\b")
_YEAR_RE = re.compile(r"(?<![/\d])\b(1\d{3}|2\d{3})\b")


def _expand_grouped_number(match: re.Match) -> str:
    n = int(match.group(0).replace(",", ""))
    if n > MAX_CARDINAL:
        return match.group(0)
    return spell_cardinal(n)


def _expand_year(match: re.Match) -> str:
    return _spell_year(int(match.group(1)))


# Common abbreviations, expanded only where the meaning is
# unambiguous: titles ("dr." -> "doctor"), "etc." -> "etcetera",
# "e.g." -> "for example", "i.e." -> "that is", "vs." -> "versus",
# "approx." -> "approximately". "no." becomes "number" only before a
# number ("No. 5"), never at a sentence end ("I said no." stays "no").
# Deliberately absent: "st." (street vs saint) — ambiguous, left alone.
_ABBREVIATIONS = {
    "dr": "doctor",
    "mr": "mister",
    "mrs": "missus",
    "ms": "miss",
    "etc": "etcetera",
    "e.g": "for example",
    "i.e": "that is",
    "vs": "versus",
    "approx": "approximately",
}
_ABBR_RE = re.compile(r"\b(dr|mr|mrs|ms|etc|e\.g|i\.e|vs|approx)\.(?=\s|$)")
_NO_NUMBER_RE = re.compile(r"\bno\.\s+(?=\d)")


def _expand_abbreviation(match: re.Match) -> str:
    return _ABBREVIATIONS[match.group(1)]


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


def spell_ordinal(n: int) -> str:
    """Spell an ordinal number as words (1..999,999).

    >>> spell_ordinal(1)
    'first'
    >>> spell_ordinal(3)
    'third'
    >>> spell_ordinal(21)
    'twenty first'
    >>> spell_ordinal(100)
    'one hundredth'
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"spell_ordinal needs an int, got {n!r}")
    if n < 1 or n > MAX_CARDINAL:
        raise ValueError(f"cannot spell ordinal {n}: out of range 1..{MAX_CARDINAL}")
    words = spell_cardinal(n).split()
    last = words[-1]
    words[-1] = _ORDINAL_LAST_WORD.get(last, last + "th")
    return " ".join(words)


def expand_spoken_forms(text: str) -> str:
    """Expand structured written forms in ``text`` into spoken words.

    Currency, dates, times, ordinals, years, grouped numbers and
    common abbreviations are all expanded; anything else passes
    through unchanged. The input is expected to be lower-cased
    already (as :func:`~voice_studio.tts.normalize_text` provides);
    matching is case-insensitive either way.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = _CURRENCY_RE.sub(_expand_currency, text)
    text = _ISO_DATE_RE.sub(_expand_iso_date, text)
    text = _MONTH_FIRST_RE.sub(_expand_month_first, text)
    text = _DAY_FIRST_RE.sub(_expand_day_first, text)
    text = _TIME_RE.sub(_expand_time, text)
    text = _ORDINAL_RE.sub(_expand_ordinal, text)
    text = _GROUPED_NUMBER_RE.sub(_expand_grouped_number, text)
    text = _YEAR_RE.sub(_expand_year, text)
    text = _ABBR_RE.sub(_expand_abbreviation, text)
    text = _NO_NUMBER_RE.sub("number ", text)
    return text
