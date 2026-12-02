"""Tests for spoken-form expansion (voice_studio.normalize)."""

import pytest

from voice_studio.normalize import expand_spoken_forms, spell_cardinal, spell_ordinal


class TestSpellCardinal:
    def test_zero_and_teens(self):
        assert spell_cardinal(0) == "zero"
        assert spell_cardinal(7) == "seven"
        assert spell_cardinal(11) == "eleven"
        assert spell_cardinal(19) == "nineteen"

    def test_tens(self):
        assert spell_cardinal(20) == "twenty"
        assert spell_cardinal(42) == "forty two"
        assert spell_cardinal(99) == "ninety nine"

    def test_hundreds(self):
        assert spell_cardinal(100) == "one hundred"
        assert spell_cardinal(101) == "one hundred one"
        assert spell_cardinal(250) == "two hundred fifty"
        assert spell_cardinal(999) == "nine hundred ninety nine"

    def test_thousands(self):
        assert spell_cardinal(1000) == "one thousand"
        assert spell_cardinal(1234) == "one thousand two hundred thirty four"
        assert spell_cardinal(100_000) == "one hundred thousand"
        assert spell_cardinal(999_999) == (
            "nine hundred ninety nine thousand nine hundred ninety nine"
        )

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError):
            spell_cardinal(-1)
        with pytest.raises(ValueError):
            spell_cardinal(1_000_000)
        with pytest.raises(TypeError):
            spell_cardinal(4.5)
        with pytest.raises(TypeError):
            spell_cardinal(True)


class TestSpellOrdinal:
    def test_irregulars(self):
        assert spell_ordinal(1) == "first"
        assert spell_ordinal(2) == "second"
        assert spell_ordinal(3) == "third"
        assert spell_ordinal(5) == "fifth"
        assert spell_ordinal(8) == "eighth"
        assert spell_ordinal(9) == "ninth"
        assert spell_ordinal(12) == "twelfth"

    def test_regulars(self):
        assert spell_ordinal(4) == "fourth"
        assert spell_ordinal(6) == "sixth"
        assert spell_ordinal(7) == "seventh"
        assert spell_ordinal(10) == "tenth"
        assert spell_ordinal(11) == "eleventh"
        assert spell_ordinal(13) == "thirteenth"

    def test_compound(self):
        assert spell_ordinal(20) == "twentieth"
        assert spell_ordinal(21) == "twenty first"
        assert spell_ordinal(30) == "thirtieth"
        assert spell_ordinal(42) == "forty second"
        assert spell_ordinal(100) == "one hundredth"
        assert spell_ordinal(123) == "one hundred twenty third"
        assert spell_ordinal(1000) == "one thousandth"

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError):
            spell_ordinal(0)
        with pytest.raises(ValueError):
            spell_ordinal(1_000_000)
        with pytest.raises(TypeError):
            spell_ordinal("3rd")


class TestExpandSpokenForms:
    def test_plain_text_unchanged(self):
        assert expand_spoken_forms("hello world") == "hello world"

    def test_idempotent(self):
        text = "december third twenty twenty six"
        assert expand_spoken_forms(text) == text

    def test_rejects_non_string(self):
        with pytest.raises(TypeError):
            expand_spoken_forms(42)

    def test_currency_dollars(self):
        assert expand_spoken_forms("it costs $12.50") == "it costs twelve dollars fifty cents"
        assert expand_spoken_forms("$1") == "one dollar"
        assert expand_spoken_forms("$5.00") == "five dollars"
        assert expand_spoken_forms("$0.50") == "fifty cents"
        assert expand_spoken_forms("$0.01") == "one cent"
        assert expand_spoken_forms("$0.00") == "zero dollars"
        assert expand_spoken_forms("$1,234.56") == (
            "one thousand two hundred thirty four dollars fifty six cents"
        )

    def test_currency_other_symbols(self):
        assert expand_spoken_forms("£5") == "five pounds"
        assert expand_spoken_forms("£1.01") == "one pound one penny"
        assert expand_spoken_forms("€20") == "twenty euros"
        assert expand_spoken_forms("₹99.50") == "ninety nine rupees fifty paise"

    def test_currency_mid_sentence(self):
        assert expand_spoken_forms("pay $10 now") == "pay ten dollars now"

    def test_currency_before_sentence_period(self):
        # The period ending the sentence must not block the match.
        assert expand_spoken_forms("it costs $12.50.") == "it costs twelve dollars fifty cents."
        assert expand_spoken_forms("it costs $5.") == "it costs five dollars."

    def test_dates_month_first(self):
        assert expand_spoken_forms("on dec 3, 2026") == "on december third twenty twenty six"
        assert expand_spoken_forms("on december 3rd 2026") == "on december third twenty twenty six"
        assert expand_spoken_forms("jan 1, 2000") == "january first two thousand"
        assert (
            expand_spoken_forms("on sept. 21, 1900") == "on september twenty first nineteen hundred"
        )

    def test_dates_day_first(self):
        assert expand_spoken_forms("on 3 dec 2026") == "on december third twenty twenty six"
        assert expand_spoken_forms("the 3rd of december 2026") == (
            "the december third twenty twenty six"
        )
        assert expand_spoken_forms("21 june 1926") == "june twenty first nineteen twenty six"

    def test_dates_iso(self):
        assert expand_spoken_forms("on 2026-12-02") == "on december second twenty twenty six"
        assert expand_spoken_forms("on 2005-01-15") == "on january fifteenth two thousand five"

    def test_dates_invalid_left_alone(self):
        # Day 45 does not exist, so the date stays digits — but the
        # year is still a year and reads as one.
        assert expand_spoken_forms("dec 45, 2026") == "dec 45, twenty twenty six"
        # Numeric slash dates are ambiguous (US vs UK), so untouched.
        assert expand_spoken_forms("on 12/02/2026") == "on 12/02/2026"

    def test_times(self):
        assert expand_spoken_forms("at 3:45 pm") == "at three forty five p m"
        assert expand_spoken_forms("at 3:00 pm") == "at three p m"
        assert expand_spoken_forms("at 3:00") == "at three o clock"
        assert expand_spoken_forms("at 9:05am") == "at nine oh five a m"
        assert expand_spoken_forms("at 14:30") == "at fourteen thirty"
        assert expand_spoken_forms("at 12:00 am") == "at twelve a m"

    def test_times_invalid_left_alone(self):
        assert expand_spoken_forms("at 25:00") == "at 25:00"
        assert expand_spoken_forms("at 3:99") == "at 3:99"

    def test_ordinals(self):
        assert expand_spoken_forms("the 1st of may") == "the first of may"
        assert expand_spoken_forms("she came 2nd") == "she came second"
        assert expand_spoken_forms("the 3rd chapter") == "the third chapter"
        assert expand_spoken_forms("21st century") == "twenty first century"
        assert expand_spoken_forms("the 100th episode") == "the one hundredth episode"
        assert expand_spoken_forms("ranked 42nd") == "ranked forty second"

    def test_years(self):
        assert expand_spoken_forms("in 2026") == "in twenty twenty six"
        assert expand_spoken_forms("in 1999") == "in nineteen ninety nine"
        assert expand_spoken_forms("in 2000") == "in two thousand"
        assert expand_spoken_forms("in 1900") == "in nineteen hundred"
        assert expand_spoken_forms("in 2010") == "in twenty ten"
        assert expand_spoken_forms("in 1066") == "in ten sixty six"

    def test_grouped_numbers(self):
        assert expand_spoken_forms("1,234 people") == "one thousand two hundred thirty four people"
        assert expand_spoken_forms("worth 10,000") == "worth ten thousand"
        assert expand_spoken_forms("1,000,000 views") == "1,000,000 views"  # over the cap

    def test_bare_numbers_left_for_digit_pass(self):
        # Plain small numbers keep the historic per-digit reading.
        assert expand_spoken_forms("call 42") == "call 42"
        assert expand_spoken_forms("room 101") == "room 101"

    def test_abbreviations(self):
        assert expand_spoken_forms("dr. smith") == "doctor smith"
        assert expand_spoken_forms("mr. jones and mrs. jones") == "mister jones and missus jones"
        assert expand_spoken_forms("ms. patel") == "miss patel"
        assert expand_spoken_forms("apples, etc.") == "apples, etcetera"
        assert expand_spoken_forms("e.g. this one") == "for example this one"
        assert expand_spoken_forms("i.e. the red one") == "that is the red one"
        assert expand_spoken_forms("cats vs. dogs") == "cats versus dogs"
        assert expand_spoken_forms("approx. 5 minutes") == "approximately 5 minutes"

    def test_abbreviation_number_only(self):
        assert expand_spoken_forms("no. 5") == "number 5"
        assert expand_spoken_forms("i said no.") == "i said no."
        assert expand_spoken_forms("st. mary street") == "st. mary street"
