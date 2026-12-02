"""Tests for spoken-form expansion (voice_studio.normalize)."""

import pytest

from voice_studio.normalize import expand_spoken_forms, spell_cardinal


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
