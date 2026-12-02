# Text normalisation — spoken-form expansion

Measured by `python -m pytest tests/test_normalize.py tests/test_tts.py`
(70 tests, all passing). The baseline below is the normalised text for
a prose passage that mixes every expanded form, run through
`voice_studio.tts.normalize_text`:

| written | spoken |
| --- | --- |
| `Meet on Dec 3, 2026 at 3:45 pm.` | `meet on december third twenty twenty six at three forty five p m.` |
| `It costs $12.50.` | `it costs twelve dollars fifty cents.` |
| `She came 2nd in 2026.` | `she came second in twenty twenty six.` |
| `Ask Dr. Smith at No. 5.` | `ask doctor smith at number five.` |
| `Call 911` | `call nineoneone` |

The last row is deliberate: bare numbers keep the historic
per-digit reading, so codes and phone numbers still sound right —
only structured forms (amounts, dates, times, ordinals, years,
grouped numbers, abbreviations) are expanded into words. Ambiguous
forms are left alone rather than guessed at: numeric slash dates
(`12/02/2026`, US vs UK order) and `st.` (street vs saint) pass
through untouched for the digit pass.
