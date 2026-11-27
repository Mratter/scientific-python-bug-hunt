# Notes for the owner (not issue text)

NumPy's policy forbids AI-generated issue descriptions, so this file is a set of facts
for you to write the issue from, in your own words. Do not paste it.

## The behaviour

With a fixed-width string array, the case functions in `np.strings` cut off results that
are longer than the input:

| Call | NumPy 2.5.5 returns | Python `str` gives |
| --- | --- | --- |
| `np.strings.upper(np.array(['ß']))` | `['S']` | `'SS'` |
| `np.strings.upper(np.array(['ﬁ']))` | `['F']` | `'FI'` |
| `np.strings.title(np.array(['ß']))` | `['S']` | `'Ss'` |
| `np.strings.lower(np.array(['İ']))` | `['i']` | `'i̇'` (two code points) |

The same input as `'U5'` returns the full strings, so the mapping is right and only the
output width is wrong. `swapcase` and `capitalize` behave the same way. There is no error
or warning.

## Why it looks like a bug

The docstrings describe these functions as calling the matching `str` method
element-wise. A user reading that would not expect `upper(['ß'])` to be `['S']`.

## Where it comes from

`numpy/_core/strings.py` passes the input array's dtype as the output dtype for these
functions, so the result cannot be wider than the input.

## What to put in the issue

- The short example: run `repro.py` in this folder and paste its output.
- Versions: NumPy 2.5.5 and main at `dbc9d8f`, Python 3.12, Windows 11 (see
  `versions.json`).
- The open question for maintainers: widen the output, or document the truncation.

## Before filing

- Run `repro.py` yourself and make sure you can explain each line.
- Search the NumPy tracker once more for "strings upper truncate" and "ß"; the searches
  already made are in `dedup.json`.
- If you later send a fix, NumPy requires you to say that AI was used and how.
