"""Round two: the parts of np.strings that round one did not reach.

References are the Python methods the docstrings name: bytes methods for 'S' arrays, str methods
for 'U' and StringDType, str.translate, the % operator for np.strings.mod, and mixed-dtype
arguments (a StringDType array with fixed-width arguments and the reverse).
"""
import warnings

from hypothesis import assume, given, note, strategies as st
import numpy as np

from harness import settings

warnings.filterwarnings("ignore")
T = np.dtypes.StringDType()

ascii_alpha = st.sampled_from(list("abcAB z09\t_-.") + ["\x7f", "\x01"])
latin = st.sampled_from([chr(c) for c in (0xDF, 0xE9, 0xC9, 0xB5, 0xFF, 0xAA, 0xA0)])
byte_texts = st.text(st.one_of(ascii_alpha, latin), max_size=7).map(lambda s: s.encode("latin-1"))
uni_alpha = st.one_of(ascii_alpha, latin, st.sampled_from(
    [chr(c) for c in (0x301, 0x130, 0x3A3, 0x1F600, 0x10400, 0x1C5, 0x2126, 0xFB01, 0x0, 0x3000, 0x2028, 0x1E9E)]))
texts = st.text(uni_alpha, max_size=7)


def nonul(values):
    assume(not any(v.endswith(b"\x00" if isinstance(v, bytes) else "\x00") for v in values))
    return values


def check(name, got, expected, values):
    got = got.tolist() if hasattr(got, "tolist") else got
    note(f"{name}: got={got!r} expected={expected!r} input={values!r}")
    assert got == expected, f"{name} differs from the Python method"


BYTES_UNARY = ["upper", "lower", "swapcase", "capitalize", "title", "isalpha", "isdigit", "isspace", "isalnum",
               "islower", "isupper", "istitle", "strip", "lstrip", "rstrip", "str_len"]


@settings(500)
@given(st.lists(byte_texts, min_size=1, max_size=4), st.sampled_from(BYTES_UNARY))
def bytes_unary(values, name):
    values = nonul(values)
    a = np.array(values, dtype="S")
    py = len if name == "str_len" else (lambda b: getattr(b, name)())
    expected = [py(v) for v in values]
    if name in ("strip", "lstrip", "rstrip", "upper", "lower", "swapcase", "capitalize", "title"):
        expected = [e.rstrip(b"\x00") for e in expected]
    check(name, getattr(np.strings, name)(a), expected, values)


@settings(400)
@given(st.lists(byte_texts, min_size=1, max_size=4), byte_texts, st.integers(-8, 8),
       st.one_of(st.none(), st.integers(-8, 8)), st.sampled_from(["find", "rfind", "count", "startswith", "endswith"]))
def bytes_search(values, sub, start, end, name):
    values = nonul(values)
    assume(not sub.endswith(b"\x00"))
    a = np.array(values, dtype="S")
    check(f"{name}({sub!r},{start},{end})", getattr(np.strings, name)(a, sub, start, end),
          [getattr(v, name)(sub, start, end) for v in values], values)


@settings(400)
@given(st.lists(byte_texts, min_size=1, max_size=4), byte_texts, byte_texts, st.integers(-1, 3))
def bytes_replace(values, old, new, count):
    values = nonul(values)
    assume(not old.endswith(b"\x00") and not new.endswith(b"\x00"))
    a = np.array(values, dtype="S")
    check(f"replace({old!r},{new!r},{count})", np.strings.replace(a, old, new, count),
          [v.replace(old, new, count).rstrip(b"\x00") for v in values], values)


@settings(400)
@given(st.lists(byte_texts, min_size=1, max_size=4), st.integers(0, 10), st.sampled_from([b" ", b"*", b"\xe9"]),
       st.sampled_from(["center", "ljust", "rjust", "zfill", "expandtabs"]))
def bytes_padding(values, width, fill, name):
    values = nonul(values)
    a = np.array(values, dtype="S")
    if name in ("zfill", "expandtabs"):
        got, expected = getattr(np.strings, name)(a, width), [getattr(v, name)(width) for v in values]
    else:
        got, expected = getattr(np.strings, name)(a, width, fill), [getattr(v, name)(width, fill) for v in values]
    check(f"{name}({width},{fill!r})", got, [e.rstrip(b"\x00") for e in expected], values)


@settings(300)
@given(st.lists(byte_texts, min_size=1, max_size=4), st.sampled_from([b" ", b"a", b"\xe9", b"ab"]),
       st.sampled_from(["partition", "rpartition"]))
def bytes_partition(values, sep, name):
    values = nonul(values)
    a = np.array(values, dtype="S")
    got = getattr(np.strings, name)(a, sep)
    expected = [tuple(p.rstrip(b"\x00") for p in getattr(v, name)(sep)) for v in values]
    check(name, list(zip(*[g.tolist() for g in got])), expected, values)


@settings(300)
@given(st.lists(texts, min_size=1, max_size=4), st.sampled_from(["T", "U"]),
       st.dictionaries(st.sampled_from([ord(c) for c in "abAß\U0001f600 é"]),
                       st.one_of(st.none(), st.sampled_from(["", "x", "SS", "\U0001f600\U0001f600", "é"])),
                       max_size=4))
def translate_matches_str(values, kind, table):
    if kind == "U":
        values = nonul(values)
    a = np.array(values, dtype=T if kind == "T" else "U")
    expected = [v.translate(table) for v in values]
    if kind == "U":
        expected = [e.rstrip("\x00") for e in expected]
    check(f"translate({table!r})", np.strings.translate(a, table), expected, values)


@settings(300)
@given(st.lists(st.sampled_from(["%s", "%5s|", "%-4s.", "%d", "%05.1f", "%x", "a%%b%s", "%c", "%.2s"]),
                min_size=1, max_size=3),
       st.sampled_from(["T", "U"]),
       st.one_of(st.integers(-300, 300), st.sampled_from(["ab", "é\U0001f600", ""]), st.floats(-1e3, 1e3)))
def mod_matches_percent(fmts, kind, value):
    a = np.array(fmts, dtype=T if kind == "T" else "U")
    expected = []
    for f in fmts:
        try:
            expected.append(f % value)
        except (TypeError, ValueError, OverflowError):
            return
    check(f"mod({value!r})", np.strings.mod(a, value), expected, fmts)


@settings(400)
@given(st.lists(texts, min_size=1, max_size=4), texts, st.sampled_from(["T->U", "U->T"]),
       st.sampled_from(["find", "rfind", "count", "startswith", "endswith", "add", "equal", "less", "replace"]))
def mixed_dtype_arguments(values, other, direction, name):
    values = nonul(values)
    assume(not other.endswith("\x00"))
    if direction == "T->U":
        a, b = np.array(values, dtype=T), np.array(other, dtype="U")
    else:
        a, b = np.array(values, dtype="U"), np.array(other, dtype=T)
    py = {"add": lambda v: v + other, "equal": lambda v: v == other, "less": lambda v: v < other,
          "replace": lambda v: v.replace(other, "Z")}.get(name, lambda v: getattr(v, name)(other))
    fn = {"equal": np.equal, "less": np.less}.get(name, getattr(np.strings, name, None))
    try:
        got = fn(a, b, "Z") if name == "replace" else fn(a, b)
    except TypeError as exc:  # missing loop for the mix: not a wrong result
        assume(False)
    check(f"{name}[{direction}]({other!r})", got, [py(v) for v in values], values)


@settings(300)
@given(st.lists(texts, min_size=1, max_size=4), st.sampled_from(["T", "U"]), st.integers(-3, 6))
def multiply_matches_str(values, kind, n):
    if kind == "U":
        values = nonul(values)
    a = np.array(values, dtype=T if kind == "T" else "U")
    check(f"multiply({n})", np.strings.multiply(a, n), [v * n for v in values], values)


@settings(300)
@given(st.lists(st.one_of(texts, st.sampled_from(["12", "-3", " 4 ", "1_0", "١٢", "0x1f", "+0", "1e3", "nan",
                                                    "-inf", "1.5", "²", "9" * 25])), min_size=1, max_size=3),
       st.sampled_from(["T", "U"]), st.sampled_from(["int64", "uint8", "float64", "float32", "complex128", "bool"]))
def cast_to_number_matches_python(values, kind, target):
    values = nonul(values)
    a = np.array(values, dtype=T if kind == "T" else "U")
    py = {"int64": int, "uint8": int, "float64": float, "float32": float, "complex128": complex,
          "bool": None}[target]
    expected = []
    for v in values:
        try:
            x = py(v) if py else bool(v)
        except (ValueError, OverflowError):
            x = ValueError
        if target in ("int64", "uint8") and x is not ValueError:
            lo, hi = (np.iinfo(target).min, np.iinfo(target).max)
            if not lo <= x <= hi:
                x = OverflowError
        expected.append(x)
    assume(OverflowError not in expected)
    try:
        got = a.astype(target).tolist()
    except (ValueError, OverflowError):
        got = None
    if ValueError in expected:
        note(f"astype({target}) of {values!r} returned {got!r}")
        assert got is None, f"astype({target}) accepted text that Python rejects"
        return
    if target == "float32":
        expected = [float(np.float32(e)) for e in expected]
    note(f"astype({target}) of {values!r}: got={got!r} expected={expected!r}")
    same = np.array_equal(np.array(got, dtype=complex), np.array(expected, dtype=complex), equal_nan=True)
    assert same, f"astype({target}) differs from Python"


def properties():
    for f in (bytes_unary, bytes_search, bytes_replace, bytes_padding, bytes_partition, translate_matches_str,
              mod_matches_percent, mixed_dtype_arguments, multiply_matches_str, cast_to_number_matches_python):
        yield f.__name__, f
