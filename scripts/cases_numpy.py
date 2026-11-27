"""NumPy np.strings against Python's str methods, for StringDType and fixed-width unicode arrays.

Python's str semantics are the documented reference: the np.strings docstrings say each function
calls (or behaves like) the corresponding str method element-wise.
"""
import warnings

from hypothesis import assume, given, note, strategies as st
import numpy as np

from harness import settings

warnings.filterwarnings("ignore")

# Mix ASCII, Latin-1, combining marks, astral characters, digits of other scripts and whitespace.
alphabet = st.one_of(st.sampled_from(list("abcABC xyz019\t\n_-.,ß")),
                     st.sampled_from([chr(c) for c in (0xE9, 0x301, 0x2160, 0x663, 0xB2, 0x1D7D8, 0x1F600,
                                                       0x130, 0x3A3, 0x2028, 0x0, 0x3000, 0xFB01)]))
texts = st.text(alphabet, max_size=8)
arrays = st.lists(texts, min_size=1, max_size=5)
DTYPES = ["T", "U"]


def make(values, kind):
    if kind == "U":
        # Fixed-width unicode strips trailing NULs by definition; keep such inputs out of this dtype.
        assume(not any(v.endswith("\x00") for v in values))
        return np.array(values, dtype="U")
    return np.array(values, dtype=np.dtypes.StringDType())


def check(name, got, expected, values):
    got = got.tolist() if hasattr(got, "tolist") else got
    note(f"{name}: got={got!r} expected={expected!r} input={values!r}")
    assert got == expected, f"{name} differs from str.{name.split('(')[0]}"


UNARY = ["upper", "lower", "swapcase", "capitalize", "title", "isalpha", "isdigit", "isspace", "isalnum",
         "islower", "isupper", "istitle", "isdecimal", "isnumeric", "str_len", "strip", "lstrip", "rstrip"]
PY = {"str_len": len}


@settings(400)
@given(arrays, st.sampled_from(DTYPES), st.sampled_from(UNARY))
def unary_string_functions(values, kind, name):
    a = make(values, kind)
    fn = getattr(np.strings, name)
    py = PY.get(name, lambda s, n=name: getattr(s, n)())
    check(name, fn(a), [py(v) for v in values], values)


@settings(400)
@given(arrays, st.sampled_from(DTYPES), texts, st.integers(-10, 10), st.one_of(st.none(), st.integers(-10, 10)),
       st.sampled_from(["find", "rfind", "count", "startswith", "endswith", "index", "rindex"]))
def search_functions(values, kind, sub, start, end, name):
    a = make(values, kind)
    if kind == "U":
        assume(not sub.endswith("\x00"))
    fn = getattr(np.strings, name)
    expected = []
    for v in values:
        try:
            expected.append(getattr(v, name)(sub, start, end))
        except ValueError:
            expected.append(ValueError)
    if ValueError in expected:
        try:
            fn(a, sub, start, end)
        except ValueError:
            return
        raise AssertionError(f"{name} did not raise ValueError for {values!r} sub={sub!r}")
    check(f"{name}({sub!r}, {start}, {end})", fn(a, sub, start, end), expected, values)


@settings(400)
@given(arrays, st.sampled_from(DTYPES), texts, texts, st.integers(-1, 3))
def replace_matches_str(values, kind, old, new, count):
    a = make(values, kind)
    if kind == "U":
        assume(not old.endswith("\x00") and not new.endswith("\x00"))
    check(f"replace({old!r}, {new!r}, {count})", np.strings.replace(a, old, new, count),
          [v.replace(old, new, count) for v in values], values)


@settings(400)
@given(arrays, st.sampled_from(DTYPES), st.integers(0, 12), st.sampled_from([" ", "*", "é", "\U0001f600"]),
       st.sampled_from(["center", "ljust", "rjust"]))
def padding_matches_str(values, kind, width, fill, name):
    a = make(values, kind)
    check(f"{name}({width}, {fill!r})", getattr(np.strings, name)(a, width, fill),
          [getattr(v, name)(width, fill) for v in values], values)


@settings(300)
@given(arrays, st.sampled_from(DTYPES), st.integers(0, 12))
def zfill_matches_str(values, kind, width):
    a = make(values, kind)
    check(f"zfill({width})", np.strings.zfill(a, width), [v.zfill(width) for v in values], values)


@settings(300)
@given(arrays, st.sampled_from(DTYPES), st.one_of(st.none(), st.sampled_from([" ", "a", "ab", "é́", "\U0001f600x"])),
       st.sampled_from(["strip", "lstrip", "rstrip"]))
def strip_chars_matches_str(values, kind, chars, name):
    a = make(values, kind)
    check(f"{name}({chars!r})", getattr(np.strings, name)(a, chars), [getattr(v, name)(chars) for v in values], values)


@settings(300)
@given(arrays, st.sampled_from(DTYPES), st.sampled_from([" ", "a", "é", "ab", "\U0001f600"]),
       st.sampled_from(["partition", "rpartition"]))
def partition_matches_str(values, kind, sep, name):
    a = make(values, kind)
    # Separator in the array's own dtype (NumPy 2.5.5 lacks the mixed T/U loop; added on main).
    got = getattr(np.strings, name)(a, np.array(sep, dtype=a.dtype))
    expected = [getattr(v, name)(sep) for v in values]
    if kind == "U":
        expected = [tuple(p.rstrip("\x00") for p in e) for e in expected]
    check(name, list(zip(*[g.tolist() for g in got])), expected, values)


@settings(300)
@given(arrays, st.sampled_from(DTYPES), st.integers(0, 9))
def expandtabs_matches_str(values, kind, tabsize):
    a = make(values, kind)
    check(f"expandtabs({tabsize})", np.strings.expandtabs(a, tabsize), [v.expandtabs(tabsize) for v in values], values)


@settings(300)
@given(arrays, st.sampled_from(DTYPES), st.integers(-10, 10), st.one_of(st.none(), st.integers(-10, 10)),
       st.one_of(st.none(), st.integers(-3, 3).filter(bool)))
def slice_matches_str(values, kind, start, stop, step):
    a = make(values, kind)
    if not hasattr(np.strings, "slice"):
        assume(False)
    check(f"slice({start}, {stop}, {step})", np.strings.slice(a, start, stop, step),
          [v[start:stop:step] for v in values], values)


@settings(300)
@given(arrays, arrays, st.sampled_from(DTYPES))
def comparison_and_add_match_str(left, right, kind):
    n = min(len(left), len(right))
    left, right = left[:n], right[:n]
    a, b = make(left, kind), make(right, kind)
    check("add", np.strings.add(a, b), [x + y for x, y in zip(left, right)], (left, right))
    check("less", (a < b), [x < y for x, y in zip(left, right)], (left, right))
    check("equal", (a == b), [x == y for x, y in zip(left, right)], (left, right))
    check("multiply", np.strings.multiply(a, 3), [x * 3 for x in left], left)
    check("sort", np.sort(a), sorted(left), left)
    check("argsort stable", np.argsort(a, kind="stable"), sorted(range(n), key=lambda i: left[i]), left)
    check("unique", np.unique(a), sorted(set(left)), left)


@settings(200)
@given(arrays, st.sampled_from(DTYPES))
def string_cast_roundtrips(values, kind):
    a = make(values, kind)
    width = max(1, max(len(v) for v in values))  # NumPy 2.5.5 rejects an unsized "U" target; main accepts it
    other = a.astype(f"U{width}") if kind == "T" else a.astype(np.dtypes.StringDType())
    assume(not any(v.endswith("\x00") for v in values))  # U drops trailing NULs by definition
    check("astype round trip", other.astype(a.dtype), values, values)
    enc = np.strings.encode(a, "utf-8")
    check("encode", enc, [v.encode("utf-8") for v in values], values)
    check("decode", np.strings.decode(enc, "utf-8"), values, values)


def properties():
    for f in (unary_string_functions, search_functions, replace_matches_str, padding_matches_str, zfill_matches_str,
              strip_chars_matches_str, partition_matches_str, expandtabs_matches_str, slice_matches_str,
              comparison_and_add_match_str, string_cast_roundtrips):
        yield f.__name__, f
