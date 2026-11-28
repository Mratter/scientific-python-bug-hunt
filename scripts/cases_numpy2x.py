"""Round two: NumPy functions added in 2.x against straightforward references.

unique_* against np.unique and Python sets, cumulative_sum/prod against np.cumsum with a
prepended identity, vecdot/matvec/vecmat against einsum with the documented conjugation,
isin kinds against Python membership, weighted quantiles against repetition, vector_norm and
matrix_norm against the textbook formulas, bitwise_count against int.bit_count.
"""
import warnings

from hypothesis import assume, given, note, strategies as st
import numpy as np

from harness import settings

warnings.filterwarnings("ignore")

INT_DTYPES = ["int8", "uint8", "int16", "int32", "int64", "uint64", "bool"]
small_ints = st.lists(st.integers(-130, 300), min_size=0, max_size=12)


def int_array(values, dtype):
    if dtype == "bool":
        return np.array([bool(v % 2) for v in values], dtype=bool)
    info = np.iinfo(dtype)
    return np.array([min(max(v, info.min), info.max) for v in values], dtype=dtype)


@settings(400)
@given(small_ints, small_ints, st.sampled_from(INT_DTYPES), st.sampled_from(INT_DTYPES), st.booleans(),
       st.sampled_from([None, "sort", "table"]))
def isin_kinds_match_membership(a_vals, b_vals, da, db, invert, kind):
    a, b = int_array(a_vals, da), int_array(b_vals, db)
    members = {int(x) for x in b.tolist()}
    expected = [(int(x) in members) != invert for x in a.tolist()]
    try:
        got = np.isin(a, b, invert=invert, kind=kind)
    except (ValueError, MemoryError, RuntimeError) as exc:
        if kind == "table":
            assume(False)  # by design: an explicit error when the table range overflows the dtype
        raise
    note(f"isin({a!r}, {b!r}, invert={invert}, kind={kind}) -> {got!r}")
    assert got.tolist() == expected


floats = st.floats(-1e6, 1e6, allow_nan=False, width=64)


@settings(300)
@given(st.lists(st.one_of(floats, st.sampled_from([0.0, -0.0, np.nan, np.inf, -np.inf, 1.0])), max_size=10))
def unique_functions_agree(values):
    x = np.array(values, dtype=float)
    vals = np.unique_values(x)
    counts = np.unique_counts(x)
    inv = np.unique_inverse(x)
    allr = np.unique_all(x)
    finite = sorted({v for v in values if v == v})
    nans = sum(v != v for v in values)
    note(f"x={x!r} values={vals!r} counts={counts!r} inverse={inv!r} all={allr!r}")
    # Array API: NaNs are distinct, so each NaN is its own unique value.
    assert np.sort(vals).tolist()[:len(finite)] == finite and len(vals) == len(finite) + nans
    for res in (counts, allr):
        assert res.counts.sum() == x.size
        for v, c in zip(res.values.tolist(), res.counts.tolist()):
            assert c == (1 if v != v else sum(1 for e in values if e == v))
    for res in (inv, allr):
        assert np.array_equal(res.values[res.inverse_indices], x, equal_nan=True)
    assert np.array_equal(x[allr.indices], allr.values, equal_nan=True)


@settings(300)
@given(st.lists(st.integers(-5, 5), min_size=0, max_size=12), st.sampled_from([(0,), (2,), (3,)]),
       st.sampled_from(["int8", "int64", "float32", "float64", "complex128", "bool", "uint8"]),
       st.sampled_from([None, "int64", "float64"]), st.booleans(), st.sampled_from(["sum", "prod"]))
def cumulative_matches_cumsum(values, rows, dtype, out_dtype, initial, op):
    r = rows[0]
    if dtype == "uint8":
        values = [abs(v) for v in values]
    if r == 0:
        x = np.array(values, dtype=dtype)
        axis = None
    else:
        n = len(values) // r * r
        x = np.array(values[:n], dtype=dtype).reshape(r, -1)
        axis = 1
    fn = np.cumulative_sum if op == "sum" else np.cumulative_prod
    ref = np.cumsum if op == "sum" else np.cumprod
    got = fn(x, axis=axis, dtype=out_dtype, include_initial=initial)
    exp = ref(x, axis=axis if axis is not None else 0, dtype=out_dtype)
    if initial:
        pad = [(0, 0)] * exp.ndim
        pad[-1] = (1, 0)
        exp = np.pad(exp, pad, constant_values=0 if op == "sum" else 1)
    note(f"{op} x={x!r} dtype={out_dtype} initial={initial}: got={got!r} expected={exp!r}")
    assert got.shape == exp.shape and got.dtype == exp.dtype and np.array_equal(got, exp)


complexes = st.complex_numbers(max_magnitude=8, allow_nan=False, allow_infinity=False)


@settings(300)
@given(st.integers(1, 3), st.integers(1, 3), st.integers(1, 2), st.data(), st.sampled_from(["c", "f", "i"]))
def vecdot_matvec_vecmat_match_einsum(m, n, batch, data, kind):
    elem = {"c": complexes, "f": st.floats(-8, 8, allow_nan=False), "i": st.integers(-8, 8)}[kind]
    dt = {"c": complex, "f": float, "i": np.int64}[kind]
    M = np.array(data.draw(st.lists(elem, min_size=batch * m * n, max_size=batch * m * n)), dtype=dt)
    M = M.reshape(batch, m, n)
    v = np.array(data.draw(st.lists(elem, min_size=batch * n, max_size=batch * n)), dtype=dt).reshape(batch, n)
    u = np.array(data.draw(st.lists(elem, min_size=batch * m, max_size=batch * m)), dtype=dt).reshape(batch, m)
    w = np.array(data.draw(st.lists(elem, min_size=batch * n, max_size=batch * n)), dtype=dt).reshape(batch, n)
    # Documented: vecdot and vecmat conjugate the first (vector) argument; matvec does not conjugate.
    checks = [("vecdot", np.vecdot(v, w), np.einsum("bi,bi->b", v.conj(), w)),
              ("linalg.vecdot", np.linalg.vecdot(v, w), np.einsum("bi,bi->b", v.conj(), w)),
              ("matvec", np.matvec(M, v), np.einsum("bij,bj->bi", M, v)),
              ("vecmat", np.vecmat(u, M), np.einsum("bi,bij->bj", u.conj(), M)),
              ("vecdot axis=0", np.vecdot(v.T, w.T, axis=0), np.einsum("bi,bi->b", v.conj(), w)),
              ("matrix_transpose", np.matrix_transpose(M), np.swapaxes(M, -1, -2)),
              ("linalg.matrix_transpose", np.linalg.matrix_transpose(M), np.swapaxes(M, -1, -2)),
              ("vecdot strided", np.vecdot(v[:, ::-1], w[:, ::-1]), np.einsum("bi,bi->b", v.conj(), w))]
    for name, got, exp in checks:
        note(f"{name}: got={got!r} expected={exp!r}")
        assert got.shape == exp.shape and np.allclose(got, exp, rtol=1e-12, atol=1e-9), name


@settings(400)
@given(st.lists(st.floats(-100, 100, allow_nan=False), min_size=1, max_size=8), st.data(),
       st.sampled_from(["inverted_cdf"]), st.lists(st.floats(0, 1), min_size=1, max_size=3), st.booleans())
def weighted_quantile_matches_repetition(values, data, method, qs, nan_version):
    w = data.draw(st.lists(st.integers(0, 4), min_size=len(values), max_size=len(values)))
    assume(sum(w) > 0)
    x = np.array(values)
    rep = np.repeat(x, w)
    fn = np.nanquantile if nan_version else np.quantile
    got = fn(x, qs, weights=np.array(w, dtype=float), method=method)
    exp = np.quantile(rep, qs, method=method)
    note(f"{fn.__name__}({x!r}, {qs}, weights={w}) -> {got!r}; repeated -> {exp!r}")
    assert np.array_equal(got, exp)
    gotp = np.percentile(x, np.array(qs) * 100, weights=np.array(w, dtype=float), method=method)
    assert np.allclose(gotp, exp)


@settings(300)
@given(st.lists(st.floats(-1e3, 1e3, allow_nan=False), min_size=1, max_size=9),
       st.sampled_from([None, 0, 1, 2, 3, 0.5, -1, -2, np.inf, -np.inf]), st.booleans())
def vector_norm_matches_formula(values, ord_, keepdims):
    x = np.array(values)
    a = np.abs(x)
    if ord_ is None or ord_ == 2:
        exp = np.sqrt(np.sum(a ** 2))
    elif ord_ == np.inf:
        exp = a.max()
    elif ord_ == -np.inf:
        exp = a.min()
    elif ord_ == 0:
        exp = float(np.count_nonzero(x))
    else:
        with np.errstate(divide="ignore"):
            exp = np.sum(a ** float(ord_)) ** (1.0 / ord_)
    got = np.linalg.vector_norm(x, ord=ord_, keepdims=keepdims)
    note(f"vector_norm({x!r}, ord={ord_}) -> {got!r}; formula -> {exp!r}")
    assert np.shape(got) == ((1,) if keepdims else ())
    assert np.allclose(got, exp, rtol=1e-10, atol=0, equal_nan=True)
    x2 = x.reshape(1, -1)
    got2 = np.linalg.vector_norm(x2, ord=ord_, axis=(0, 1))
    assert np.allclose(got2, exp, rtol=1e-10, equal_nan=True)


@settings(300)
@given(st.lists(st.integers(-2**63, 2**64 - 1), min_size=1, max_size=6),
       st.sampled_from(["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"]))
def bitwise_count_matches_int(values, dtype):
    info = np.iinfo(dtype)
    vals = [v for v in values if info.min <= v <= info.max]
    assume(vals)
    x = np.array(vals, dtype=dtype)
    got = np.bitwise_count(x).tolist()
    exp = [abs(int(v)).bit_count() for v in vals]
    note(f"bitwise_count({x!r}) -> {got}; expected {exp}")
    assert got == exp


@settings(300)
@given(st.lists(st.floats(-50, 50, allow_nan=False), min_size=0, max_size=8), st.data())
def trapezoid_matches_formula(ys, data):
    xs = sorted(data.draw(st.lists(st.floats(-50, 50, allow_nan=False), min_size=len(ys), max_size=len(ys))))
    y, x = np.array(ys), np.array(xs)
    exp = sum((x[i + 1] - x[i]) * (y[i + 1] + y[i]) / 2 for i in range(len(ys) - 1)) if len(ys) > 1 else 0.0
    got = np.trapezoid(y, x)
    assert np.isclose(got, exp, rtol=1e-9, atol=1e-9), (got, exp)


@settings(200)
@given(st.lists(st.one_of(st.floats(allow_nan=True, allow_infinity=True, width=32), st.just(-0.0)),
                min_size=0, max_size=9), st.sampled_from(["float16", "float32", "float64"]),
       st.sampled_from(["quicksort", "stable", "heapsort", "mergesort"]), st.booleans())
def sort_kinds_agree(values, dtype, kind, use_stable_kw):
    x = np.array(values, dtype=dtype)
    got = np.sort(x, stable=True) if use_stable_kw else np.sort(x, kind=kind)
    exp = np.array(sorted(x.tolist(), key=lambda v: (v != v, v)), dtype=dtype)
    assert np.array_equal(got, exp, equal_nan=True), (got, exp)
    idx = np.argsort(x, kind="stable")
    exp_idx = sorted(range(len(x)), key=lambda i: (x[i] != x[i], x[i]))
    assert idx.tolist() == exp_idx, (idx, exp_idx)


def properties():
    for f in (isin_kinds_match_membership, unique_functions_agree, cumulative_matches_cumsum,
              vecdot_matvec_vecmat_match_einsum, weighted_quantile_matches_repetition, vector_norm_matches_formula,
              bitwise_count_matches_int, trapezoid_matches_formula, sort_kinds_agree):
        yield f.__name__, f
