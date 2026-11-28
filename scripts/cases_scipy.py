"""Round two: SciPy's newer APIs against references.

- scipy.sparse *_array classes against the same operation on the dense ndarray.
- n-D coo_array (added in 1.15) reductions and transposes against NumPy.
- scipy.differentiate.derivative, integrate.tanhsinh / nsum against closed forms.
- integrate.cumulative_simpson against exact integrals of quadratics (Simpson is exact there).
- the new scipy.stats distribution classes against the long-standing scipy.stats distributions.
"""
import warnings

from hypothesis import assume, given, note, strategies as st
import numpy as np
from scipy import integrate, sparse, stats

from harness import settings

warnings.filterwarnings("ignore")

FORMATS = ["csr", "csc", "coo", "bsr", "dia", "dok", "lil"]
MINMAX = ["csr", "csc", "coo", "bsr"]  # the formats documented to have max/min/argmax/argmin
entries = st.sampled_from([0.0, 0.0, 0.0, 1.0, -2.0, 3.5, -0.0, 7.0])
special_entries = st.sampled_from([0.0, 0.0, 1.0, -2.0, np.inf, -np.inf])


@st.composite
def dense(draw, elems=entries):
    r, c = draw(st.integers(1, 4)), draw(st.integers(1, 4))
    return np.array(draw(st.lists(elems, min_size=r * c, max_size=r * c))).reshape(r, c)


def to(fmt, a, explicit_zero=False):
    s = getattr(sparse, fmt + "_array")(a)
    if explicit_zero and fmt in ("csr", "csc", "coo") and a.size:
        s = s.tocoo()
        s = sparse.coo_array((np.r_[s.data, 0.0], (np.r_[s.row, 0], np.r_[s.col, 0])), shape=a.shape)
        s = getattr(s, "to" + fmt)() if fmt != "coo" else s
    return s


def dn(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def eq(name, got, exp):
    got, exp = dn(got), np.asarray(exp)
    note(f"{name}: got={got!r} expected={exp!r}")
    assert got.shape == exp.shape, f"{name}: shape {got.shape} != {exp.shape}"
    assert np.allclose(got, exp, rtol=1e-12, atol=0, equal_nan=True), name


@settings(400)
@given(dense(), st.sampled_from(FORMATS), st.booleans(), st.sampled_from([None, 0, 1, -1]))
def sparse_reductions_match_dense(a, fmt, explicit_zero, axis):
    s = to(fmt, a, explicit_zero)
    eq(f"{fmt}.sum({axis})", s.sum(axis=axis), a.sum(axis=axis))
    eq(f"{fmt}.mean({axis})", s.mean(axis=axis), a.mean(axis=axis))
    eq(f"{fmt}.count_nonzero", s.count_nonzero(), np.count_nonzero(a))
    if fmt in MINMAX:
        for name in ("max", "min"):
            eq(f"{fmt}.{name}({axis})", getattr(s, name)(axis=axis), getattr(a, name)(axis=axis))
        for name in ("argmax", "argmin"):
            eq(f"{fmt}.{name}({axis})", getattr(s, name)(axis=axis), getattr(a, name)(axis=axis))


@settings(300)
@given(dense(special_entries), st.sampled_from(MINMAX), st.sampled_from([None, 0, 1]))
def sparse_minmax_nonfinite(a, fmt, axis):
    s = to(fmt, a)
    for name in ("max", "min", "argmax", "argmin"):
        eq(f"{fmt}.{name}({axis})", getattr(s, name)(axis=axis), getattr(a, name)(axis=axis))
    for name, ref in (("nanmax", np.nanmax), ("nanmin", np.nanmin)):
        eq(f"{fmt}.{name}({axis})", getattr(s, name)(axis=axis), ref(a, axis=axis))


@settings(400)
@given(dense(), dense(), st.sampled_from(FORMATS), st.sampled_from(FORMATS),
       st.sampled_from(["add", "sub", "multiply", "matmul", "maximum", "minimum", "ne", "lt", "gt", "le", "ge", "eq"]))
def sparse_binary_match_dense(a, b, fa, fb, op):
    if op == "matmul":
        assume(a.shape[1] == b.shape[0])
    elif op in ("maximum", "minimum", "ne", "eq", "lt", "gt", "le", "ge"):
        # Sparse maximum/minimum/comparisons do not broadcast: ValueError, or a bare
        # True/False for == and != (deliberate, see the comment in scipy/sparse/_base.py).
        assume(a.shape == b.shape)
    else:
        assume(a.shape == b.shape or b.shape == (1, 1))
    sa, sb = to(fa, a), to(fb, b)
    ops = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "multiply": lambda x, y: x * y,
           "matmul": lambda x, y: x @ y, "ne": lambda x, y: x != y, "lt": lambda x, y: x < y,
           "gt": lambda x, y: x > y, "le": lambda x, y: x <= y, "ge": lambda x, y: x >= y,
           "eq": lambda x, y: x == y}
    if op in ("maximum", "minimum"):
        got, exp = getattr(sa, op)(sb), getattr(np, op)(a, b)
    else:
        try:
            got = ops[op](sa, sb)
        except (NotImplementedError, ValueError):
            assume(False)  # documented unsupported combinations (for example sparse <= sparse)
        exp = ops[op](a, b)
    eq(f"{fa} {op} {fb}", got, exp)


@settings(300)
@given(dense(), st.sampled_from(FORMATS), st.sampled_from([0, 1, 2, 3, 0.5, -1]),
       st.sampled_from([-1.0, 0.0, 2.5]))
def sparse_scalar_ops_match_dense(a, fmt, power, scalar):
    s = to(fmt, a)
    if power in (0, -1, 0.5):
        try:
            got = s ** power
        except (ValueError, NotImplementedError):
            got = None
        note(f"{fmt} ** {power} -> {got!r}")
        if got is not None and power > 0:
            eq(f"{fmt} ** {power}", got, a ** power)
    else:
        eq(f"{fmt} ** {power}", s ** power, a ** power)
    eq(f"{fmt} * {scalar}", s * scalar, a * scalar)
    eq(f"{fmt}.multiply({scalar})", s.multiply(scalar), a * scalar)
    eq(f"abs({fmt})", abs(s), abs(a))
    eq(f"-{fmt}", -s, -a)
    eq(f"{fmt}.T", s.T, a.T)
    eq(f"{fmt}.power({power})", s.power(power) if power > 0 else s.power(1), a ** (power if power > 0 else 1))
    eq(f"{fmt} != {scalar}", s != scalar, a != scalar)
    if scalar >= 0:
        eq(f"{fmt} > {scalar}", s > scalar, a > scalar) if scalar != 0 else None
    eq(f"{fmt}.trace()", s.trace(), np.trace(a))
    eq(f"{fmt}.diagonal(1)", s.diagonal(1), np.diagonal(a, 1))


@settings(300)
@given(dense(), st.sampled_from(["csr", "csc", "coo", "dok", "lil"]), st.data())
def sparse_indexing_matches_dense(a, fmt, data):
    s = to(fmt, a)
    r, c = a.shape
    i = data.draw(st.integers(-r, r - 1))
    j = data.draw(st.integers(-c, c - 1))
    eq(f"{fmt}[{i},{j}]", s[i, j], a[i, j])
    sl = slice(data.draw(st.one_of(st.none(), st.integers(-r, r))), None, data.draw(st.sampled_from([None, 1, 2, -1])))
    eq(f"{fmt}[{sl}, :]", s[sl, :], a[sl, :])
    rows = data.draw(st.lists(st.integers(-r, r - 1), min_size=1, max_size=4))
    eq(f"{fmt}[{rows}]", s[rows], a[rows])
    eq(f"{fmt}[{rows}, {j}]", s[rows, j], a[rows, j])
    mask = np.array(data.draw(st.lists(st.booleans(), min_size=r, max_size=r)))
    eq(f"{fmt}[mask]", s[mask], a[mask])
    eq(f"{fmt}[:, {j}]", s[:, j], a[:, j])


@st.composite
def dense3(draw):
    shape = tuple(draw(st.lists(st.integers(1, 3), min_size=1, max_size=4)))
    n = int(np.prod(shape))
    return np.array(draw(st.lists(entries, min_size=n, max_size=n))).reshape(shape)


@settings(300)
@given(dense3(), st.data())
def nd_coo_matches_numpy(a, data):
    s = sparse.coo_array(a)
    axis = data.draw(st.one_of(st.none(), st.integers(-a.ndim, a.ndim - 1)))
    eq(f"coo{a.shape}.sum({axis})", s.sum(axis=axis), a.sum(axis=axis))
    eq(f"coo{a.shape}.mean({axis})", s.mean(axis=axis), a.mean(axis=axis))
    eq(f"coo{a.shape}.max({axis})", s.max(axis=axis), a.max(axis=axis))
    eq(f"coo{a.shape}.argmax({axis})", s.argmax(axis=axis), a.argmax(axis=axis))
    perm = tuple(data.draw(st.permutations(range(a.ndim))))
    eq(f"coo{a.shape}.transpose({perm})", s.transpose(axes=perm), a.transpose(perm))
    new = tuple(reversed(a.shape))
    eq(f"coo{a.shape}.reshape({new})", s.reshape(new), a.reshape(new))
    b = np.array(data.draw(st.lists(entries, min_size=a.size, max_size=a.size))).reshape(a.shape)
    eq("coo nd add", s + sparse.coo_array(b), a + b)
    eq("coo nd multiply", s.multiply(sparse.coo_array(b)), a * b)
    if a.ndim >= 2:
        k = a.shape[-1]
        v = np.array(data.draw(st.lists(entries, min_size=k, max_size=k)))
        eq("coo nd @ vector", s @ v, a @ v)


# ------------------------------------------------------------------ calculus helpers

FUNCS = {
    "exp": (np.exp, np.exp, lambda a, b: np.exp(b) - np.exp(a)),
    "sin": (np.sin, np.cos, lambda a, b: np.cos(a) - np.cos(b)),
    "cube": (lambda x: x ** 3 - 2 * x, lambda x: 3 * x ** 2 - 2, lambda a, b: (b ** 4 - a ** 4) / 4 - (b ** 2 - a ** 2)),
    "log1p2": (lambda x: np.log1p(x * x), lambda x: 2 * x / (1 + x * x),
               lambda a, b: (b * np.log1p(b * b) - 2 * b + 2 * np.arctan(b)) - (a * np.log1p(a * a) - 2 * a + 2 * np.arctan(a))),
}


@settings(300)
@given(st.sampled_from(sorted(FUNCS)), st.floats(-3, 3), st.sampled_from([1, 2, 4, 6]),
       st.sampled_from([-1, 0, 1]), st.sampled_from([0.5, 0.01]))
def derivative_matches_analytic(name, x, order, direction, step):
    from scipy.differentiate import derivative
    f, df, _ = FUNCS[name]
    res = derivative(f, x, order=order, step_direction=direction, initial_step=step)
    note(f"derivative({name}, {x}, order={order}, dir={direction}) -> {res.df!r} (status {res.status}); exact {df(x)!r}")
    if res.success:
        assert np.isclose(res.df, df(x), rtol=1e-6, atol=1e-8), "derivative reports success but is wrong"


@settings(300)
@given(st.sampled_from(sorted(FUNCS)), st.floats(-3, 3), st.floats(-3, 3))
def tanhsinh_matches_analytic(name, a, b):
    f, _, F = FUNCS[name]
    res = integrate.tanhsinh(f, a, b)
    exact = F(a, b)
    note(f"tanhsinh({name}, {a}, {b}) -> {res.integral!r} err={res.error!r} status={res.status}; exact {exact!r}")
    if res.success:
        assert abs(res.integral - exact) <= max(1e-8 * abs(exact), 1e-10) + 10 * res.error


SERIES = {  # term(k), closed form of sum_{k=a}^{b}
    "geom": (lambda k: 0.5 ** k, lambda a, b: (0.5 ** a - 0.5 ** (b + 1)) / 0.5),
    "k": (lambda k: k, lambda a, b: (a + b) * (b - a + 1) / 2),
    "telescope": (lambda k: 1 / (k * (k + 1)), lambda a, b: 1 / a - 1 / (b + 1)),
}


@settings(300)
@given(st.sampled_from(sorted(SERIES)), st.integers(1, 6), st.one_of(st.integers(1, 40), st.just(np.inf)),
       st.sampled_from([1, 2, 3]))
def nsum_matches_closed_form(name, a, b, step):
    term, closed = SERIES[name]
    assume(not (name == "k" and b == np.inf))
    assume(not (name == "telescope" and b == np.inf and step != 1))  # no closed form used here
    res = integrate.nsum(term, a, b, step=step)
    if b == np.inf:
        exact = 0.5 ** a / (1 - 0.5 ** step) if name == "geom" else closed(a, np.inf)
    else:
        exact = sum(term(k) for k in range(a, int(b) + 1, step)) if b >= a else 0.0
    note(f"nsum({name}, {a}, {b}, step={step}) -> {res.sum!r} err={res.error!r} status={res.status}; exact {exact!r}")
    if res.success:
        assert np.isclose(res.sum, exact, rtol=1e-9, atol=10 * res.error + 1e-12)


@settings(300)
@given(st.lists(st.floats(-5, 5, allow_nan=False), min_size=3, max_size=3), st.integers(3, 9), st.data(),
       st.booleans())
def cumulative_simpson_exact_on_quadratics(coef, n, data, uniform):
    c0, c1, c2 = coef
    if uniform:
        x = np.linspace(0, 3, n)
    else:
        gaps = data.draw(st.lists(st.floats(0.1, 1.0), min_size=n - 1, max_size=n - 1))
        x = np.r_[0.0, np.cumsum(gaps)]
    y = c0 + c1 * x + c2 * x ** 2
    F = lambda t: c0 * t + c1 * t ** 2 / 2 + c2 * t ** 3 / 3
    exact = F(x[1:]) - F(x[0])
    got = integrate.cumulative_simpson(y, x=x)
    note(f"cumulative_simpson over x={x!r}: got={got!r} exact={exact!r}")
    assert np.allclose(got, exact, rtol=1e-9, atol=1e-9)
    got0 = integrate.cumulative_simpson(y, x=x, initial=0)
    assert got0.shape == x.shape and got0[0] == 0 and np.allclose(got0[1:], exact, rtol=1e-9, atol=1e-9)
    assert np.isclose(integrate.simpson(y, x=x), exact[-1], rtol=1e-9, atol=1e-9)


# ------------------------------------------------------------------ new distribution infrastructure

def new_and_old(draw_kind, p):
    if draw_kind == "normal":
        return stats.Normal(mu=p[0], sigma=p[1]), stats.norm(loc=p[0], scale=p[1])
    if draw_kind == "uniform":
        return stats.Uniform(a=p[0], b=p[0] + p[1]), stats.uniform(loc=p[0], scale=p[1])
    if draw_kind == "logistic":
        return stats.Logistic(), stats.logistic()
    raise AssertionError(draw_kind)


@settings(400)
@given(st.sampled_from(["normal", "uniform", "logistic"]), st.floats(-5, 5), st.floats(0.1, 5),
       st.floats(-40, 40), st.floats(-40, 40), st.floats(1e-12, 1 - 1e-12))
def new_distributions_match_old(kind, loc, scale, x, y, p):
    new, old = new_and_old(kind, (loc, scale))
    pairs = [("pdf", new.pdf(x), old.pdf(x)), ("logpdf", new.logpdf(x), old.logpdf(x)),
             ("cdf", new.cdf(x), old.cdf(x)), ("ccdf", new.ccdf(x), old.sf(x)),
             ("logcdf", new.logcdf(x), old.logcdf(x)), ("logccdf", new.logccdf(x), old.logsf(x)),
             ("icdf", new.icdf(p), old.ppf(p)), ("iccdf", new.iccdf(p), old.isf(p)),
             ("ilogcdf", new.ilogcdf(np.log(p)), old.ppf(p)),
             ("mean", new.mean(), old.mean()), ("variance", new.variance(), old.var()),
             ("std", new.standard_deviation(), old.std()), ("median", new.median(), old.median()),
             ("entropy", new.entropy(), old.entropy()), ("skewness", new.skewness(), old.stats("s")),
             ("kurtosis_excess", new.kurtosis(convention="excess"), old.stats("k")),
             ("cdf2", new.cdf(min(x, y), max(x, y)), old.cdf(max(x, y)) - old.cdf(min(x, y)))]
    for name, got, exp in pairs:
        note(f"{kind}({loc},{scale}).{name}(x={x}, y={y}, p={p}) -> {got!r}; old {exp!r}")
        if name == "cdf2" and exp < 1e-12:
            continue  # subtraction in the old API cancels; the new one is more accurate there
        atol = 1e-9 if name in ("skewness", "kurtosis_excess", "mean", "median") else 1e-300
        assert np.allclose(got, exp, rtol=1e-7, atol=atol, equal_nan=True), name


@settings(300)
@given(st.floats(-3, 3), st.floats(0.2, 3), st.floats(-4, 4), st.floats(0.01, 0.99),
       st.sampled_from(["shift_scale", "neg", "abs", "exp", "truncate", "order_statistic", "mixture"]))
def transformed_distributions_match_reference(shift, scale, x, p, how):
    X = stats.Normal()
    if how == "shift_scale":
        Y, ref = shift + scale * X, stats.norm(loc=shift, scale=scale)
    elif how == "neg":
        Y, ref = -(X + shift), stats.norm(loc=-shift)
    elif how == "abs":
        Y, ref = abs(X), stats.halfnorm()
    elif how == "exp":
        Y, ref = stats.exp(X * scale), stats.lognorm(s=scale)
    elif how == "truncate":
        lo, hi = -abs(shift) - 0.1, abs(shift) + scale
        Y = stats.truncate(X, lo, hi)
        ref = stats.truncnorm(lo, hi)
        assume(x not in (lo, hi))  # endpoint density recorded separately (scipy-truncate-endpoint-pdf)
    elif how == "order_statistic":
        n, r = 5, 2
        Y = stats.order_statistic(X, r=r, n=n)
        # Distribution of the r-th order statistic: P(Y <= x) = betainc(r, n - r + 1, F(x)).
        from scipy.special import betainc

        class Ref:
            def cdf(self, t):
                return betainc(r, n - r + 1, stats.norm.cdf(t))
        ref = Ref()
    else:
        w = 0.3
        Y = stats.Mixture([stats.Normal(mu=shift), stats.Normal(sigma=scale)], weights=[w, 1 - w])

        class Ref:
            def cdf(self, t):
                return w * stats.norm.cdf(t, loc=shift) + (1 - w) * stats.norm.cdf(t, scale=scale)

            def pdf(self, t):
                return w * stats.norm.pdf(t, loc=shift) + (1 - w) * stats.norm.pdf(t, scale=scale)
        ref = Ref()
    got_cdf, exp_cdf = Y.cdf(x), ref.cdf(x)
    note(f"{how}(shift={shift}, scale={scale}).cdf({x}) -> {got_cdf!r}; reference {exp_cdf!r}")
    assert np.allclose(got_cdf, exp_cdf, rtol=1e-7, atol=1e-12), f"{how} cdf"
    if hasattr(ref, "pdf"):
        assert np.allclose(Y.pdf(x), ref.pdf(x), rtol=1e-7, atol=1e-12), f"{how} pdf"
    if hasattr(ref, "ppf"):
        assert np.allclose(Y.icdf(p), ref.ppf(p), rtol=1e-6, atol=1e-9), f"{how} icdf"
    if hasattr(ref, "mean") and how != "order_statistic":
        assert np.allclose(Y.mean(), ref.mean(), rtol=1e-6, atol=1e-9), f"{how} mean"
        assert np.allclose(Y.variance(), ref.var(), rtol=1e-6, atol=1e-9), f"{how} variance"


@settings(200)
@given(st.integers(0, 30), st.floats(0.01, 0.99), st.integers(-2, 32))
def binomial_matches_old(n, p, k):
    if not hasattr(stats, "Binomial"):
        assume(False)
    new, old = stats.Binomial(n=n, p=p), stats.binom(n, p)
    for name, got, exp in [("pmf", new.pmf(k), old.pmf(k)), ("cdf", new.cdf(k), old.cdf(k)),
                           ("ccdf", new.ccdf(k), old.sf(k)), ("logpmf", new.logpmf(k), old.logpmf(k)),
                           ("mean", new.mean(), old.mean()), ("variance", new.variance(), old.var()),
                           ("icdf", new.icdf(0.3), old.ppf(0.3))]:
        note(f"Binomial(n={n}, p={p}).{name}({k}) -> {got!r}; binom {exp!r}")
        assert np.allclose(got, exp, rtol=1e-8, atol=1e-300, equal_nan=True), name


def properties():
    for f in (sparse_reductions_match_dense, sparse_minmax_nonfinite, sparse_binary_match_dense,
              sparse_scalar_ops_match_dense, sparse_indexing_matches_dense, nd_coo_matches_numpy,
              derivative_matches_analytic, tanhsinh_matches_analytic, nsum_matches_closed_form,
              cumulative_simpson_exact_on_quadratics, new_distributions_match_old,
              transformed_distributions_match_reference, binomial_matches_old):
        yield f.__name__, f
