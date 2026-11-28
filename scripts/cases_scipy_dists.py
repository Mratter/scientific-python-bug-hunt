"""Round three, property 4: SciPy's new distribution infrastructure against itself, the old
distributions, and impossible values.

Distributions: the native classes (Normal, Uniform, Logistic, Binomial where usable) and
stats.make_distribution() of every old continuous distribution in SciPy's own test list
(scipy.stats._distr_params.distcont), each at the identity and under shift/scale
transforms far from the origin, tiny and huge scales.

Checks, in order of how unarguable they are:
- impossible values: negative variance or even central moment, kurtosis below 1 or below
  skewness**2 + 1, cdf outside [0, 1] or decreasing, ccdf + cdf != 1;
- round trips: cdf(icdf(p)) == p;
- agreement with the old frozen distribution (moments, pdf, cdf, sf, logcdf, ppf,
  entropy) where the old value is finite.
"""
import warnings

import numpy as np
from scipy import stats
from scipy.stats._distr_params import distcont

warnings.filterwarnings("ignore")

TRANSFORMS = {"identity": (0.0, 1.0), "far": (1e4, 1.0), "tiny_scale": (0.0, 1e-3), "huge_scale": (-50.0, 1e3),
              "far_and_narrow": (1e5, 0.01)}
PS = np.array([1e-10, 1e-4, 0.1, 0.5, 0.9, 1 - 1e-4, 1 - 1e-10])
SKIP = {"levy_stable", "studentized_range", "kstwo", "vonmises", "vonmises_line", "genhyperbolic", "kappa4",
        "geninvgauss", "rv_histogram_instance", "irwinhall", "norminvgauss", "jf_skew_t"}  # slow or unsupported


def close(a, b, rtol, atol):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=rtol, atol=atol, equal_nan=True)


def build(name, shapes, tname):
    loc, scale = TRANSFORMS[tname]
    old_cls = getattr(stats, name)
    New = stats.make_distribution(old_cls)
    names = [s.strip() for s in old_cls.shapes.split(",")] if old_cls.shapes else []
    X = New(**dict(zip(names, shapes)))
    Y = X if (loc, scale) == (0.0, 1.0) else loc + scale * X
    return Y, old_cls(*shapes, loc=loc, scale=scale)


def check_dist(Y, old, label):
    # impossible values first
    var = float(Y.variance())
    assert not var < 0, f"{label}: variance {var} < 0"
    m4 = float(Y.moment(4, kind="central"))
    assert not m4 < 0, f"{label}: 4th central moment {m4} < 0"
    sk, ku = float(Y.skewness()), float(Y.kurtosis())
    if np.isfinite(sk) and np.isfinite(ku):
        assert ku >= sk ** 2 + 1 - 1e-6 * max(1, ku), f"{label}: kurtosis {ku} < skewness**2 + 1 = {sk**2 + 1}"
    x = np.asarray(old.ppf(PS), dtype=float)
    x = x[np.isfinite(x)]
    if x.size:
        c = np.asarray(Y.cdf(x), dtype=float)
        assert np.all((c >= 0) & (c <= 1)), f"{label}: cdf outside [0, 1]: {c} at {x}"
        assert np.all(np.diff(c) >= -1e-12), f"{label}: cdf decreasing: {c} at {x}"
        cc = np.asarray(Y.ccdf(x), dtype=float)
        assert close(c + cc, 1, 1e-9, 1e-9), f"{label}: cdf + ccdf != 1: {c + cc}"
    # round trip in the interior
    p = PS[1:-1]
    q = np.asarray(Y.icdf(p), dtype=float)
    back = np.asarray(Y.cdf(q), dtype=float)
    ok = np.isfinite(q)
    assert close(back[ok], p[ok], 1e-6, 1e-10), f"{label}: cdf(icdf(p)) {back} != p {p}"
    # agreement with the old distribution
    m, v, s, k = (float(t) for t in old.stats("mvsk"))
    for what, got, exp, rtol, atol in [("mean", Y.mean(), m, 1e-7, 1e-9 * max(1, abs(m))),
                                       ("variance", var, v, 1e-6, 1e-12),
                                       ("skewness", sk, s, 1e-5, 1e-6),
                                       ("kurtosis", ku, k + 3, 1e-5, 1e-6)]:
        if np.isfinite(exp) and abs(exp) < 1e12:
            assert close(got, exp, rtol, atol), f"{label}: {what} {float(got)!r} vs old {exp!r}"
    if x.size:
        for what, got, exp in [("pdf", Y.pdf(x), old.pdf(x)), ("cdf", Y.cdf(x), old.cdf(x)),
                               ("ccdf", Y.ccdf(x), old.sf(x)), ("logcdf", Y.logcdf(x), old.logcdf(x))]:
            exp = np.asarray(exp, dtype=float)
            fin = np.isfinite(exp)
            assert close(np.asarray(got, dtype=float)[fin], exp[fin], 1e-6, 1e-300), \
                f"{label}: {what} {np.asarray(got)[fin]!r} vs old {exp[fin]!r} at {x[fin]!r}"
    icdf_old = np.asarray(old.ppf(p), dtype=float)
    fin = np.isfinite(icdf_old)
    assert close(q[fin], icdf_old[fin], 1e-6, 1e-9 * max(1.0, float(np.nanmax(np.abs(icdf_old[fin])) if fin.any() else 1))), \
        f"{label}: icdf {q[fin]!r} vs old ppf {icdf_old[fin]!r}"


def make_check(name, shapes):
    def check(tname):
        try:
            Y, old = build(name, shapes, tname)
        except Exception:
            return  # not constructible with the new infrastructure
        check_dist(Y, old, f"{name}{tuple(shapes)} {tname}")
    return check


def native_check(tname):
    loc, scale = TRANSFORMS[tname]
    for label, Y, old in [
        ("Normal", stats.Normal(mu=loc, sigma=scale), stats.norm(loc, scale)),
        ("Uniform", stats.Uniform(a=loc, b=loc + scale), stats.uniform(loc, scale)),
        ("Logistic", loc + scale * stats.Logistic(), stats.logistic(loc, scale)),
        ("Normal shifted", loc + scale * stats.Normal(), stats.norm(loc, scale)),
    ]:
        check_dist(Y, old, f"{label} {tname}")


def properties():
    yield "dists:native", [list(TRANSFORMS)], native_check
    for name, shapes in distcont:
        if name in SKIP or not hasattr(stats, name):
            continue
        yield f"dists:{name}{tuple(shapes)}", [list(TRANSFORMS)], make_check(name, list(shapes))
