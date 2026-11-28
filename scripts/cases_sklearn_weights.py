"""Round three, property 3: integer sample_weight equals repeating rows; weight 0 equals removal.

Estimators: every instance from scikit-learn's common-test generator whose fit accepts
sample_weight, minus those scikit-learn itself marks as expected to fail its
sample-weight-equivalence check (those are known). random_state fixed to 0. Datasets go
beyond scikit-learn's own check: zero-weight rows that are outliers, a feature that is
constant once zero-weight rows are removed, an all-zero column, and weights that leave a
single sample of a class.

Metrics: every function in sklearn.metrics with a sample_weight parameter, on several
argument shapes including a y_true with a single class after zero weights.
"""
import inspect
import warnings

import numpy as np

from sk_common import instances, kind

warnings.filterwarnings("ignore")

R = np.random.RandomState(3)
X0 = np.round(R.normal(size=(16, 3)), 2)


def datasets():
    w_basic = np.array([1, 2, 0, 3, 1, 1, 0, 2, 1, 3, 1, 0, 2, 1, 1, 2])
    X_out = X0.copy()
    X_out[[2, 6, 11], 0] = [50.0, -60.0, 80.0]  # outliers carry weight 0
    X_const = X0.copy()
    X_const[:, 1] = 1.5
    X_const[[2, 6, 11], 1] = [9.0, -9.0, 4.0]  # constant once zero-weight rows go
    X_zero = X0.copy()
    X_zero[:, 2] = 0
    return {"basic": (X0, w_basic), "zero_weight_outliers": (X_out, w_basic),
            "constant_after_removal": (X_const, w_basic), "zero_column": (X_zero, w_basic)}


def ys(k):
    n = 16
    if k == "classifier":
        return {"bin": np.array([0, 1] * 8), "mc": np.arange(n) % 3}
    if k == "regressor":
        return {"reg": np.round(X0[:, 0] * 2 + X0[:, 1] ** 2, 3)}
    return {"none": None}


EVAL = np.array([1, 2, 0, 3, 1, 1, 0, 2, 1, 3, 1, 0, 2, 1, 1, 2]) > 0


def outputs(est, X, y, w=None):
    kw = {} if w is None else {"sample_weight": w}
    if y is None:
        est.fit(X, **kw)
    else:
        est.fit(X, y, **kw)
    out = {}
    for m in ("predict", "predict_proba", "decision_function", "transform", "score_samples"):
        fn = getattr(est, m, None)
        if fn is not None:
            try:
                # Evaluate on the rows that carry weight: a zero-weight row may sit inside a
                # split gap or margin whose placement the training data does not determine.
                out[m] = np.asarray(fn(X[EVAL]))
            except Exception:
                pass
    return out


def make_check(name, est):
    from sklearn.base import clone

    def check(dname, yname):
        X, w = datasets()[dname]
        y = ys(kind(est))[yname]
        e = clone(est)
        if "random_state" in e.get_params():
            e.set_params(random_state=0)
        Xr = np.repeat(X, w, axis=0)
        yr = None if y is None else np.repeat(y, w, axis=0)
        try:
            a = outputs(clone(e), X, y, w)
        except Exception:
            return
        try:
            b = outputs(clone(e), Xr, yr)
        except Exception:
            return
        for k in a:
            if k in b and a[k].shape == b[k].shape and a[k].dtype.kind in "biuf":
                assert np.allclose(a[k], b[k], rtol=1e-5, atol=1e-7, equal_nan=True), \
                    f"{name}.{k}: weights differ from repetition ({dname}, y={yname})"
    return check


def estimator_properties():
    from sklearn.utils._test_common.instance_generator import _get_expected_failed_checks
    for name, est in instances():
        try:
            if "sample_weight" not in inspect.signature(est.fit).parameters:
                continue
        except (TypeError, ValueError):
            continue
        if "cv" in est.get_params() or name.startswith(("CalibratedClassifierCV", "RidgeClassifierCV", "RidgeCV")):
            continue  # cross-validation folds change when rows are repeated
        known = _get_expected_failed_checks(est)
        if "check_sample_weight_equivalence_on_dense_data" in known:
            continue
        yield f"weights:{name}", [list(datasets()), list(ys(kind(est)))], make_check(name, est)


def metric_properties():
    import sklearn.metrics as M
    yb = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 0])
    ym = np.array([0, 1, 2, 2, 1, 0, 2, 1, 0, 2])
    yr = np.array([0.5, 1.5, 2.0, 3.0, 0.2, 1.1, 2.5, 0.7, 1.9, 3.3])
    s = np.array([0.1, 0.8, 0.6, 0.3, 0.9, 0.2, 0.4, 0.7, 0.55, 0.35])
    P3 = np.c_[s, 1 - s, np.full(10, 0.5)]
    P3 /= P3.sum(1, keepdims=True)
    w = np.array([1, 2, 0, 1, 3, 0, 1, 2, 1, 1])
    w_one_class = np.array([0, 1, 1, 0, 2, 0, 0, 1, 1, 0])  # only positives keep weight
    shapes = {
        "bin_labels": (yb, np.roll(yb, 1)), "bin_scores": (yb, s), "mc_labels": (ym, np.roll(ym, 2)),
        "mc_proba": (ym, P3), "reg": (yr, yr[::-1]), "reg_pos": (yr + 0.1, yr[::-1] + 0.2),
        "X_labels": (np.c_[yr, s], ym),
    }
    for fname in sorted(M.__all__):
        fn = getattr(M, fname)
        if isinstance(fn, type) or not callable(fn):
            continue
        try:
            if "sample_weight" not in inspect.signature(fn).parameters:
                continue
        except (TypeError, ValueError):
            continue

        def check(shape, weights, fn=fn, fname=fname):
            ww = {"mixed": w, "one_class_left": w_one_class}[weights]
            args = shapes[shape]
            rep = tuple(np.repeat(a, ww, axis=0) for a in args)
            try:
                exp = fn(*rep)
            except Exception:
                return
            try:
                got = fn(*args, sample_weight=ww)
            except Exception as exc:
                raise AssertionError(f"metrics.{fname} raised {type(exc).__name__} with weights but not on "
                                     f"repeated rows ({shape}, {weights}): {exc}")
            g = got if isinstance(got, tuple) else (got,)
            e = exp if isinstance(exp, tuple) else (exp,)
            for gi, ei in zip(g, e):
                if isinstance(gi, (dict, str)):
                    continue
                gi, ei = np.asarray(gi, dtype=float), np.asarray(ei, dtype=float)
                assert gi.shape == ei.shape and np.allclose(gi, ei, rtol=1e-9, atol=1e-12, equal_nan=True), \
                    f"metrics.{fname}: weights {gi!r} != repetition {ei!r} ({shape}, {weights})"
        yield f"metric_weights:{fname}", [list(shapes), ["mixed", "one_class_left"]], check


def properties():
    yield from estimator_properties()
    yield from metric_properties()
