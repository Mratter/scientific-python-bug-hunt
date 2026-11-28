"""Round three, property 1: scikit-learn never modifies the caller's arrays.

For every estimator instance scikit-learn's own common tests build, and every dataset kind
(dense float, float with NaN, positive, int, object with NaN, CSR, CSC), fit and then call
each public method; after every call the caller's X, y, sample_weight and any array the
caller got back from transform and passed in again must be bit-identical to before.
Estimators with a copy parameter set to False are skipped (in-place work is documented).
Exceptions raised by the estimator are not failures here (unsupported input).
"""
import warnings

import numpy as np

from sk_common import copy_disabled, datasets, identical, instances, kind, snapshot, targets

warnings.filterwarnings("ignore")

METHODS = ["transform", "predict", "predict_proba", "predict_log_proba", "decision_function", "score_samples",
           "score", "predict_quantiles", "apply", "kneighbors", "fit_predict", "fit_transform"]


def call(fn, args, owned):
    before = [snapshot(a) for a in owned]
    try:
        out = fn(*args)
    except Exception:
        out = None
    for i, (a, b) in enumerate(zip(owned, before)):
        if not identical(a, b):
            return out, i
    return out, None


def make_check(name, est):
    from sklearn.base import clone

    def check(data_name, y_name):
        X = datasets()[data_name]
        y = None if y_name == "none" else targets()[y_name]
        w = np.linspace(0.5, 2.0, X.shape[0])
        e = clone(est)
        owned = [X] + ([y] if y is not None else [])
        fit_args = (X, y) if y is not None else (X,)
        _, bad = call(e.fit, fit_args, owned)
        assert bad is None, f"{name}.fit modified argument {bad} ({data_name}, y={y_name})"
        # sample_weight path
        e2 = clone(est)
        try:
            import inspect
            if "sample_weight" in inspect.signature(e2.fit).parameters:
                _, bad = call(lambda *a: e2.fit(*a, sample_weight=w), fit_args, owned + [w])
                assert bad is None, f"{name}.fit(sample_weight) modified argument {bad} ({data_name}, y={y_name})"
        except (TypeError, ValueError):
            pass
        for m in METHODS:
            fn = getattr(e, m, None)
            if fn is None:
                continue
            args = (X, y) if m == "score" and y is not None else (X,)
            if m in ("fit_predict", "fit_transform"):
                args = fit_args
            out, bad = call(fn, args, owned)
            assert bad is None, f"{name}.{m} modified argument {bad} ({data_name}, y={y_name})"
            if m == "transform" and out is not None and hasattr(e, "inverse_transform"):
                _, bad = call(e.inverse_transform, (out,), [out])
                assert bad is None, f"{name}.inverse_transform modified its input ({data_name}, y={y_name})"
        if hasattr(e, "inverse_transform") and getattr(e, "transform", None) is None:
            _, bad = call(e.inverse_transform, (X,), owned)
            assert bad is None, f"{name}.inverse_transform modified its input ({data_name})"
    return check


def properties():
    for name, est in instances():
        if copy_disabled(est):
            continue
        k = kind(est)
        ys = {"classifier": ["bin", "mc"], "regressor": ["reg"], "outlier_detector": ["none"],
              "clusterer": ["none"]}.get(k, ["bin", "none"])
        yield f"mutation:{name}", [list(datasets()), ys], make_check(name, est)


def metric_properties():
    """Metrics: every public function of sklearn.metrics on several argument shapes."""
    import inspect
    import sklearn.metrics as M
    t = targets()
    D = datasets()
    proba = np.c_[np.linspace(0.1, 0.9, 14), 1 - np.linspace(0.1, 0.9, 14)]
    proba3 = np.full((14, 3), 1 / 3) + np.eye(3)[t["mc"]] * 0.1
    proba3 /= proba3.sum(1, keepdims=True)
    shapes = {
        "bin_labels": (t["bin"].copy(), np.roll(t["bin"], 1).copy()),
        "bin_scores": (t["bin"].copy(), np.linspace(-1, 1, 14)),
        "bin_proba": (t["bin"].copy(), proba[:, 1].copy()),
        "mc_labels": (t["mc"].copy(), np.roll(t["mc"], 1).copy()),
        "mc_proba": (t["mc"].copy(), proba3),
        "reg": (t["reg"].copy(), t["reg"][::-1].copy() + 0.1),
        "reg_pos": (t["reg"].copy() + 1, t["reg"][::-1].copy() + 1.1),
        "multilabel": (t["multi"].copy(), np.roll(t["multi"], 1, axis=0).copy()),
        "X_labels": (D["float"].copy(), t["mc"].copy()),
        "X": (D["float"].copy(),),
        "X_Y": (D["float"].copy(), D["float_pos"].copy()),
        "csr_X": (D["csr"].copy(),),
        "nan_X": (D["float_nan"].copy(),),
    }
    for fname in sorted(M.__all__):
        fn = getattr(M, fname)
        if isinstance(fn, type) or not callable(fn) or fname.startswith(("get_", "make_", "check_")):
            continue

        def check(shape, weighted, fn=fn, fname=fname):
            args = shapes[shape]
            args = tuple(snapshot(a) for a in args)
            kwargs = {}
            owned = list(args)
            if weighted:
                try:
                    if "sample_weight" not in inspect.signature(fn).parameters:
                        return
                except (TypeError, ValueError):
                    return
                kwargs["sample_weight"] = np.linspace(0.5, 2.0, 14)
                owned.append(kwargs["sample_weight"])
            _, bad = call(lambda *a: fn(*a, **kwargs), args, owned)
            assert bad is None, f"metrics.{fname} modified argument {bad} ({shape}, weighted={weighted})"
        yield f"metric_mutation:{fname}", [list(shapes), [False, True]], check


_props = properties


def properties():  # noqa: F811 - estimators first, then metrics
    yield from _props()
    yield from metric_properties()
