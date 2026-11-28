"""Round three, property 2: sparse input gives the same result as the same data dense.

For every estimator instance whose tags declare sparse support: fit on the dense matrix
and on CSR and CSC copies of it, then compare every prediction/transform output and
every fitted array attribute (name ending in "_"). Matrices include an all-zero column,
explicit stored zeros, a column whose only stored entries are NaN (only for estimators
that declare NaN support), a single row and a single column. Only pairs where both fits
succeed are compared. Tolerance rtol 1e-6, atol 1e-8: sparse code paths may sum in a
different order.
"""
import warnings

import numpy as np
from scipy import sparse

from sk_common import instances, kind, tags, targets

warnings.filterwarnings("ignore")

METHODS = ["transform", "predict", "predict_proba", "decision_function", "score_samples"]
R = np.random.RandomState(1)


def matrices():
    base = np.round(R.uniform(-3, 3, size=(14, 4)), 2)
    base[np.abs(base) < 1.2] = 0
    zero_col = base.copy()
    zero_col[:, 1] = 0
    nan_only = base.copy()
    nan_only[:, 2] = 0
    nan_only[[3, 7], 2] = np.nan
    pos = np.abs(base)
    return {"zero_col": zero_col, "nan_only_col": nan_only, "positive": pos,
            "single_row": base[:1].copy(), "single_col": base[:, :1].copy(), "explicit_zeros": base}


def to_sparse(X, fmt, name):
    S = getattr(sparse, fmt + "_array")(X)
    if name == "explicit_zeros":
        S = S.tocoo()
        r, c = np.nonzero(X == 0)
        S = sparse.coo_array((np.r_[S.data, np.zeros(len(r))], (np.r_[S.row, r], np.r_[S.col, c])), shape=X.shape)
        S = getattr(S, "to" + fmt)()
        assert S.nnz == X.size
    return S


def dense(a):
    return a.toarray() if sparse.issparse(a) else np.asarray(a)


def compare(what, a, b):
    if a is None or b is None:
        return
    try:
        A, B = dense(a), dense(b)
    except Exception:
        return
    if A.dtype == object or B.dtype == object:
        assert A.shape == B.shape and all(
            (x == y) or (x != x and y != y) for x, y in zip(A.ravel(), B.ravel())), what
        return
    assert A.shape == B.shape, f"{what}: shape {A.shape} dense vs {B.shape} sparse"
    if A.dtype.kind in "biufc" and B.dtype.kind in "biufc":
        assert np.allclose(A.astype(complex), B.astype(complex), rtol=1e-6, atol=1e-8, equal_nan=True), \
            f"{what}: values differ"


def outputs(est, X, y):
    out = {}
    try:
        est.fit(X, y) if y is not None else est.fit(X)
    except Exception as exc:
        return None
    for m in METHODS:
        fn = getattr(est, m, None)
        if fn is None:
            continue
        try:
            out[m] = fn(X)
        except Exception:
            out[m] = None
    for k, v in vars(est).items():
        if k.endswith("_") and not k.startswith("_") and (isinstance(v, np.ndarray) or sparse.issparse(v)):
            out["attr " + k] = v
    return out


def make_check(name, est, allow_nan):
    from sklearn.base import clone

    def check(mname, fmt, y_name):
        X = matrices()[mname]
        if mname == "nan_only_col" and not allow_nan:
            return
        y = None if y_name == "none" else targets()[y_name][:X.shape[0]]
        if y_name in ("bin", "mc") and X.shape[0] == 1:
            return
        e = clone(est)
        if "random_state" in e.get_params():
            e.set_params(random_state=0)
        d = outputs(clone(e), X, y)
        s = outputs(clone(e), to_sparse(X, fmt, mname), y)
        if d is None or s is None:
            return
        for key in d:
            if key in s:
                compare(f"{name} {key} ({mname}, {fmt}, y={y_name})", d[key], s[key])
        missing = [k for k in d if k.startswith("attr") and k not in s]
        assert not missing, f"{name}: fitted attributes only on dense: {missing} ({mname}, {fmt})"
    return check


def properties():
    for name, est in instances():
        t = tags(est)
        if t is None or not getattr(t.input_tags, "sparse", False):
            continue
        k = kind(est)
        ys = {"classifier": ["bin"], "regressor": ["reg"]}.get(k, ["none"])
        yield f"sparse:{name}", [list(matrices()), ["csr", "csc"], ys], make_check(
            name, est, getattr(t.input_tags, "allow_nan", False))
