"""Shared scikit-learn helpers for round three: enumeration, datasets, snapshots.

Estimators come from sklearn.utils.all_estimators() and the instances scikit-learn's own
common tests use (_construct_instances), so nothing is hand-picked. Metrics come from
sklearn.metrics.__all__.
"""
import copy
import warnings

import numpy as np
from scipy import sparse

warnings.filterwarnings("ignore")


def instances():
    from sklearn.utils import all_estimators
    from sklearn.utils._test_common.instance_generator import _construct_instances
    out = []
    for name, cls in all_estimators():
        try:
            for i, est in enumerate(_construct_instances(cls)):
                out.append((f"{name}#{i}", est))
        except Exception:
            pass
    return out


def copy_disabled(est):
    """True when a documented copy parameter is off, so in-place work is allowed."""
    for k, v in est.get_params(deep=False).items():
        if ("copy" in k or k in ("inplace",)) and v is False:
            return True
    return False


def tags(est):
    try:
        return est.__sklearn_tags__()
    except Exception:
        return None


def kind(est):
    t = tags(est)
    return getattr(t, "estimator_type", None) if t else None


RNG = np.random.RandomState(0)
BASE = np.round(RNG.uniform(-3, 3, size=(14, 4)), 2)


def datasets():
    """Named inputs. Columns include an all-zero column and a column with NaN."""
    X = BASE.copy()
    X[:, 2] = 0.0
    Xnan = X.copy()
    Xnan[[1, 5], 1] = np.nan
    Xpos = np.abs(X) + 0.5
    Xint = np.round(X * 2).astype(np.int64)
    Xobj = np.array([["a", "x"], ["b", "y"], ["a", "y"], ["c", "x"], [np.nan, "x"], ["b", "y"], ["a", "x"],
                     ["c", "y"], ["b", "x"], ["a", "y"], ["c", "x"], ["b", "y"], ["a", "x"], ["b", "x"]],
                    dtype=object)
    return {
        "float": X,
        "float_nan": Xnan,
        "float_pos": Xpos,
        "int": Xint,
        "object": Xobj,
        "csr": sparse.csr_array(np.where(np.abs(X) < 1, 0.0, X)),
        "csc": sparse.csc_array(np.where(np.abs(X) < 1, 0.0, X)),
        "csr_pos": sparse.csr_array(np.where(np.abs(X) < 1, 0.0, np.abs(X))),
    }


def targets(n=14):
    y_bin = np.array([0, 1] * (n // 2))
    y_mc = np.arange(n) % 3
    y_reg = np.round(np.linspace(-1, 2, n) ** 2, 3)
    y_multi = np.c_[y_bin, 1 - y_bin, y_mc == 2].astype(np.int64)
    return dict(bin=y_bin, mc=y_mc, reg=y_reg, multi=y_multi)


def snapshot(x):
    return copy.deepcopy(x)


def identical(a, b):
    """Bit-level equality for arrays and sparse arrays (NaN equal to NaN, same dtype and order)."""
    if sparse.issparse(a) or sparse.issparse(b):
        if not (sparse.issparse(a) and sparse.issparse(b)) or a.format != b.format or a.shape != b.shape:
            return False
        parts = [p for p in ("data", "indices", "indptr", "row", "col", "offsets") if hasattr(a, p)]
        if a.format == "coo":
            parts = ["data", "row", "col"]
        return all(identical(np.asarray(getattr(a, p)), np.asarray(getattr(b, p))) for p in parts)
    if isinstance(a, np.ndarray):
        if not isinstance(b, np.ndarray) or a.dtype != b.dtype or a.shape != b.shape:
            return False
        if a.dtype == object:
            return all((x is y) or (x == y) or (x != x and y != y) for x, y in zip(a.ravel(), b.ravel()))
        return a.tobytes() == b.tobytes()
    return True
