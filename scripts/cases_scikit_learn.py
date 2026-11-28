"""Round two: scikit-learn metrics and transformers.

Metamorphic relations with unambiguous answers:
- integer sample_weight equals repeating rows (documented meaning of sample_weight in the glossary);
- the order of samples does not change a metric;
- clustering scores do not depend on the names of the labels, and match the textbook formulas;
- sparse input gives the same result as dense input for transformers that accept both.
"""
import warnings

from hypothesis import assume, given, note, strategies as st
import numpy as np
from scipy import sparse
from sklearn import metrics, preprocessing

from harness import settings

warnings.filterwarnings("ignore")


def close(name, got, exp, rtol=1e-9, atol=1e-12):
    note(f"{name}: got={got!r} expected={exp!r}")
    if isinstance(exp, tuple):
        for g, e in zip(got, exp):
            close(name, g, e, rtol, atol)
        return
    g, e = np.asarray(got, dtype=float), np.asarray(exp, dtype=float)
    assert g.shape == e.shape, f"{name}: shape {g.shape} != {e.shape}"
    assert np.allclose(g, e, rtol=rtol, atol=atol, equal_nan=True), name


@st.composite
def classification(draw, n_classes=None, proba=False):
    k = n_classes or draw(st.integers(2, 4))
    n = draw(st.integers(1, 12))
    y_true = np.array(draw(st.lists(st.integers(0, k - 1), min_size=n, max_size=n)))
    y_pred = np.array(draw(st.lists(st.integers(0, k - 1), min_size=n, max_size=n)))
    w = np.array(draw(st.lists(st.integers(0, 3), min_size=n, max_size=n)))
    assume(w.sum() > 0)
    score = None
    if proba:
        score = np.array(draw(st.lists(st.sampled_from([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]), min_size=n, max_size=n)))
    return y_true, y_pred, w, score


def label_metrics():
    m = metrics
    out = {
        "accuracy": m.accuracy_score, "balanced_accuracy": m.balanced_accuracy_score,
        "adjusted_balanced_accuracy": lambda a, b, **k: m.balanced_accuracy_score(a, b, adjusted=True, **k),
        "matthews": m.matthews_corrcoef, "hamming": m.hamming_loss, "zero_one": m.zero_one_loss,
        "kappa": m.cohen_kappa_score,
        "kappa_linear": lambda a, b, **k: m.cohen_kappa_score(a, b, weights="linear", **k),
        "kappa_quadratic": lambda a, b, **k: m.cohen_kappa_score(a, b, weights="quadratic", **k),
        "confusion": lambda a, b, **k: m.confusion_matrix(a, b, labels=[0, 1, 2, 3], **k),
        "confusion_norm_true": lambda a, b, **k: m.confusion_matrix(a, b, labels=[0, 1, 2, 3], normalize="true", **k),
        "confusion_norm_all": lambda a, b, **k: m.confusion_matrix(a, b, labels=[0, 1, 2, 3], normalize="all", **k),
        "multilabel_confusion": lambda a, b, **k: m.multilabel_confusion_matrix(a, b, labels=[0, 1, 2, 3], **k),
    }
    for avg in ("micro", "macro", "weighted"):
        for name, fn in (("precision", m.precision_score), ("recall", m.recall_score), ("f1", m.f1_score),
                         ("jaccard", m.jaccard_score)):
            out[f"{name}_{avg}"] = (lambda fn, avg: lambda a, b, **k: fn(a, b, average=avg, zero_division=0,
                                                                          labels=[0, 1, 2, 3], **k))(fn, avg)
        out[f"fbeta2_{avg}"] = (lambda avg: lambda a, b, **k: m.fbeta_score(
            a, b, beta=2, average=avg, zero_division=0, labels=[0, 1, 2, 3], **k))(avg)
    out["prfs"] = lambda a, b, **k: m.precision_recall_fscore_support(a, b, labels=[0, 1, 2, 3], zero_division=0, **k)[:3]
    return out


LABEL_METRICS = label_metrics()


def repeated(w, *arrays):
    return [np.repeat(a, w, axis=0) for a in arrays]


@settings(600)
@given(classification(), st.sampled_from(sorted(LABEL_METRICS)))
def label_metric_weights_equal_repetition(data, name):
    y_true, y_pred, w, _ = data
    fn = LABEL_METRICS[name]
    rt, rp = repeated(w, y_true, y_pred)
    try:
        exp = fn(rt, rp)
    except ValueError:
        assume(False)
    got = fn(y_true, y_pred, sample_weight=w)
    close(f"{name} weights={w.tolist()} y_true={y_true.tolist()} y_pred={y_pred.tolist()}", got, exp)


@settings(400)
@given(classification(), st.randoms(use_true_random=False), st.sampled_from(sorted(LABEL_METRICS)))
def label_metric_permutation_invariant(data, rnd, name):
    y_true, y_pred, w, _ = data
    perm = list(range(len(y_true)))
    rnd.shuffle(perm)
    fn = LABEL_METRICS[name]
    try:
        exp = fn(y_true, y_pred, sample_weight=w)
    except ValueError:
        assume(False)
    close(f"{name} permuted", fn(y_true[perm], y_pred[perm], sample_weight=w[perm]), exp)


SCORE_METRICS = {
    "roc_auc": lambda t, s, **k: metrics.roc_auc_score(t, s, **k),
    "roc_auc_maxfpr": lambda t, s, **k: metrics.roc_auc_score(t, s, max_fpr=0.5, **k),
    "average_precision": lambda t, s, **k: metrics.average_precision_score(t, s, **k),
    "log_loss": lambda t, s, **k: metrics.log_loss(t, np.clip(s, 0.05, 0.95), labels=[0, 1], **k),
    "brier": lambda t, s, **k: metrics.brier_score_loss(t, s, **k),
    "hinge": lambda t, s, **k: metrics.hinge_loss(2 * t - 1, 2 * s - 1, **k),
    "roc_curve": lambda t, s, **k: metrics.roc_curve(t, s, drop_intermediate=False, **k),
    "pr_curve": lambda t, s, **k: metrics.precision_recall_curve(t, s, drop_intermediate=False, **k),
    "det_curve": lambda t, s, **k: metrics.det_curve(t, s, **k),
    "auc_of_roc": lambda t, s, **k: metrics.auc(*metrics.roc_curve(t, s, **k)[:2]),
    "d2_log_loss": lambda t, s, **k: metrics.d2_log_loss_score(t, np.clip(s, 0.05, 0.95), labels=[0, 1], **k),
    "lr+": lambda t, s, **k: metrics.class_likelihood_ratios(t, (s > 0.5).astype(int), **k),
}
if hasattr(metrics, "d2_brier_score"):
    SCORE_METRICS["d2_brier"] = lambda t, s, **k: metrics.d2_brier_score(t, s, **k)
if hasattr(metrics, "confusion_matrix_at_thresholds"):
    SCORE_METRICS["cm_at_thresholds"] = lambda t, s, **k: metrics.confusion_matrix_at_thresholds(t, s, **k)


@settings(600)
@given(classification(n_classes=2, proba=True), st.sampled_from(sorted(SCORE_METRICS)))
def score_metric_weights_equal_repetition(data, name):
    y_true, _, w, s = data
    fn = SCORE_METRICS[name]
    rt, rs = repeated(w, y_true, s)
    assume(min(len(rt), len(y_true)) >= 2 or not name.startswith("d2"))  # documented NaN below two samples
    try:
        exp = fn(rt, rs)
    except ValueError:
        assume(False)
    got = fn(y_true, s, sample_weight=w)
    close(f"{name} weights={w.tolist()} y_true={y_true.tolist()} score={s.tolist()}", got, exp)


@st.composite
def regression(draw, positive=False):
    n = draw(st.integers(1, 10))
    lo = 0.5 if positive else -10
    vals = st.sampled_from([lo, lo + 1, 2.0, 3.0, 5.5, 8.0] if positive else [-10, -1.5, 0.0, 0.5, 2.0, 3.0, 7.0])
    y_true = np.array(draw(st.lists(vals, min_size=n, max_size=n)), dtype=float)
    y_pred = np.array(draw(st.lists(vals, min_size=n, max_size=n)), dtype=float)
    w = np.array(draw(st.lists(st.integers(0, 3), min_size=n, max_size=n)))
    assume(w.sum() > 0)
    return y_true, y_pred, w


REG = {
    "mae": metrics.mean_absolute_error, "mse": metrics.mean_squared_error,
    "rmse": metrics.root_mean_squared_error, "mape": metrics.mean_absolute_percentage_error,
    "medae": metrics.median_absolute_error, "r2": metrics.r2_score,
    "r2_unforced": lambda a, b, **k: metrics.r2_score(a, b, force_finite=False, **k),
    "explained_variance": metrics.explained_variance_score,
    "explained_variance_unforced": lambda a, b, **k: metrics.explained_variance_score(a, b, force_finite=False, **k),
    "pinball_0.3": lambda a, b, **k: metrics.mean_pinball_loss(a, b, alpha=0.3, **k),
    "d2_pinball_0.5": lambda a, b, **k: metrics.d2_pinball_score(a, b, alpha=0.5, **k),
    "d2_pinball_0.2": lambda a, b, **k: metrics.d2_pinball_score(a, b, alpha=0.2, **k),
    "d2_absolute": metrics.d2_absolute_error_score,
}
REG_POS = {
    "msle": metrics.mean_squared_log_error, "rmsle": metrics.root_mean_squared_log_error,
    "poisson": metrics.mean_poisson_deviance, "gamma": metrics.mean_gamma_deviance,
    "tweedie_1.5": lambda a, b, **k: metrics.mean_tweedie_deviance(a, b, power=1.5, **k),
    "d2_tweedie_1.5": lambda a, b, **k: metrics.d2_tweedie_score(a, b, power=1.5, **k),
}


@settings(600)
@given(st.data(), st.sampled_from(sorted(REG) + sorted(REG_POS)))
def regression_weights_equal_repetition(data, name):
    y_true, y_pred, w = data.draw(regression(positive=name in REG_POS))
    fn = {**REG, **REG_POS}[name]
    rt, rp = repeated(w, y_true, y_pred)
    # Documented: these scores are NaN for fewer than two samples, which repetition can create.
    assume(min(len(rt), len(y_true)) >= 2 or not name.startswith(("r2", "d2", "explained")))
    try:
        exp = fn(rt, rp)
    except ValueError:
        assume(False)
    got = fn(y_true, y_pred, sample_weight=w)
    close(f"{name} weights={w.tolist()} y_true={y_true.tolist()} y_pred={y_pred.tolist()}", got, exp, rtol=1e-7)


@settings(400)
@given(st.data(), st.sampled_from(["medae", "d2_pinball_0.5", "d2_absolute", "pinball_0.3"]))
def regression_multioutput_matches_columns(data, name):
    a1, p1, w = data.draw(regression())
    n = len(a1)
    assume(n >= 2)  # single-sample NaN shape recorded separately (sklearn-single-sample-raw-values)
    a2 = np.array(data.draw(st.lists(st.sampled_from([-1.0, 0.0, 2.0, 4.5]), min_size=n, max_size=n)))
    p2 = np.array(data.draw(st.lists(st.sampled_from([-1.0, 0.0, 2.0, 4.5]), min_size=n, max_size=n)))
    fn = REG[name]
    Y, P = np.c_[a1, a2], np.c_[p1, p2]
    got = fn(Y, P, sample_weight=w, multioutput="raw_values")
    exp = [fn(a1, p1, sample_weight=w), fn(a2, p2, sample_weight=w)]
    close(f"{name} multioutput raw_values", got, np.array(exp))


def _comb2(x):
    x = np.asarray(x, dtype=float)
    return x * (x - 1) / 2


def ari_reference(a, b):
    table = metrics.cluster.contingency_matrix(a, b)
    n = table.sum()
    sum_ij = _comb2(table).sum()
    sa, sb = _comb2(table.sum(1)).sum(), _comb2(table.sum(0)).sum()
    expected = sa * sb / _comb2(n) if n > 1 else 0.0
    maximum = (sa + sb) / 2
    if maximum == expected:
        return 1.0  # sklearn documents 1.0 for these perfect/degenerate cases
    return (sum_ij - expected) / (maximum - expected)


def rand_reference(a, b):
    n = len(a)
    if n < 2:
        return 1.0
    agree = sum((a[i] == a[j]) == (b[i] == b[j]) for i in range(n) for j in range(i + 1, n))
    return agree / (n * (n - 1) / 2)


def fmi_reference(a, b):
    n = len(a)
    tp = sum(a[i] == a[j] and b[i] == b[j] for i in range(n) for j in range(i + 1, n))
    pa = sum(a[i] == a[j] for i in range(n) for j in range(i + 1, n))
    pb = sum(b[i] == b[j] for i in range(n) for j in range(i + 1, n))
    return tp / np.sqrt(pa * pb) if pa and pb else 0.0


@settings(500)
@given(st.lists(st.integers(0, 3), min_size=1, max_size=12), st.data(), st.permutations([7, -1, 100, 3]))
def clustering_metrics_match_definitions(a, data, rename):
    b = data.draw(st.lists(st.integers(0, 3), min_size=len(a), max_size=len(a)))
    a, b = np.array(a), np.array(b)
    ra = np.array(rename)[a]
    checks = [("adjusted_rand", metrics.adjusted_rand_score(a, b), ari_reference(a, b)),
              ("rand", metrics.rand_score(a, b), rand_reference(a, b)),
              ("fowlkes_mallows", metrics.fowlkes_mallows_score(a, b), fmi_reference(a, b))]
    for fn in (metrics.adjusted_rand_score, metrics.rand_score, metrics.fowlkes_mallows_score,
               metrics.adjusted_mutual_info_score, metrics.normalized_mutual_info_score, metrics.mutual_info_score,
               metrics.homogeneity_score, metrics.completeness_score, metrics.v_measure_score):
        checks.append((fn.__name__ + " renamed", fn(ra, b), fn(a, b)))
    for fn in (metrics.adjusted_rand_score, metrics.rand_score, metrics.fowlkes_mallows_score,
               metrics.adjusted_mutual_info_score, metrics.normalized_mutual_info_score, metrics.mutual_info_score,
               metrics.v_measure_score):
        checks.append((fn.__name__ + " symmetric", fn(b, a), fn(a, b)))
    hom, com, v = metrics.homogeneity_completeness_v_measure(a, b)
    checks.append(("homogeneity==completeness swapped", metrics.completeness_score(b, a), hom))
    for name, got, exp in checks:
        close(f"{name} a={a.tolist()} b={b.tolist()}", got, exp, rtol=1e-9, atol=1e-12)


@st.composite
def sparse_matrix(draw):
    r, c = draw(st.integers(1, 6)), draw(st.integers(1, 4))
    vals = draw(st.lists(st.sampled_from([0.0, 0.0, 0.0, 1.0, -2.0, 3.5, 10.0]), min_size=r * c, max_size=r * c))
    return np.array(vals).reshape(r, c)


TRANSFORMERS = {
    "StandardScaler(with_mean=False)": lambda: preprocessing.StandardScaler(with_mean=False),
    "MaxAbsScaler": preprocessing.MaxAbsScaler,
    "Normalizer(l1)": lambda: preprocessing.Normalizer("l1"),
    "Normalizer(l2)": lambda: preprocessing.Normalizer("l2"),
    "Normalizer(max)": lambda: preprocessing.Normalizer("max"),
    "Binarizer(0.5)": lambda: preprocessing.Binarizer(threshold=0.5),
    "PolynomialFeatures(2)": lambda: preprocessing.PolynomialFeatures(2),
    "PolynomialFeatures(3,interaction)": lambda: preprocessing.PolynomialFeatures(3, interaction_only=True),
    "PolynomialFeatures(2,no bias)": lambda: preprocessing.PolynomialFeatures(2, include_bias=False),
    "SplineTransformer": lambda: preprocessing.SplineTransformer(n_knots=3, degree=2),
    "RobustScaler(with_centering=False)": lambda: preprocessing.RobustScaler(with_centering=False),
    "QuantileTransformer": lambda: preprocessing.QuantileTransformer(n_quantiles=5),
}


@settings(400)
@given(sparse_matrix(), st.sampled_from(sorted(TRANSFORMERS)), st.sampled_from(["csr", "csc"]), st.booleans())
def transformer_sparse_equals_dense(X, name, fmt, weighted):
    make = TRANSFORMERS[name]
    S = getattr(sparse, fmt + "_array")(X)
    try:
        dense_out = make().fit_transform(X)
    except (ValueError, TypeError):
        assume(False)
    try:
        sparse_out = make().fit_transform(S)
    except (TypeError, ValueError):
        assume(False)  # the transformer does not accept sparse input (documented per estimator)
    sparse_out = sparse_out.toarray() if hasattr(sparse_out, "toarray") else sparse_out
    close(f"{name} on {fmt} X={X.tolist()}", sparse_out, dense_out, rtol=1e-9, atol=1e-12)
    if weighted and name.startswith(("StandardScaler", "MaxAbs")):
        w = np.arange(1, X.shape[0] + 1)
        try:
            dw = make().fit(X, sample_weight=w).transform(X)
        except TypeError:
            return
        sw = make().fit(S, sample_weight=w).transform(S)
        rw = make().fit(np.repeat(X, w, axis=0)).transform(X)
        close(f"{name} sparse weights", sw.toarray(), dw, rtol=1e-9, atol=1e-12)
        close(f"{name} weights=repetition", dw, rw, rtol=1e-9, atol=1e-12)


@settings(300)
@given(sparse_matrix(), st.sampled_from(["mean", "median", "most_frequent", "constant"]), st.booleans())
def imputer_weights_and_sparse(X, strategy, as_sparse):
    from sklearn.impute import SimpleImputer
    X = X.copy()
    X[X == -2.0] = np.nan
    assume(not np.isnan(X).all(axis=0).any())
    if strategy == "constant" and as_sparse:
        assume(not ((X == 0).all(axis=0) | ((X == 0) | np.isnan(X)).all(axis=0) & (X == 0).any(axis=0)).any())
    Xs = sparse.csc_array(X) if as_sparse else X
    try:
        got = SimpleImputer(strategy=strategy, fill_value=9.0).fit(Xs).statistics_
    except ValueError:
        assume(False)
    ref = []
    for j in range(X.shape[1]):
        col = X[:, j]
        col = col[~np.isnan(col)]
        if strategy == "mean":
            ref.append(col.mean())
        elif strategy == "median":
            ref.append(np.median(col))
        elif strategy == "most_frequent":
            vals, counts = np.unique(col, return_counts=True)
            ref.append(vals[counts == counts.max()].min())  # documented: smallest among ties
        else:
            ref.append(9.0)
    close(f"SimpleImputer({strategy}) sparse={as_sparse} X={X.tolist()}", got, np.array(ref))


def properties():
    for f in (label_metric_weights_equal_repetition, label_metric_permutation_invariant,
              score_metric_weights_equal_repetition, regression_weights_equal_repetition,
              regression_multioutput_matches_columns, clustering_metrics_match_definitions,
              transformer_sparse_equals_dense, imputer_weights_and_sparse):
        yield f.__name__, f
