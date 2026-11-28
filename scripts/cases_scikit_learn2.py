"""Round two, second pass: scikit-learn round trips and incremental equivalence.

- OneHotEncoder / OrdinalEncoder: inverse_transform(transform(X)) gives X back for known
  categories, with missing values, drop, min_frequency and max_categories options (rare
  categories come back as the documented infrequent marker, unknowns as None).
- partial_fit over chunks equals fit on the whole data for scalers (documented).
- KBinsDiscretizer: integer sample_weight equals repeating rows.
- ranking and threshold metrics against direct definitions.
"""
import warnings

from hypothesis import assume, given, note, strategies as st
import numpy as np
from sklearn import metrics, preprocessing

from harness import settings

warnings.filterwarnings("ignore")


def close(name, got, exp, rtol=1e-9, atol=1e-12):
    g, e = np.asarray(got, dtype=float), np.asarray(exp, dtype=float)
    note(f"{name}: got={got!r} expected={exp!r}")
    assert g.shape == e.shape, f"{name}: shape {g.shape} != {e.shape}"
    assert np.allclose(g, e, rtol=rtol, atol=atol, equal_nan=True), name


cats = st.sampled_from(["a", "b", "c", "d"])


@settings(400)
@given(st.lists(st.tuples(cats, st.sampled_from([1.0, 2.0, 3.0, np.nan])), min_size=1, max_size=12),
       st.sampled_from([None, "first", "if_binary"]), st.sampled_from([None, 2]), st.sampled_from([None, 2]),
       st.booleans())
def onehot_roundtrip(rows, drop, min_frequency, max_categories, sparse_output):
    X = np.array(rows, dtype=object)
    X[:, 1] = X[:, 1].astype(float)
    if drop is not None:
        assume(min_frequency is None and max_categories is None)
    enc = preprocessing.OneHotEncoder(drop=drop, min_frequency=min_frequency, max_categories=max_categories,
                                      handle_unknown="infrequent_if_exist" if drop is None else "error",
                                      sparse_output=sparse_output)
    try:
        Z = enc.fit_transform(X)
    except ValueError:
        assume(False)
    back = enc.inverse_transform(Z)
    for j in range(X.shape[1]):
        infrequent = (enc.infrequent_categories_[j] if getattr(enc, "infrequent_categories_", None) is not None
                      else None)
        for i in range(X.shape[0]):
            v, b = X[i, j], back[i, j]
            note(f"column {j} row {i}: X={v!r} back={b!r} infrequent={infrequent!r} categories={enc.categories_[j]!r}")
            if infrequent is not None and any((v == c) or (v != v and c != c) for c in infrequent):
                assert b == "infrequent_sklearn", "infrequent category not mapped to the documented marker"
            elif isinstance(v, float) and v != v:
                assert isinstance(b, float) and b != b, "NaN category did not round-trip"
            else:
                assert b == v, "category did not round-trip"


@settings(400)
@given(st.lists(st.tuples(cats, st.sampled_from([1.0, 2.0, 3.0, np.nan])), min_size=1, max_size=12),
       st.sampled_from([None, 2]), st.sampled_from([None, 2]), st.sampled_from([np.nan, -1]))
def ordinal_roundtrip(rows, min_frequency, max_categories, encoded_missing):
    X = np.array(rows, dtype=object)
    X[:, 1] = X[:, 1].astype(float)
    enc = preprocessing.OrdinalEncoder(min_frequency=min_frequency, max_categories=max_categories,
                                       encoded_missing_value=encoded_missing)
    try:
        Z = enc.fit_transform(X)
    except ValueError:
        assume(False)
    back = enc.inverse_transform(Z)
    for j in range(X.shape[1]):
        infrequent = (enc.infrequent_categories_[j] if getattr(enc, "infrequent_categories_", None) is not None
                      else None)
        for i in range(X.shape[0]):
            v, b = X[i, j], back[i, j]
            note(f"column {j} row {i}: X={v!r} code={Z[i, j]!r} back={b!r} infrequent={infrequent!r}")
            if infrequent is not None and any((v == c) or (v != v and c != c) for c in infrequent):
                assert b == "infrequent_sklearn"
            elif isinstance(v, float) and v != v:
                assert b is None or (isinstance(b, float) and b != b), "NaN did not round-trip"
            else:
                assert b == v, "category did not round-trip"


@settings(300)
@given(st.lists(st.lists(st.sampled_from([-3.0, 0.0, 0.5, 2.0, 7.0, np.nan]), min_size=2, max_size=2),
                min_size=2, max_size=12), st.integers(1, 4), st.booleans(),
       st.sampled_from(["StandardScaler", "MinMaxScaler", "MaxAbsScaler"]))
def partial_fit_equals_fit(rows, chunks, weighted, name):
    X = np.array(rows)
    assume(not np.isnan(X).all(axis=0).any())
    w = np.arange(1, len(X) + 1, dtype=float) if weighted and name == "StandardScaler" else None
    full = getattr(preprocessing, name)().fit(X, sample_weight=w) if w is not None else getattr(preprocessing, name)().fit(X)
    inc = getattr(preprocessing, name)()
    for part in np.array_split(np.arange(len(X)), chunks):
        if len(part) == 0:
            continue
        if w is not None:
            inc.partial_fit(X[part], sample_weight=w[part])
        else:
            inc.partial_fit(X[part])
    for attr in ("mean_", "var_", "scale_", "data_min_", "data_max_", "max_abs_", "n_samples_seen_"):
        if hasattr(full, attr):
            close(f"{name}.{attr} chunks={chunks} weighted={w is not None} X={X.tolist()}",
                  getattr(inc, attr), getattr(full, attr), rtol=1e-9, atol=1e-12)


@settings(300)
@given(st.lists(st.sampled_from([-2.0, 0.0, 1.0, 1.5, 4.0, 9.0]), min_size=3, max_size=12), st.data(),
       st.sampled_from(["uniform", "quantile", "kmeans"]), st.integers(2, 4))
def kbins_weights_equal_repetition(values, data, strategy, n_bins):
    w = np.array(data.draw(st.lists(st.integers(0, 3), min_size=len(values), max_size=len(values))))
    assume(w.sum() >= 2)
    X = np.array(values).reshape(-1, 1)
    kw = dict(n_bins=n_bins, encode="ordinal", strategy=strategy)
    if strategy == "quantile":
        kw["quantile_method"] = "averaged_inverted_cdf"
    assume(strategy != "kmeans")  # k-means initialisation makes weights and repetition differ legitimately
    try:
        a = preprocessing.KBinsDiscretizer(**kw).fit(X, sample_weight=w)
        b = preprocessing.KBinsDiscretizer(**kw).fit(np.repeat(X, w, axis=0))
    except (ValueError, TypeError):
        assume(False)
    close(f"KBins({strategy}, {n_bins}) edges, weights={w.tolist()} X={values}", a.bin_edges_[0], b.bin_edges_[0])


@settings(300)
@given(st.lists(st.lists(st.sampled_from([0.0, 0.1, 0.4, 0.5, 0.9]), min_size=3, max_size=3), min_size=1, max_size=8),
       st.data(), st.integers(1, 3))
def top_k_accuracy_matches_definition(scores, data, k):
    S = np.array(scores)
    y = np.array(data.draw(st.lists(st.integers(0, 2), min_size=len(S), max_size=len(S))))
    assume(len(set(y.tolist())) >= 1)
    try:
        got = metrics.top_k_accuracy_score(y, S, k=k, labels=[0, 1, 2])
    except ValueError:
        assume(False)
    # Documented tie handling: ties among scores may be resolved in favour of the true label?
    # No: sklearn ranks with argsort (stable), so a tie at the k-th position is not "correct".
    order = np.argsort(S, axis=1, kind="mergesort")[:, ::-1][:, :k]
    exp_strict = np.mean([y[i] in order[i] for i in range(len(y))])
    # Count a hit if the true label's score is strictly greater than the (k+1)-th largest.
    note(f"top_k(k={k}) y={y.tolist()} S={S.tolist()} -> {got}; argsort definition {exp_strict}")
    if not any(len(set(row)) < len(row) for row in S.tolist()):
        assert np.isclose(got, exp_strict)


def dcg_reference(rel, score, k=None, ignore_ties=False):
    # Tie-averaged DCG (sklearn default): average the gains of tied scores.
    order = np.argsort(-score, kind="stable")
    discounts = 1 / np.log2(np.arange(len(rel)) + 2)
    if k is not None:
        discounts[k:] = 0
    if ignore_ties:
        return float(np.sum(rel[order] * discounts))
    total, pos = 0.0, 0
    sorted_scores = score[order]
    while pos < len(rel):
        end = pos
        while end + 1 < len(rel) and sorted_scores[end + 1] == sorted_scores[pos]:
            end += 1
        group = order[pos:end + 1]
        total += rel[group].mean() * discounts[pos:end + 1].sum()
        pos = end + 1
    return total


@settings(300)
@given(st.integers(2, 6), st.data(), st.one_of(st.none(), st.integers(1, 6)), st.booleans())
def dcg_ndcg_match_definition(n, data, k, ignore_ties):
    rel = np.array(data.draw(st.lists(st.sampled_from([0.0, 1.0, 2.0, 3.0]), min_size=n, max_size=n)))
    score = np.array(data.draw(st.lists(st.sampled_from([0.0, 0.2, 0.5, 0.9]), min_size=n, max_size=n)))
    got = metrics.dcg_score([rel], [score], k=k, ignore_ties=ignore_ties)
    exp = dcg_reference(rel, score, k, ignore_ties)
    close(f"dcg k={k} ties={ignore_ties} rel={rel.tolist()} score={score.tolist()}", got, exp)
    ideal = dcg_reference(rel, rel, k, True)
    if ideal > 0:
        close("ndcg", metrics.ndcg_score([rel], [score], k=k, ignore_ties=ignore_ties), exp / ideal)


def properties():
    for f in (onehot_roundtrip, ordinal_roundtrip, partial_fit_equals_fit, kbins_weights_equal_repetition,
              top_k_accuracy_matches_definition, dcg_ndcg_match_definition):
        yield f.__name__, f
