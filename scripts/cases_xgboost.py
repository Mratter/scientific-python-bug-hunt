"""XGBoost metamorphic and round-trip properties on small datasets (CPU, one thread)."""
import os
import pickle
import tempfile
import warnings

from hypothesis import assume, given, note, strategies as st
import numpy as np
import xgboost as xgb

from harness import ROOT, settings

warnings.filterwarnings("ignore")

OBJECTIVES = ["reg:squarederror", "binary:logistic", "reg:absoluteerror", "reg:pseudohubererror", "count:poisson",
              "multi:softprob", "reg:quantileerror", "binary:hinge", "reg:tweedie", "survival:cox", "rank:pairwise"]
METHODS = ["hist", "exact", "approx"]


@st.composite
def problems(draw, objectives=OBJECTIVES, methods=METHODS):
    n = draw(st.integers(4, 30))
    d = draw(st.integers(1, 4))
    seed = draw(st.integers(0, 10_000))
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).round(draw(st.sampled_from([0, 1, 3])))
    if draw(st.booleans()):
        X[rng.random(X.shape) < 0.2] = np.nan
    objective = draw(st.sampled_from(objectives))
    if objective.startswith("binary"):
        y = (rng.random(n) < 0.5).astype(float)
    elif objective == "multi:softprob":
        y = rng.integers(0, 3, n).astype(float)
    elif objective in ("count:poisson", "reg:tweedie"):
        y = rng.poisson(2, n).astype(float)
    elif objective == "survival:cox":
        y = rng.exponential(1, n) * np.where(rng.random(n) < 0.7, 1, -1)
    elif objective.startswith("rank"):
        y = rng.integers(0, 3, n).astype(float)
    else:
        y = rng.normal(size=n)
    params = dict(objective=objective, tree_method=draw(st.sampled_from(methods)), nthread=1, seed=0,
                  max_depth=draw(st.integers(1, 4)), eta=draw(st.sampled_from([0.3, 1.0])),
                  min_child_weight=draw(st.sampled_from([0, 1])), max_bin=draw(st.sampled_from([4, 256])))
    if objective == "multi:softprob":
        params["num_class"] = 3
    if objective == "reg:quantileerror":
        params["quantile_alpha"] = draw(st.sampled_from([0.1, 0.5, 0.9]))
    if objective.startswith("rank"):
        params["tree_method"] = "hist"
    rounds = draw(st.integers(1, 6))
    return X, y, params, rounds


def dmatrix(X, y, params, **kw):
    dm = xgb.DMatrix(X, label=y, **kw)
    if params["objective"].startswith("rank"):
        dm.set_group([len(y)])
    return dm


def train(X, y, params, rounds, **kw):
    try:
        return xgb.train(params, dmatrix(X, y, params, **kw), rounds)
    except xgb.core.XGBoostError as exc:
        note(f"training rejected: {exc}")
        assume(False)


def bitwise(a, b, what):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, f"{what}: shape {a.shape} != {b.shape}"
    assert np.array_equal(a, b, equal_nan=True), f"{what}: max abs diff {np.nanmax(np.abs(a - b))}"


@settings(150)
@given(problems())
def save_load_roundtrips_are_exact(problem):
    X, y, params, rounds = problem
    bst = train(X, y, params, rounds)
    dm = xgb.DMatrix(X)
    ref = bst.predict(dm)
    with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as d:
        for ext in ("json", "ubj"):
            path = os.path.join(d, f"m.{ext}")
            bst.save_model(path)
            loaded = xgb.Booster(model_file=path)
            bitwise(loaded.predict(dm), ref, f"{ext} round trip")
            bitwise(loaded.predict(dm, output_margin=True), bst.predict(dm, output_margin=True), f"{ext} margin")
    for fmt in ("json", "ubj"):
        bitwise(xgb.Booster(model_file=bst.save_raw(fmt)).predict(dm), ref, f"save_raw {fmt}")
    bitwise(pickle.loads(pickle.dumps(bst)).predict(dm), ref, "pickle")
    clone = xgb.Booster()
    clone.load_config(bst.save_config())
    bitwise(bst.copy().predict(dm), ref, "copy")


@settings(150)
@given(problems())
def prediction_paths_agree(problem):
    X, y, params, rounds = problem
    bst = train(X, y, params, rounds)
    ref = bst.predict(xgb.DMatrix(X))
    bitwise(bst.inplace_predict(X), ref, "inplace_predict vs predict")
    bitwise(bst.predict(xgb.DMatrix(X.astype(np.float32))), ref, "float32 input")
    rows = [bst.predict(xgb.DMatrix(X[i:i + 1])) for i in range(len(X))]
    bitwise(np.concatenate(rows), ref, "row by row vs batch")
    perm = np.random.default_rng(1).permutation(len(X))
    bitwise(bst.predict(xgb.DMatrix(X[perm])), ref[perm], "row permutation")
    bitwise(bst.predict(xgb.DMatrix(np.asfortranarray(X))), ref, "Fortran-order input")
    bitwise(bst.inplace_predict(X[::-1].copy())[::-1], ref, "reversed rows inplace")
    leaves = bst.predict(xgb.DMatrix(X), pred_leaf=True)
    assert leaves.shape[0] == len(X)


@settings(120)
@given(problems(objectives=["reg:squarederror", "binary:logistic", "multi:softprob", "count:poisson"]))
def shap_contributions_are_additive(problem):
    X, y, params, rounds = problem
    bst = train(X, y, params, rounds)
    dm = xgb.DMatrix(X)
    margin = bst.predict(dm, output_margin=True)
    contribs = bst.predict(dm, pred_contribs=True)
    np.testing.assert_allclose(contribs.sum(-1), margin, rtol=1e-5, atol=1e-5, err_msg="sum of SHAP contributions != margin")
    approx = bst.predict(dm, pred_contribs=True, approx_contribs=True)
    np.testing.assert_allclose(approx.sum(-1), margin, rtol=1e-5, atol=1e-5, err_msg="approx contributions not additive")
    inter = bst.predict(dm, pred_interactions=True)
    np.testing.assert_allclose(inter.sum(-1), contribs, rtol=1e-4, atol=1e-4, err_msg="interactions do not sum to contributions")


@settings(120)
@given(problems(), st.sampled_from([-999.0, 0.0, 1e30]))
def missing_value_encodings_agree(problem, sentinel):
    X, y, params, rounds = problem
    assume(np.isnan(X).any() and not (X == sentinel).any())
    a = train(X, y, params, rounds)
    Xs = np.where(np.isnan(X), sentinel, X)
    b = train(Xs, y, params, rounds, missing=sentinel)
    bitwise(b.predict(xgb.DMatrix(Xs, missing=sentinel)), a.predict(xgb.DMatrix(X)), f"missing={sentinel} vs NaN")
    bitwise(a.inplace_predict(Xs, missing=sentinel), a.predict(xgb.DMatrix(X)), "inplace_predict missing")


@settings(100)
@given(problems(objectives=["reg:squarederror", "binary:logistic", "count:poisson"], methods=["exact"]),
       st.integers(2, 3))
def integer_weight_equals_duplication(problem, k):
    """With the exact method, weight k on a row equals k copies of it (gradient sums are identical)."""
    X, y, params, rounds = problem
    assume(not np.isnan(X).any())
    w = np.ones(len(y))
    w[0] = k
    a = train(X, y, params, rounds, weight=w)
    Xd, yd = np.vstack([X] + [X[:1]] * (k - 1)), np.concatenate([y] + [y[:1]] * (k - 1))
    b = train(Xd, yd, params, rounds)
    np.testing.assert_allclose(a.predict(xgb.DMatrix(X)), b.predict(xgb.DMatrix(X)), rtol=2e-5, atol=2e-6,
                               err_msg="weight k != k duplicates")


@settings(120)
@given(problems())
def slicing_matches_iteration_range(problem):
    X, y, params, rounds = problem
    assume(rounds >= 2)
    bst = train(X, y, params, rounds)
    dm = xgb.DMatrix(X)
    for k in range(1, rounds):
        bitwise(bst[:k].predict(dm), bst.predict(dm, iteration_range=(0, k)), f"bst[:{k}] vs iteration_range")
        bitwise(bst[k:].predict(dm, output_margin=True) + 0, bst[k:].predict(dm, output_margin=True), "self")
    assert bst.num_boosted_rounds() == rounds


@settings(80)
@given(problems())
def training_is_deterministic(problem):
    X, y, params, rounds = problem
    a = train(X, y, params, rounds)
    b = train(X, y, params, rounds)
    assert a.save_raw("json") == b.save_raw("json"), "two identical single-threaded trainings differ"


def properties():
    for f in (save_load_roundtrips_are_exact, prediction_paths_agree, shap_contributions_are_additive,
              missing_value_encodings_agree, integer_weight_equals_duplication, slicing_matches_iteration_range,
              training_is_deterministic):
        yield f.__name__, f
