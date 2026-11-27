"""Property, differential and metamorphic engines. Imported inside a target interpreter.

Only the standard library, NumPy and Hypothesis are used here, so the module works in every
per-library environment. Queue repro scripts never import this module.
"""
from contextlib import contextmanager
import io
import os
from pathlib import Path
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- comparison helpers

def same(actual, expected, *, exact=True, rtol=0.0, atol=0.0, check_dtype=True, what=""):
    """Differential comparison: shape, dtype (optional) and values, NaN equal to NaN."""
    a, e = np.asarray(actual), np.asarray(expected)
    label = f"{what}: " if what else ""
    assert a.shape == e.shape, f"{label}shape {a.shape} != {e.shape}"
    if check_dtype:
        assert a.dtype == e.dtype, f"{label}dtype {a.dtype} != {e.dtype}"
    if exact or a.dtype.kind not in "fc":
        np.testing.assert_array_equal(a, e, err_msg=label, strict=False)
    else:
        np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, equal_nan=True, err_msg=label)


def tree_same(actual, expected, path="obs"):
    """Exact structural equality for nested dict/tuple/list/array observations."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), f"{path}: keys differ"
        for key in expected:
            tree_same(actual[key], expected[key], f"{path}[{key!r}]")
    elif isinstance(expected, (tuple, list)) and not isinstance(expected, np.ndarray):
        assert len(actual) == len(expected), f"{path}: length {len(actual)} != {len(expected)}"
        for i, (a, e) in enumerate(zip(actual, expected)):
            tree_same(a, e, f"{path}[{i}]")
    else:
        same(actual, expected, check_dtype=False, what=path)


# ---------------------------------------------------------------- property engine

def settings(max_examples=150, shrink=True):
    """Deterministic Hypothesis settings: derandomized (so reruns repeat exactly), no deadline.

    shrink=False drops the shrink phase for properties whose every example is expensive
    (model export) and whose inputs are already tiny.
    """
    from hypothesis import HealthCheck, Phase, settings as hsettings

    phases = list(Phase) if shrink else [ph for ph in Phase if ph not in (Phase.shrink, Phase.explain)]
    return hsettings(max_examples=int(os.environ.get("BH_EXAMPLES", max_examples)), deadline=None, phases=phases,
                     derandomize=True, database=None, report_multiple_bugs=False, print_blob=False,
                     suppress_health_check=list(HealthCheck))


class Skip(Exception):
    """Raised by a property when its subject cannot run at all (for example an op that does not export)."""


def run_hypothesis(test):
    """Run a @given test. Hypothesis shrinks the failure; capture the minimal example as text."""
    from hypothesis.reporting import with_reporter

    lines = []
    with with_reporter(lines.append):
        try:
            test()
        except BaseException as exc:  # noqa: BLE001 - every failure is a result
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if isinstance(exc, Skip):
                return dict(passed=True, skipped=str(exc)[:200])
            notes = [n for n in getattr(exc, "__notes__", []) if n.strip()]
            return dict(passed=False, error=[type(exc).__name__, first_line(exc)],
                        site=site(exc), minimal=(notes + [l for l in lines if l.strip()])[-12:])
    return dict(passed=True)


def first_line(exc):
    text = str(exc)
    return text.splitlines()[0][:300] if text else ""


def site(exc):
    """Innermost frame outside the harness and Hypothesis: identifies the failure kind."""
    frames = traceback.extract_tb(exc.__traceback__)
    if frames and "site-packages" in frames[-1].filename and "hypothesis" in frames[-1].filename:
        return f"HYPOTHESIS-INTERNAL {Path(frames[-1].filename).name}:{frames[-1].lineno}"
    keep = [f for f in frames if "hypothesis" not in f.filename and not f.filename.endswith("harness.py")]
    f = (keep or frames)[-1]
    return f"{Path(f.filename).name}:{f.lineno}"


# ---------------------------------------------------------------- generic minimiser

def minimise(fails, value, budget=2000):
    """Greedy delta-debugging for JSON-like values and NumPy arrays found outside Hypothesis.

    `fails(candidate)` must return True while the candidate still shows the same failure.
    Tries, in order: dropping list/dict elements, shrinking array shapes, simplifying scalars
    toward 0/1, until no single step keeps the failure or the budget is spent.
    """
    assert fails(value), "the starting value must fail"
    steps = 0
    changed = True
    while changed and steps < budget:
        changed = False
        for candidate in _simpler(value):
            steps += 1
            try:
                ok = fails(candidate)
            except Exception:  # a different error is not the same failure
                ok = False
            if ok:
                value, changed = candidate, True
                break
    return value


def _simpler(v):
    if isinstance(v, np.ndarray):
        for axis, n in enumerate(v.shape):
            if n > 1:
                yield np.take(v, range(n // 2), axis=axis)
                yield np.take(v, range(1, n), axis=axis)
                yield np.take(v, range(n - 1), axis=axis)
        if v.size and v.dtype.kind in "biuf":
            for i in range(v.size):
                flat = v.reshape(-1)
                if flat[i] != 0:
                    w = flat.copy()
                    w[i] = 0
                    yield w.reshape(v.shape)
    elif isinstance(v, list):
        for i in range(len(v)):
            yield v[:i] + v[i + 1:]
        for i, item in enumerate(v):
            for s in _simpler(item):
                yield v[:i] + [s] + v[i + 1:]
    elif isinstance(v, tuple):
        for i, item in enumerate(v):
            for s in _simpler(item):
                yield v[:i] + (s,) + v[i + 1:]
    elif isinstance(v, dict):
        for k in v:
            yield {key: val for key, val in v.items() if key != k}
        for k in v:
            for s in _simpler(v[k]):
                yield {**v, k: s}
    elif isinstance(v, bool):
        if v:
            yield False
    elif isinstance(v, int):
        for s in (0, 1, v // 2, v - 1 if v > 0 else v + 1):
            if abs(s) < abs(v) or (s == 0 and v != 0):
                yield s
    elif isinstance(v, float):
        for s in (0.0, 1.0, float(int(v)), v / 2):
            if s != v and abs(s) <= abs(v):
                yield s


@contextmanager
def quiet():
    """Silence library warnings and prints during bulk generation."""
    import contextlib
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(io.StringIO()):
            yield
