Notes for the owner (not issue text)

scikit-learn asks people not to paste AI-generated text into issues, PRs or comments, so
these are facts to write the issue from in your own words. The bug form wants a
standalone reproducer, expected and actual results, and sklearn.show_versions().

WHAT HAPPENS

SimpleImputer(strategy="constant") with the default keep_empty_features=False drops,
for sparse input only, every feature whose stored entries are all missing. A feature with
no stored entries at all (all implicit zeros), or whose only stored entries are NaN while
the rest of the column is implicit zeros, counts as "all missing" and is removed from the
output. Its statistics_ entry becomes NaN and transform returns one column fewer.

Dense input with the same values keeps the feature. The output shape therefore depends on
whether the caller passed a dense or a sparse matrix, and a column with no missing values
at all can vanish. There is a "Skipping features without any observed values" warning,
but it names a feature that does have observed values.

With X = [[0, nan], [0, 0], [0, 5]] and fill_value=-1:
- dense: statistics_ = [-1, -1], output [[0, -1], [0, 0], [0, 5]]
- CSR or CSC (array or matrix): statistics_ = [nan, -1], output [[-1], [0], [5]]

WHAT SHOULD HAPPEN

The keep_empty_features docstring says only "features that consist exclusively of
missing values when fit is called" are dropped. Implicit zeros are values, not missing
values (sparse input with missing_values=0 is rejected outright), so the sparse result
should match the dense one.

CAUSE

SimpleImputer._sparse_fit, constant branch, decides "empty" with
all(missing_mask[:, i].data). That looks only at stored entries, and all([]) is True
for a column with nothing stored. The other strategies in the same function already count
implicit zeros through n_implicit_zeros. The code came in with the 1.8 change that made
the constant strategy drop empty features (PR #32266, merged 2 October 2025).

EVIDENCE

- repro.py fails (exit 1, AssertionError) on 1.9.1 and on the 1.10.dev0 nightly
  (versions.json). The installed nightly's sklearn/impute/_base.py is identical to
  main at 8fb0da7 (checked 27 November 2026).
- Found by scripts/cases_scikit_learn.py::imputer_weights_and_sparse (sparse against
  dense, statistics against a per-column reference).
- 13 issue/PR searches and 3 commit searches, in dedup.json: no report. The nearest
  items are PR #32266 itself and PR #34008 (inverse_transform with all-NaN columns,
  unrelated).

PATCH

fix.patch adds "not n_implicit_zeros[i] and" to the two checks (one per SciPy-version
branch) and a regression test parametrised over CSR containers and dense. With the patch,
sklearn/impute/tests passes (381 passed, 26 skipped) and the SimpleImputer common tests
pass (49 passed); without it, the new test fails for both CSR containers
(patch-tests.txt). The tests ran against a copy of the nightly wheel with the two patched
files dropped in, not a source build. A PR would also need a changelog fragment under
doc/whats_new/upcoming_changes/sklearn.impute/, which takes the PR number.

CONFIDENCE

High that it is a real, unreported bug. Impact is moderate: a pipeline that imputes
sparse data with a constant silently loses columns, and the feature count differs between
dense and sparse runs, which can break a downstream estimator or misalign feature names.

BEFORE FILING

Run repro.py yourself, search the tracker once more for "SimpleImputer sparse constant",
and if you send the patch, disclose AI assistance in the PR description as their guide
asks.
