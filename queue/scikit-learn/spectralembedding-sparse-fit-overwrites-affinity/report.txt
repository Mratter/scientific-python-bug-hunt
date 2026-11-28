Notes for the owner (not issue text)

scikit-learn asks people not to paste AI-generated text into issues, PRs or comments.
Write the issue in your own words from these facts.

WHAT HAPPENS

SpectralEmbedding(affinity="nearest_neighbors") (the default) does not support sparse
input and, as documented by a warning, falls back to the rbf affinity. It does this by
assigning self.affinity = "rbf" inside fit. The hyperparameter is changed permanently:

- get_params()["affinity"] is "rbf" after one sparse fit;
- a later fit on dense data uses rbf instead of nearest neighbours, so the same
  estimator object gives a different embedding than a fresh one;
- clone() and GridSearchCV copies of it carry "rbf".

THE SENTENCE IT CONTRADICTS

scikit-learn's own estimator check, check_estimators_overwrite_params, asserts
"Estimator %s should not change or mutate the parameter %s from %s to %s during fit."
It only runs on dense data, where this path is not taken, so the common tests do not
catch it. The developer guide says the same of __init__ parameters ("the parameters
should not be changed").

EVIDENCE

- repro.py fails on 1.9.1 and the 1.10.dev0 nightly (versions.json);
  sklearn/manifold/_spectral_embedding.py in the nightly is identical to main at 8fb0da7.
- Found by scripts/cases_sklearn_sparse.py (sparse against dense; the affinity_matrix_
  attribute differed), then reduced by hand.
- 5 issue queries and 1 commit query (dedup.json): nothing on the parameter overwrite.
  The only recent commit is #34965 (large sparse indices), unrelated.

PATCH

fix.patch drops the assignment and lets the rbf branch also handle the sparse
nearest-neighbours fallback (two changed lines), plus a regression test over the CSR
containers: the parameter is unchanged after a sparse fit and a dense refit matches a
fresh dense fit. Without the code change the test fails for both containers; with it,
the spectral embedding and spectral clustering tests pass (78 passed, 19 skipped) and the
SpectralEmbedding common tests pass (41 passed). Run on a copy of the nightly with the
patched files dropped in (patch-tests.txt).

CONFIDENCE

High that it is a real, unreported bug. Impact is low to moderate: it needs one sparse
fit followed by reuse of the same object, but then results change silently.
