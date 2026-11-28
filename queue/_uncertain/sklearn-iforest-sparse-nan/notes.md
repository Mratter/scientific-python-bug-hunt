UNCERTAIN: IsolationForest silently accepts NaN in sparse input and scores differently from dense

What happens: IsolationForest.fit validates X with ensure_all_finite=False, so NaN in a
CSC/CSR matrix is accepted. The ExtraTreeRegressor trees it builds are fitted without
input checks; for dense X they use the trees' missing-value support, for sparse X they do
not (the sparse splitter has none). The same data gives different decision_function
values dense and sparse (repro.py: e.g. row 3: -0.0335 dense, 0.0539 sparse on the
nightly). Without NaN, dense and sparse agree exactly. A plain ExtraTreeRegressor given the
same sparse NaN input raises "Input X contains NaN".

The sentence it contradicts: doc/modules/tree.rst, "DecisionTreeClassifier,
DecisionTreeRegressor and ExtraTreeClassifier, and ExtraTreeRegressor have built-in
support for missing values except for sparse inputs." IsolationForest's own docstring
says nothing about NaN; its estimator tag allow_nan is True.

Reproduces on 1.9.1 and the 1.10.dev0 nightly (versions.json). 5 issue and 2 commit
searches (dedup.json): nothing.

What is missing before it can be queued:
1. No sentence in IsolationForest's own documentation promises NaN handling, so the
   expected behaviour (raise for sparse NaN, as the trees do, or handle it like dense) is a
   maintainer's choice; the bug is that it does neither and says nothing.
2. Not reduced to which split decision goes wrong; the scores differ but are not
   shown to be "wrong" against an independent reference.

Found by scripts/cases_sklearn_sparse.py (matrix "nan_only_col").
