Notes for the owner (not issue text)

scikit-learn asks people not to paste AI-generated text into issues, PRs or comments.
Write the issue in your own words from these facts.

WHAT HAPPENS

TfidfTransformer.fit counts an explicitly stored zero in a sparse matrix as an
occurrence of the term. With three documents where each of two terms occurs in two
documents, dense or ordinary CSR input gives idf_ = [1.2877, 1.2877]; the same matrix
with its two zeros stored explicitly gives idf_ = [1, 1], as if every term were in
every document. CSR and CSC are both affected. No warning.

Explicit zeros are easy to get: arithmetic or masking on a sparse matrix (for example
X - X.multiply(mask), or assigning 0 to entries) keeps them unless eliminate_zeros()
is called. CountVectorizer's min_df/max_df pruning calls the same helper.

THE SENTENCE IT CONTRADICTS

TfidfTransformer docstring: "df(t) is the document frequency of t; the document
frequency is the number of documents in the document set that contain the term t."
A document whose count for t is 0 does not contain t. The helper's own docstring,
_document_frequency: "Count the number of non-zero values for each feature in sparse X."
It counts stored entries instead (np.bincount(X.indices) for CSR, np.diff(X.indptr) for
CSC).

EVIDENCE

- repro.py fails on 1.9.1 and the 1.10.dev0 nightly (versions.json); text.py and
  test_text.py in the nightly are identical to main at 8fb0da7.
- Found by scripts/cases_sklearn_sparse.py (sparse against dense for every estimator
  that accepts sparse input; matrix "explicit_zeros").
- Searches in dedup.json (6 issue queries, 2 commit queries). Related but different:
  issue #3637 (2014, closed) reported that a stored zero makes sublinear_tf=True crash
  with log(0); it was resolved by making HashingVectorizer drop zeros, not in
  TfidfTransformer. That crash still happens with explicit zeros
  (TfidfTransformer(sublinear_tf=True).fit_transform(X_stored_zeros) raises ValueError,
  "Input contains infinity"), so the issue can mention both.

PATCH

fix.patch makes _document_frequency count only stored values that are non-zero, for CSR
and CSC, and adds a regression test parametrised over the CSR and CSC containers.
Without the code change the test fails for all four containers; with it,
sklearn/feature_extraction/tests/ passes (195 passed, 17 skipped) and the common tests
for TfidfTransformer and CountVectorizer pass (54 passed). Run on a copy of the nightly
with the patched files dropped in, not a source build (patch-tests.txt). The
sublinear_tf crash is not addressed by the patch.

CONFIDENCE

High that it is a real bug; medium-high that it is unreported (the 2014 issue touched
stored zeros but not idf). Impact is moderate: silently wrong idf weights.
