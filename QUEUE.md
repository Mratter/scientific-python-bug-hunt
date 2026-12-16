# Queue

Findings from the campaign, ranked. Nothing here has been filed. The owner decides what to
file and writes it in their own words where a project requires that.

Tallies (from `scripts/check.ps1`, in `results/check.json`, output in
`results/check-round3.out`):

| | Round 1 | Round 2 | Round 3 | Total |
| --- | ---: | ---: | ---: | ---: |
| Candidates generated | 21 | 25 | 21 | 67 |
| Queued | 1 | 4 | 3 | 8 |
| Uncertain | 2 | 1 | 1 | 4 |
| Rejected | 18 | 20 | 17 | 55 |
| of which already reported upstream | 9 | 3 | 0 | 12 |
| of which harness errors | 6 | 9 | 7 | 22 |
| of which fixed on dev or main | 1 | 3 | 0 | 4 |
| of which documented, by design or invalid input | 2 | 3 | 5 | 10 |
| of which within tolerance or floating-point noise | 0 | 0 | 3 | 3 |
| of which merged into another item or under upstream discussion | 0 | 2 | 2 | 4 |

Ranked by confidence, then impact. Round three re-found two queued bugs without counting
them again (OrdinalEncoder mutation from the mutation sweep, hinge_loss from the weights
sweep), which is a check that the generic properties work.

Round two also extended the round-one NumPy finding (item 7) with `np.strings.translate`.
The orchestrator reran every queued `repro.py` on both builds on 27 November 2026 and
repeated a handful of tracker searches; the five findings queued at that point still
failed as described. All eight were rechecked against upstream main on 15 December 2026.

## 1. scikit-learn: `SimpleImputer(strategy="constant")` drops sparse features that are not empty (queued)

- **Folder:** `queue/scikit-learn/simpleimputer-constant-sparse-drops-feature/`
- **What is wrong:** with sparse input, a feature whose stored entries are all missing
  (including a feature with no stored entries at all, that is all zeros) is treated as
  "empty" and removed from the output. Dense input keeps it. `X = [[0, nan], [0, 0],
  [0, 5]]` gives three columns' worth of data from dense input and loses column 0 from
  CSR or CSC input.
- **Why it counts:** the docstring drops only "features that consist exclusively of
  missing values"; zeros are values. Cause: `all(missing_mask[:, i].data)` is `True` for a
  column with no stored entries. Introduced by PR #32266 (1.8).
- **Evidence:** 1.9.1 and the 1.10.dev0 nightly (identical file to main `8fb0da7`);
  16 searches, no report.
- **Patch:** two-line fix plus a regression test; `sklearn/impute/tests` passes.
- **Confidence:** high. **Impact:** moderate (silent column loss in sparse pipelines).
- **Policy:** no AI-generated text in issues, PRs or comments; the owner writes the issue.
  A PR must disclose AI assistance, and the owner must understand and test the code.

## 2. scikit-learn: `OrdinalEncoder.inverse_transform` overwrites its input (queued)

- **Folder:** `queue/scikit-learn/ordinalencoder-inverse-transform-mutates-input/`
- **What is wrong:** for encoders fitted with missing values, `inverse_transform(Z)`
  replaces the encoded missing value in the caller's `Z` (NaN or the chosen
  `encoded_missing_value`) with the missing category's index, in place.
- **Why it counts:** transformers must not mutate their input and nothing documents it;
  any later use of `Z` sees a code the encoder never produced (`[nan, 1.]` becomes
  `[2., 1.]`). A second `inverse_transform(Z)` still returns the same values (checked on
  1.9.1 on 15 December 2026), so the harm is the silently changed array, not a wrong decode.
- **Evidence:** 1.9.1 and the nightly (file identical to main); 13 searches. A related
  bug in the same function (infrequent and missing swapped) was already reported as
  #35155 and is recorded as a duplicate.
- **Patch:** one line (`np.where` instead of an in-place assignment) and one assertion in
  an existing test; encoder tests pass.
- **Confidence:** high. **Impact:** moderate.
- **Policy:** as item 1.

## 3. scikit-learn: `TfidfTransformer` counts explicitly stored zeros as term occurrences (queued)

- **Folder:** `queue/scikit-learn/tfidf-idf-counts-explicit-zeros/`
- **What is wrong:** a sparse count matrix whose zeros are stored explicitly gets
  `idf_ = [1, 1]` where the same matrix without stored zeros (or dense) gets
  `[1.2877, 1.2877]`. CSR and CSC. `_document_frequency` counts stored entries.
- **Sentence it contradicts:** "the document frequency is the number of documents in the
  document set that contain the term t" (TfidfTransformer docstring); the helper's own
  docstring says "Count the number of non-zero values".
- **Evidence:** 1.9.1 and the nightly (identical to main `8fb0da7`); 8 searches; nearest
  is #3637 (2014, a `sublinear_tf` crash from a stored zero, fixed at the
  HashingVectorizer side, not here).
- **Patch:** count only non-zero stored values (CSR and CSC) plus a regression test;
  `sklearn/feature_extraction/tests` pass.
- **Confidence:** high, medium-high that it is unreported. **Impact:** moderate.
- **Policy:** as item 1.

## 4. scikit-learn: `SpectralEmbedding.fit` on sparse input rewrites its `affinity` parameter (queued)

- **Folder:** `queue/scikit-learn/spectralembedding-sparse-fit-overwrites-affinity/`
- **What is wrong:** the documented fallback from nearest-neighbours to rbf for sparse
  input is done by `self.affinity = "rbf"`, so `get_params()`, `clone()` and every later
  dense fit of the same object use rbf.
- **Sentence it contradicts:** scikit-learn's own `check_estimators_overwrite_params`:
  "Estimator %s should not change or mutate the parameter %s from %s to %s during fit."
  (that check uses dense data, so it never takes this path).
- **Evidence:** 1.9.1 and the nightly (identical to main); 6 searches, nothing.
- **Patch:** two lines plus a regression test; spectral embedding, spectral clustering and
  SpectralEmbedding common tests pass.
- **Confidence:** high. **Impact:** low to moderate.
- **Policy:** as item 1.

## 5. SciPy: quadrature-based moments return ~0 when the mass is far from zero (queued)

- **Folder:** `queue/scipy/quadrature-moments-miss-mass-far-from-origin/`
- **What is wrong:** `stats.abs(stats.Normal(mu=1e4)).mean()` is 1.3e-119 and
  `stats.order_statistic(stats.Normal(mu=1e4), r=2, n=3).mean()` is 6e-138 (both about
  1e4); variances and entropy likewise; at `mu=1000` the values are wrong but plausible
  (mean 2012). tanhsinh over the infinite support misses the peak and reports
  `success=False`; `_quadrature` ignores the status ("For now, we ignore the status").
- **Fact it contradicts:** the mean of |X| for X ~ N(10000, 1) is 10000; the moment docs
  list quadrature as a method without caveat.
- **Evidence:** 1.18.1 and the nightly; same code on main (read, not run); 11 searches.
- **No patch:** splitting the integral at the median fixes the example, but whether to
  split, return NaN on failure, or warn is a design decision for every quadrature path.
- **Confidence:** high that it is wrong, medium-high that it is unreported. **Impact:**
  moderate to high for `abs`, `order_statistic` and custom distributions.
- **Policy:** "Do not use AI to speak for you"; the owner writes the report and PR
  description, and a PR must disclose AI tools, how they were used and what they wrote.

## 6. SciPy: `stats.Uniform` central moments, skewness and kurtosis collapse away from zero (queued)

- **Folder:** `queue/scipy/uniform-central-moments-cancellation/`
- **What is wrong:** `stats.Uniform(a=1e5, b=1e5 + 1)` returns a 4th central moment of
  -4.8e8 (exact 1/80), skewness 35916 (exact 0) and kurtosis -6.9e10 (exact 1.8). Already
  0.4% off in kurtosis at `a=1000`. No warning.
- **Why it counts:** a negative 4th central moment and nonzero odd moments of a symmetric
  law are impossible. Only order 2 has a formula; other orders come from raw moments and
  cancel. `Uniform(0, 1) + 1e5` and the old `stats.uniform` are right.
- **Evidence:** 1.18.1 and the 2.0.0.dev0 nightly; main moved the file (PR #26724) but the
  class is unchanged (text comparison). 10 searches, no report.
- **Patch:** closed-form central moments plus a regression test, against main's new
  layout; the same change passes SciPy's distribution tests on the nightly layout. It
  also extends one existing harness skip that exists because quadrature is a poor
  reference for Uniform's 5th central moment.
- **Confidence:** high that it is wrong, medium-high that it is unreported (a float32
  xfail in their tests mentions unexplained accuracy issues). **Impact:** moderate.
- **Policy:** "Do not use AI to speak for you"; the owner writes the report and PR
  description, and a PR must disclose AI tools, how they were used and what they wrote.

## 7. NumPy: `np.strings` case functions silently truncate (queued)

- **Folder:** `queue/numpy/strings-case-truncation/`
- **What is wrong:** `np.strings.upper`, `lower`, `swapcase`, `capitalize` and `title`
  return a truncated result when the case mapping changes the string's length and the
  array has a fixed-width `str_` dtype. `np.strings.upper(np.array(['ß']))` returns
  `['S']`; Python's `'ß'.upper()` is `'SS'`. No error or warning. Round two found the
  same truncation in `np.strings.translate` (`{97: 'SS'}` maps `'a'` to `'S'`) and added
  it to the repro and notes.
- **Why it counts:** the docstrings say the functions call `str.upper` (and so on)
  element-wise. Widening the dtype first (`'U5'`) gives the right answer, so the cause is
  the output width, not the mapping.
- **Evidence:** reproduced on NumPy 2.5.5 and on main (`dbc9d8f`) by the agent, and
  again on 2.5.5 by the orchestrator; rerun in round two on both builds. 33 tracker
  searches recorded in `dedup.json` found no existing report. Main changed
  `numpy/_core/strings.py` on 26 November (PR #33364, trailing NULs and mixed operands),
  after the newest Windows nightly; the six affected functions still pass the input dtype
  as the output dtype there (source read, not run).
- **Confidence:** medium-high that it is real and unreported. Impact is low to moderate:
  silent text corruption for a small set of characters.
- **No patch:** whether to widen the output or document the truncation is NumPy's design
  decision.
- **Policy:** NumPy does not allow AI-generated issue or pull-request text. The owner
  writes the issue themselves from the notes in the folder. A pull request must disclose
  AI use and its role.

## 8. scikit-learn: binary `hinge_loss` ignores `labels` and scores a lone +1 class as -1 (queued)

- **Folder:** `queue/scikit-learn/hinge-loss-binary-ignores-labels/`
- **What is wrong:** `hinge_loss([1, 1], [-1, 2], labels=[-1, 1])` is 1.5; it should be
  1.0. The binary branch fits `LabelBinarizer` on `y_true` alone, which maps a single
  class to -1.
- **Why it counts:** the docstring defines the binary loss with `y_true` in {-1, +1} and
  `labels` as all labels of the problem; the multiclass branch and the binary/multiclass
  decision already use `labels`.
- **Evidence:** 1.9.1 and the nightly (file identical to main); 8 searches, no report.
- **Patch:** partial on purpose: uses `labels` when given, with a regression test. The
  `labels=None` single-class case needs a maintainer decision and is described, not
  patched.
- **Confidence:** medium. The value is plainly wrong, but the docstring says of `labels`
  "Used in multiclass hinge loss", so a maintainer may answer that the binary branch is
  documented as ignoring it and that a single-class `y_true` is degenerate input. The
  better argument is the weight check in `repro.py`: the same two rows give 1.0 when a
  third row with weight 0 is present. **Impact:** low to moderate. File this one last.
- **Policy:** as item 1.

## 9. SciPy: `stats.truncate` gives density 0 at its own bounds (uncertain)

- **Folder:** `queue/_uncertain/scipy-truncate-endpoint-pdf/`
- `stats.truncate(stats.Normal(), 1, 2)` reports `mode() == 1.0` and `support() == (1, 2)`
  but `pdf(1.0) == 0` and `logpdf(1.0) == -inf`; the old `truncnorm` and the new `Uniform`
  include their endpoints. The truncated distribution inherits "open ends" from Normal's
  infinite support.
- **What is missing:** the density at a single point is a convention, so this may be
  judged intended; and main was checked by reading the moved source, not by running it.
- **Policy:** as item 5.

## 10. scikit-learn: `IsolationForest` silently accepts NaN in sparse input (uncertain)

- **Folder:** `queue/_uncertain/sklearn-iforest-sparse-nan/`
- Dense and sparse inputs with NaN give different scores; without NaN they agree exactly.
  The trees it is built from refuse sparse NaN ("support for missing values except for
  sparse inputs", tree user guide), but IsolationForest validates with
  `ensure_all_finite=False`.
- **What is missing:** IsolationForest's own docs promise nothing about NaN, so the
  expected behaviour (raise, or match dense) is a maintainer's choice; and no independent
  reference shows the sparse scores are the wrong ones.

## 11. onnxscript: exported `trace` and `diagonal` return NaN with an infinite off-diagonal element (uncertain, one check short)

- **Folder:** `queue/_uncertain/onnx-export-diagonal-inf/`
- **What is wrong:** after `torch.onnx.export`, `torch.trace([[1, 2], [inf, 4]])` gives
  NaN where eager PyTorch gives 5. The ONNX reference implementation gives the same NaN,
  so the exported graph is at fault, not ONNX Runtime. The cause appears to be the
  diagonal decomposition multiplying by an identity mask (`inf * 0` is NaN); selecting
  with `Where` would avoid it.
- **Evidence:** PyTorch 2.15.0 with onnxscript 0.7.2, and the nightly with
  onnxscript 0.7.3.dev. Twelve PyTorch tracker searches found nothing.
- **What is missing:** the onnxscript tracker could not be searched from this PC (GitHub
  returns "not found" for Microsoft's repositories to this account). A web search on
  27 November 2026 found no matching issue, only related work on other operators
  (onnxscript pull request 3152, PyTorch issue 206626). Before filing, the owner should
  search the onnxscript issues for "diagonal" and "trace" by hand.
- **Policy:** PyTorch and onnxscript ask that AI-generated content be disclosed and that
  the reporter add their own analysis.

## 12. ONNX export edge cases at NaN, infinity and negative zero (uncertain, not triaged)

- **Folder:** `queue/_uncertain/onnx-export-nonfinite-edges/`
- A group of export mismatches (`signbit(-0.0)`, a clamp that drops NaN, floor-divide by
  infinity and others), seen on the nightly only and not yet checked one by one. Several
  similar reports already exist upstream, so expect duplicates.

## Rejected after review

- **ONNX Runtime ReduceMax and ReduceMin dropping NaN** (`queue/_uncertain/ort-reducemax-nan/`):
  already reported upstream as microsoft/onnxruntime issue 34001, with a fix proposed in
  pull request 34016. Duplicate.
- Round two, real but not new: SciPy `coo_array` (1, n) @ vector returns a scalar
  (scipy#26856, opened the same day); scikit-learn `StandardScaler.partial_fit` after an
  all-NaN batch (#35070); `OrdinalEncoder` infrequent and missing swapped (#35155).
- Round two, real but already fixed: NumPy `np.strings.mod` dropping a trailing NUL with
  StringDType (fixed on main by #33364, after the nightly); SciPy `Binomial(n=0)` pmf NaN
  (fixed on the nightly); `KBinsDiscretizer` zero-weight quantile bins (fixed by #35368).
- Round three, rejected with the documentation sentence that allows them: SGD-family
  sparse intercept scaling (`SPARSE_INTERCEPT_DECAY`), PCA's arpack component count on
  sparse input, `LinearRegression.singular_` ("Only available when X is dense"), forest
  tie-breaking ("the best found split may vary"); SciPy tail accuracy at 1e-10 and
  loc=1e5/scale=0.01 round trips (no accuracy promise; conditioning).
- Every candidate, with its reason, is in `results/candidates/`; from round three on,
  each failing property's raw run output is kept in `results/runs/failures/`.

## What the campaign showed

Gymnasium, Stable-Baselines3 and PyTorch came up clean or duplicate: their trackers
already hold many reports from similar automated testing campaigns, and duplicates were
the main reason candidates were rejected. Low yield is the honest result here.

Round two moved to newer APIs and to metamorphic relations with exact answers (weights
against repeated rows, sparse against dense, round trips, incremental against batch).
That produced four queued findings out of 25 candidates, all in scikit-learn and SciPy
code paths that are recent (1.8's constant-imputer change, the new distribution classes)
or rarely combined (missing values with inverse transforms, a single class in a binary
metric). Duplicates still turned up three times, once filed the same morning.

Round three ran one generic property over a whole library surface: every scikit-learn
estimator scikit-learn's own common tests build (228 instances) and every public metric,
for input mutation, sparse against dense and weights against repetition; and every
continuous distribution in SciPy's test list through the new infrastructure, under shifts
and scalings. The mutation sweep found nothing new (it re-found the OrdinalEncoder bug).
The sparse sweep found TfidfTransformer and SpectralEmbedding; the SciPy sweep found the
quadrature failure. Most rejections were documented sparse/dense differences and harness
tolerances, recorded with the sentence that permits them.
