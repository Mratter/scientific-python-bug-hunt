TOUR OF THE CAMPAIGN

(Draft for docs/TOUR.md. The agent's file tool refused new .md files, so this is plain
text; it can be renamed as is.)


1. WHAT THIS IS

A local, read-only search for correctness bugs in widely used scientific Python
libraries. A candidate is anything the harness flags. A finding is a candidate that
passed every check in AGENTS.md ("The bar"): it reproduces on the latest release and on
the nightly or main build, has a minimal standalone repro, is not documented behaviour
or tolerance noise, has no existing upstream report after recorded searches, and has a
stated reason why the expected answer is the right one. Nothing has been filed.


2. HOW THE HARNESS WORKS

Environments. Each library has two isolated interpreters under .envs\: <lib>-release
(latest PyPI release) and <lib>-dev (the official nightly wheel, or a main checkout).
scripts\probe.py checks that each interpreter really holds what its name says;
scripts\check.py runs the probes and recomputes the tallies.

Case files. scripts\cases_<suite>.py defines properties. Each property is either a
Hypothesis test (random inputs, shrunk to a small failing example) or an exhaustive grid.
Hypothesis runs derandomized with a fixed example budget, so a rerun repeats exactly.

Oracles. Every property compares against something whose answer is not in doubt:
- the reference the documentation names (np.strings.upper "calls str.upper
  element-wise", so Python's str.upper is the oracle);
- the same computation through a second path (sparse against dense, the old
  scipy.stats.norm against the new stats.Normal, Uniform(0, 1) + 1e5 against
  Uniform(1e5, 1e5 + 1));
- a metamorphic relation that must hold exactly: integer sample_weight equals repeating
  rows, shuffling samples does not change a metric, renaming cluster labels does not
  change a clustering score, inverse_transform(transform(X)) returns X, partial_fit over
  chunks equals fit on everything;
- a closed form (integrals of quadratics for Simpson's rule, geometric series for nsum).

Matrix runner. scripts\matrix.py runs a suite in the release and dev interpreters, one
process each, and writes results\runs\<suite>-{release,dev,matrix}.json. The matrix file
lists every failure signature and whether it appears on both builds. If the interpreter
itself crashes, only the input is saved under queue\_crashes\ and nothing more is done.

Triage. For each failure: read the shrunk example; decide whether the harness is wrong
(most often), whether the docs allow it, whether it is floating-point noise inside a
documented tolerance; reduce it to a standalone repro.py that prints versions and exits 1
with AssertionError while the bug exists; run scripts\verify.py, which executes it with
"python -I" in both interpreters and writes versions.json; search the tracker with
scripts\dedup.py (read-only "gh api -X GET" on search/issues and search/commits, every
query and hit saved); read main's source through the GitHub contents API to check that
the code has not changed since the nightly.

Records. Every candidate, kept or not, is one JSON file in results\candidates\ with a
status (queued, uncertain, rejected) and, when rejected, a reason. check.py refuses a
rejected record without a reason and a queued record without its folder files. The
tallies in README.md and QUEUE.md are copied from check.py's output, never typed in.

Patches. Where the fix is small and clear, the touched upstream files are fetched from
main into a tiny git workspace under vendor\ (git-ignored), edited, and diffed into
fix.patch with a regression test in the project's style. The patch is tested by copying
the nightly's installed package, dropping in the patched files, and running the relevant
upstream test modules with pytest: once without the code change (the new test must
fail) and once with it (everything must pass). Results are in patch-tests.txt.


3. THE QUEUED FINDINGS AND WHY EACH IS A REAL BUG

(1) scikit-learn SimpleImputer(strategy="constant") drops sparse features that are not
empty. With X = [[0, nan], [0, 0], [0, 5]], dense input keeps both columns; CSR or CSC
input drops column 0, which has no missing values at all. The docstring says only
features "that consist exclusively of missing values" are dropped. The code decides
"exclusively missing" with all(mask.data), which looks only at stored entries, and
all([]) is True. Dense and sparse inputs of the same matrix must give the same result;
here they give different shapes. Introduced by PR #32266 in 1.8. Patch: also require
that the column has no implicit zeros.

(2) SciPy stats.Uniform returns impossible central moments away from zero.
Uniform(a=1e5, b=1e5+1) gives a 4th central moment of -4.8e8. A 4th central moment is
an expectation of a 4th power, so it cannot be negative; the exact value is 1/80. Odd
central moments of a symmetric law are 0; SciPy gives 864. The same distribution built as
Uniform(0, 1) + 1e5 is right, so the error is in Uniform's own path: only the 2nd central
moment has a formula, and the rest are derived from raw moments, which cancel when the
support is far from zero. Patch: the closed form (0 for odd n, (ab/2)^n/(n+1) for even).

(3) scikit-learn OrdinalEncoder.inverse_transform writes into its argument. After
inverse_transform(Z), the NaN (or chosen encoded_missing_value) entries of the caller's
own Z have become the integer index of the missing category. A function that returns its
result must not change its input unless documented. A second inverse_transform(Z) still
returns the same values, so the harm is the silently changed array, not a wrong decode.
Cause: assignment through a view of X. Patch: np.where.

(4) scikit-learn hinge_loss, binary case, ignores labels. hinge_loss([1, 1], [-1, 2],
labels=[-1, 1]) is 1.5; by the documented definition mean(max(0, 1 - y f)) it is
mean(2, 0) = 1.0. The binary branch fits a LabelBinarizer on y_true alone, and a single
class becomes -1. The harness found it because giving weight 0 to the only negative row
changed the answer although that row contributes nothing. Patch: fit on labels when
given. The labels=None case is left to the maintainers.

(5) NumPy np.strings case functions and translate truncate fixed-width results.
np.strings.upper(np.array(['ß'])) is ['S']; 'ß'.upper() is 'SS', and the docstring says
the function calls str.upper element-wise. The output dtype is copied from the input, so
a mapping that lengthens a string is cut. A wider input dtype gives the right answer,
which isolates the cause. No patch: widening costs a pass over the data, and whether to
widen or to document is NumPy's decision.

Round three added three findings from sweeps that run one property over a whole library
surface (every estimator instance scikit-learn's own common tests build, every metric,
every continuous distribution in SciPy's test list):

(6) scikit-learn TfidfTransformer counts explicitly stored zeros as occurrences. The
docstring defines the document frequency as "the number of documents in the document
set that contain the term t"; a stored 0 is not an occurrence, yet the same counts with
stored zeros give idf_ = [1, 1] instead of [1.2877, 1.2877]. The helper counts stored
entries (np.bincount(X.indices)). Patch: count only non-zero stored values.

(7) scikit-learn SpectralEmbedding.fit on sparse input sets self.affinity = "rbf". The
library's own common check says an estimator "should not change or mutate the parameter
... during fit"; here one sparse fit changes get_params(), clone() and every later dense
fit. The common check only uses dense data. Patch: two lines.

(8) SciPy's new distributions compute moments without a formula by integrating over the
whole support; if the mass is far from zero the integrator never sees it, reports
failure, and the code uses the result anyway. abs(Normal(mu=1e4)).mean() is 1.3e-119
instead of 1e4. That the mean of |X| for X ~ N(1e4, 1) is 1e4 needs no reference. No
patch: the remedy (split at the median, return NaN on failure, or warn) is a design choice.

The mutation sweep (228 estimator instances, 8 input kinds, every public method, plus
79 metrics) found nothing new; it re-found the queued OrdinalEncoder bug, which is
evidence the sweep works rather than a second finding. Since round three every failing
property's raw output is kept in its own timestamped file in results\runs\failures\.


4. TWENTY-FIVE QUESTIONS A SKEPTICAL MAINTAINER OR INTERVIEWER WOULD ASK

Q1. Sixty-seven candidates and eight findings. Is that not a poor hit rate?
A. It is reported as measured. Most candidates were harness errors (22), documented or
by-design behaviour (10), or real behaviour already reported upstream (12). The bar is
meant to throw candidates away; a higher queue count would mean a weaker bar. The yield
per round rose (1 of 21, 4 of 25, 3 of 21) once effort moved to recent code and to
whole-surface sweeps.

Q2. Why did round one find almost nothing?
A. It targeted old, heavily used APIs (PyTorch eager ops, Gymnasium, Stable-Baselines3)
whose trackers already hold reports from other automated campaigns. Nine of eighteen
rejections were duplicates. Round two moved to recent code and to rare combinations,
which is where four of the five findings came from.

Q3. How do you know a finding is not already reported?
A. I do not know it absolutely. Each folder's dedup.json records every query and every
hit (8 to 33 queries per finding, issues, PRs and the last year of commits). Searches
can miss a report phrased differently, so each report asks the owner to search once more
before filing. One round-two duplicate (scipy#26856) was filed the same morning, which
shows how fast this can change.

Q4. Did you check main, or only a nightly that may be weeks old?
A. Both, as far as possible. The repros ran on the release and the newest Windows
nightly. For each queued finding the relevant source file on main was fetched and
compared with the nightly's copy: identical for the three scikit-learn files; for SciPy
the file moved in a refactor two days after the nightly, and the Uniform class is
textually unchanged; for NumPy main changed strings.py after the nightly, but not the
lines at fault. In round three the TfidfTransformer and SpectralEmbedding files were
identical to main; the SciPy quadrature code is the same on main after the refactor (read,
not run). Where main was only read, not run, the reports say so.

Q5. Isn't the Uniform result just floating-point error, which SciPy does not promise to
avoid?
A. It is floating-point error, but not within any tolerance: a negative 4th central
moment and a skewness of 35916 for a symmetric distribution are not "slightly off". The
library has an exact formula one line long, the old API gets it right, and the shifted
construction gets it right.

Q6. Would a SciPy maintainer accept that Uniform at 1e5 matters?
A. At a=1000, kurtosis is already 1.79297 instead of 1.8, and at a=3000 it is 202.5.
Supports like years, prices or sensor ranges sit there. The impact is moderate, not
severe, and the notes say so.

Q7. The SciPy patch skips an existing test check. Isn't that hiding a problem?
A. The generic test compares every moment method against quadrature. SciPy's harness
already skips the 'transform' comparison for Uniform's 5th central moment because
quadrature is inaccurate there; with an exact formula, the 'formula' comparison hits the
same inaccurate reference. The patch extends the existing skip to that one comparison
and adds an exactness test. A maintainer may prefer a better reference instead; that is
a fair review comment.

Q8. Weight-equals-repetition is your favourite relation. Does scikit-learn actually
promise it?
A. For integer weights, the glossary defines sample_weight as relative importance and
the project tests "sample weight equivalence" in its common checks. Where a metric's
documentation breaks the relation on purpose (NaN below two samples), the harness was
changed and the candidate recorded as a harness error. The hinge finding does not rest
on the relation alone: the documented formula gives 1.0 directly.

Q9. Is the SimpleImputer behaviour perhaps intended, to drop "uninformative" columns?
A. The docstring and the 1.8 changelog both say empty means "exclusively missing". The
dense path keeps the column. A sparse matrix and the same matrix densified are supposed to
give the same imputation; here they give different shapes, which breaks downstream
estimators and feature names.

Q10. How minimal are the repros?
A. Each is a single file with no harness imports, a few lines of setup, the observed and
expected values printed side by side, and one assertion. They print Python and library
versions first, and run in isolated mode so nothing from the project leaks in.

Q11. Did the patches pass the upstream test suite?
A. The relevant test modules, yes: sklearn/impute/tests (381 passed), the encoder tests
(235 passed) and the encoder and imputer common tests, the hinge tests and metrics common
tests, SciPy's test_new_distributions.py (3244 passed) and test_continuous.py (1295
passed), and in round three sklearn/feature_extraction/tests (195 passed) and the
spectral embedding and clustering tests (78 passed) with their common tests. Not the full suites, and not on a source build: the patched files were dropped
into a copy of the nightly wheel. Ten warning tests in sklearn's test_classification.py
fail with and without the patch in this environment; that is recorded.

Q12. Why not a source build?
A. The bandwidth rule. A source build of SciPy or scikit-learn needs compilers and
toolchains this machine does not have set up, and gigabytes of downloads. The changed
files are pure Python, so dropping them into the matching nightly is a faithful test of
the logic.

Q13. Why is there no NumPy patch?
A. The fix is easy to write (compute through object arrays and size the output), but it
slows every call on fixed-width arrays to handle a few characters. Whether to accept
that, compute the needed width in C, or document the truncation is a design decision
for NumPy, so the notes leave it open.

Q14. Who writes the issues?
A. The owner. NumPy, SciPy and scikit-learn all ask that issue and PR text not be
AI-written; their policies are quoted in policies\ and noted per finding in QUEUE.md.
The folders contain "notes for the owner", not issue text, and patches would need an AI
disclosure in the PR description.

Q15. How do you tell a harness error from a library bug?
A. By reading the shrunk example against the documentation before anything else. Fifteen
candidates were my own mistakes (negative numbers into uint8, NaN compared with ==, a
reversed argument order, a tolerance tighter than the noise, an unsupported broadcast).
Each is recorded with what was wrong and how the suite was fixed.

Q16. Could the harness be missing bugs because of the fixes you made to it?
A. Yes. Every fix narrows a property (for example, sparse comparisons now use equal
shapes only). The narrowing is written in the case file with the reason, so a reader
can see what is no longer tested.

Q17. Why were the failing runs overwritten?
A. In round two, matrix.py wrote one file per suite and track, and reruns after harness
fixes replaced the earlier files. The evidence for each round-two finding survives in its
queue folder (versions.json from verify.py) and its candidate record. From round three,
matrix.py also writes every failing property's output to its own timestamped file in
results\runs\failures\, which later runs never overwrite.

Q18. Are you sure each finding reproduces on the release, not only on dev?
A. verify.py ran every repro in both interpreters and records reproduces_on_both. All
eight are true. Two round-two candidates were rejected precisely because they appeared
on only one build (fixed on dev).

Q19. Why count np.strings.translate as rejected rather than a sixth finding?
A. It has the same root cause and would be fixed by the same change; filing it
separately would waste maintainers' time. It is recorded as "same root cause as a
queued finding" and added to the NumPy notes.

Q20. Isn't OrdinalEncoder mutating its input a minor issue?
A. It is silent corruption of the caller's own data. A user who decodes predictions for
a report and later reuses the encoded array gets different codes than the encoder
produced. The fix is one line. It is minor in scope, not in kind.

Q21. Why is the truncate endpoint item uncertain rather than queued?
A. A probability density at one point is a convention; any value there describes the
same distribution. The case for a bug is consistency (mode() returns a point where pdf()
is 0; Uniform and the old truncnorm include their endpoints), but a maintainer could
reasonably call it intended, and main was read rather than run. It stays uncertain.

Q22. What did you do about security?
A. Nothing, deliberately. The brief restricts the campaign to correctness. No test
crashed an interpreter in round two, so queue\_crashes\ gained nothing.

Q23. How much did this cost in downloads?
A. Round three: nothing. Round two: a few megabytes of small wheels (Hypothesis, mpmath, pytest and their
dependencies) through the shared cache, plus source files and search results through
the GitHub API. No download over 20 MB. Newer nightlies were checked first by their
listing and not downloaded because they were not newer than the relevant main changes.

Q24. What would you do with more time?
A. Run the suites with more examples in the areas that came up clean (scipy.differentiate,
tanhsinh, nsum, sparse indexing, NumPy 2.x functions); compare scipy.special against
mpmath at edge arguments; test pandas and polars string and datetime operations;
extend the scikit-learn sweeps to string and multi-output inputs; and rerun the NumPy and SciPy repros on the first nightlies
built after the late-November main changes.

Q25. Why should anyone trust these numbers?
A. Because they can be recomputed: scripts\check.ps1 rebuilds the tallies from the
candidate files, every rejection has a reason and usually a link, every queued finding
has a repro that anyone can run in two interpreters, and the searches are saved with
their results. The low yield is part of the record, not hidden by it.

Q26 (round three). Every scikit-learn estimator and no mutation bug besides one already
queued: does that mean the sweep is too weak?
A. The sweep re-found the known OrdinalEncoder bug from a generic property, so it can see
this class of bug. 228 instances on 8 input kinds with every public method is broad but
shallow: one small dataset per kind, default or test parameters only. A clean result is
evidence that input mutation is rare in scikit-learn, not proof that it is absent.

Q27 (round three). Why reject documented sparse/dense differences instead of reporting
them as surprising?
A. The bar excludes documented behaviour. Each rejection quotes the sentence that allows
it (for example "Only available when X is dense" for LinearRegression.singular_, the
sparse intercept decay for SGD, "the best found split may vary" for forests). A
maintainer would close these as expected, and that cost is what the bar avoids.
