Notes for the owner (not issue text)

SciPy's AI policy: "Do not use AI to speak for you, except for translation or grammar
editing." Write the issue yourself from these facts. The bug form asks for a
reproducing code example, the error or wrong output, and SciPy/NumPy/Python versions.

WHAT HAPPENS

The new distribution class scipy.stats.Uniform returns badly wrong central moments,
skewness and kurtosis when its support is far from zero:

    X = stats.Uniform(a=1e5, b=1e5 + 1)
    X.moment(3, kind='central')   -> 864           (exact 0)
    X.moment(4, kind='central')   -> -4.78e8       (exact 1/80; a 4th central moment
                                                    cannot be negative)
    X.skewness()                  -> 35915.8       (exact 0)
    X.kurtosis()                  -> -6.9e10       (exact 1.8)

Kurtosis by location of a width-1 support: a=100 gives 1.8000004, a=1000 gives 1.79297,
a=3000 gives 202.5, a=1e4 gives -1.3e6. So it is already visibly wrong at a=1000. No
warning is raised. The same distribution written as stats.Uniform(a=0, b=1) + 1e5 is
correct, and so is the old stats.uniform(loc=1e5).

CAUSE

Uniform defines only the 2nd central moment as a formula
(_moment_central_formula.orders = [2]). For other orders the infrastructure uses the
"transform" method, which expands the central moment in raw moments around the mean.
For a support far from zero this subtracts numbers of order a**n that agree to almost
all digits, so the result is rounding noise.

FIX

The central moments of a uniform distribution have a closed form: 0 for odd orders and
(ab/2)**n / (n + 1) for even n, with ab = b - a. fix.patch replaces the order-2-only
formula with that, drops the `.orders = [2]` marker so the generic test harness checks
the formula at orders 0 to 5, and adds a regression test. One existing harness check
had to be skipped for Uniform at order 5: the generic test compares every formula with
quadrature, and quadrature itself is too inaccurate for the 5th central moment on very
wide supports. The harness already skips the 'transform' comparison for Uniform at
order 5 for that reason, with a comment saying so; the patch extends that skip to the
'formula' comparison.

The underlying weakness (the raw-to-central transform cancels for any distribution that
lacks a central-moment formula) is wider than Uniform. TestUniform.test_moment already
xfails for float32 with "Significant accuracy issues; deserves investigation", which may
be the same problem. The issue could mention both; the patch fixes only Uniform.

EVIDENCE

- repro.py fails on 1.18.1 and on the 2.0.0.dev0 nightly (git 287d3f4, 16 November);
  versions.json. Main has since moved the code (PR #26724, 18 November, a refactor into
  scipy/stats/_univariate_distribution/); the Uniform class is unchanged there (compared
  by text on 27 November). No newer Windows nightly exists to run.
- 8 issue searches and 2 commit searches (dedup.json): nothing on Uniform moments or on
  the transform's cancellation.
- Patch tests (patch-tests.txt): run on a copy of the 16 November nightly with the same
  change applied to its pre-refactor files. Without the code change the new test fails.
  With it, test_new_distributions.py passes (3244 passed, 140 skipped) and
  test_continuous.py passes (1295 passed, 159 skipped). fix.patch itself is written
  against main's new file layout and has not been run there (no source build).

CONFIDENCE

High that the values are wrong (negative 4th central moment, nonzero odd moments of a
symmetric law) and medium-high that it is unreported. Impact is moderate: the new
distribution classes are recent and are meant to replace the old ones; shifted supports
(prices, years, measurement ranges) are common.
