UNCERTAIN: scipy.stats.truncate gives pdf 0 at the truncation points

What happens: for X = stats.truncate(stats.Normal(), lb=1, ub=2), X.support() is (1, 2)
and X.mode() is 1.0, but X.pdf(1.0) and X.pdf(2.0) are 0 and X.logpdf(1.0) is -inf.
The old stats.truncnorm(1, 2).pdf gives 1.78 and 0.39 there; stats.Uniform(a=0, b=1)
gives 1 at both endpoints, and truncating a Uniform keeps the endpoints.

Why: the generic argument check (_set_invalid_nan in the distribution infrastructure)
decides whether an endpoint is inside the support from the *underlying* variable's
domain flags. Normal's domain is (-inf, inf) with open ends, so the truncated
distribution inherits "endpoints excluded" for its finite bounds lb and ub.

Reproduces on 1.18.1 and on the 2.0.0.dev0 nightly (versions.json). On main the code was
moved (PR #26724) and the relevant lines are textually the same (read 27 November).
7 issue searches and 2 commit searches found nothing (dedup.json).

What is missing before it can be queued:
1. A density at a single point is a convention (any value gives the same distribution),
   so maintainers may call this intended. The case for a bug is consistency: SciPy's own
   mode() returns a point where pdf() is 0, the old truncnorm and the new Uniform include
   their endpoints, and logpdf(mode) is -inf, which breaks likelihood code evaluated at
   the boundary (for example data clipped to the truncation bounds).
2. Confirmation on a main build (only source reading so far).

Suggested direction if filed: make TruncatedDistribution's finite bounds inclusive.

Found by scripts/cases_scipy.py::transformed_distributions_match_reference.

## Round three

No documentation or source comment settles the convention, so this stays uncertain. The
round-three suite found the opposite choice elsewhere in the same infrastructure:
`make_distribution(stats.powerlaw)` returns `inf` at its lower bound and
`make_distribution(stats.truncpareto)` a positive density at its upper bound, where the old
objects return 0. Endpoint inclusion is therefore inherited per distribution, not chosen
consistently, which strengthens the consistency argument but does not prove which value
is intended.
