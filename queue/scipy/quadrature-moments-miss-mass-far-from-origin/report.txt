Notes for the owner (not issue text)

SciPy's AI policy: "Do not use AI to speak for you, except for translation or grammar
editing." Write the issue yourself from these facts.

WHAT HAPPENS

In the new distribution infrastructure, any moment (and the entropy) that has no formula
is computed by numerical integration over the whole support with tanhsinh. When the
probability mass sits far from zero on an infinite support, tanhsinh never samples the
peak, reports failure, and the infrastructure returns the failed integral anyway:

    stats.abs(stats.Normal(mu=1e4)).mean()                        -> 1.3e-119  (about 1e4)
    stats.abs(stats.Normal(mu=1e4)).variance()                    -> 1.3e-115  (about 1)
    stats.abs(stats.Normal(mu=1e4)).entropy()                     -> 3.8e-121  (about 1.42)
    stats.order_statistic(stats.Normal(mu=1e4), r=2, n=3).mean()  -> 6.0e-138  (1e4)
    a make_distribution() custom N(1e4, 1) given only its pdf     -> mean 3.9e-66

At mu=1000 the results are wrong but not tiny (abs: mean 2012, variance 2.06e6), so they
look plausible. cdf, icdf and median are correct (A.median() is 10000), which makes the
moments easy to trust by mistake. No warning is raised.

THE FACT IT CONTRADICTS

The mean of |X| for X ~ N(10000, 1) is 10000 to within 1e-300; the median of three
draws from N(10000, 1) has mean 10000 by symmetry. The moment documentation lists
quadrature as the last-resort method ("Use quadrature") without any caveat. In the code,
ContinuousDistribution._quadrature says "For now, we ignore the status, but I want to
return the error estimate": tanhsinh returns success=False, status=-2 here (repro.py
prints it), and the value is used regardless.

CAUSE AND POSSIBLE FIXES (no patch)

Splitting the integral at a central point fixes the example: tanhsinh over (-inf, 1e4)
plus (1e4, inf) gives 10000.000000000213. Options for the maintainers: split at the
median (one icdf call per quadrature), propagate tanhsinh's failure as NaN or a warning,
or both. Each changes the cost or the output of every quadrature-based method, so it is
their design decision; I did not write a patch.

EVIDENCE

- repro.py fails on 1.18.1 and on the 2.0.0.dev0 nightly (versions.json). On main
  (after the 18 November refactor) the same _quadrature code with the same comment is in
  scipy/stats/_univariate_distribution/_core.py (read 28 November; not run).
- Found by a round-three probe of moments far from the origin for every transform
  (abs, order_statistic, truncate, Mixture, exp, shifts) after the Uniform finding;
  truncate, Mixture, exp and shifts were correct.
- 8 issue queries and 3 commit queries (dedup.json): nothing on this.

RELATION TO THE QUEUED UNIFORM FINDING

Different cause (integration misses the mass; the Uniform bug is cancellation in a
raw-to-central transform), same symptom family (wrong moments away from zero). They
could be filed together or cross-referenced.

CONFIDENCE

High that the results are wrong; medium-high that it is unreported. Impact moderate to
high for users of abs(), order_statistic() and custom distributions: silently wrong means
and variances by hundreds of orders of magnitude.
