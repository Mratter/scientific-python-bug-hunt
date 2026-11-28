Notes for the owner (not issue text)

scikit-learn asks people not to paste AI-generated text into issues, PRs or comments.
Write the issue in your own words from these facts; the bug form wants a standalone
reproducer, expected and actual results, and sklearn.show_versions().

WHAT HAPPENS

sklearn.metrics.hinge_loss, binary case, encodes y_true with
LabelBinarizer(neg_label=-1).fit_transform(y_true). It fits the binarizer on y_true
alone and never looks at the `labels` argument. When y_true holds only one class,
LabelBinarizer maps that class to the negative label, so a batch made only of positive
samples is scored as if every sample were negative.

    hinge_loss([1, 1], [-1.0, 2.0], labels=[-1, 1])   -> 1.5   (should be 1.0)
    hinge_loss([1, 1], [-1.0, 2.0])                   -> 1.5   (should be 1.0)
    hinge_loss([-1, -1], [-1.0, 2.0], labels=[-1, 1]) -> 1.5   (correct)

1.0 is the mean of max(0, 1 - y*f) = max(0, 2), max(0, -1) = 2, 0. The same rows inside
a batch that also contains a -1 sample (given weight 0) give 1.0, so the value depends on
which other samples happen to be in the batch. This is how the harness found it: integer
sample_weight against repeated rows (a weight of 0 removes the only negative sample).

WHAT SHOULD HAPPEN

The docstring describes the binary case as y_true encoded with +1 and -1 and
margin = y_true * pred_decision. A +1 sample must not be treated as -1. `labels` is
documented as "all the labels for the problem"; the multiclass branch already uses it,
and the function already uses it to decide binary versus multiclass
(np.unique(labels if labels is not None else y_true)), so the binary branch ignoring it
is inconsistent.

EVIDENCE

- repro.py fails on 1.9.1 and on the 1.10.dev0 nightly (versions.json); the installed
  sklearn/metrics/_classification.py is identical to main at 8fb0da7.
- 7 issue/PR searches and 1 commit search (dedup.json): nothing on this. The nearest
  items are the docstring PRs #33054 and #33169 and an unmerged array-API PR #34749.

PATCH (partial, deliberately)

fix.patch fits the binarizer on `labels` when they are given, plus a regression test.
That fixes the labels=[-1, 1] case. With the patch, the hinge tests and the metrics
common tests for hinge_loss pass; 10 warning tests in test_classification.py fail with
and without the patch in this environment (patch-tests.txt).

The labels=None case with a single class in y_true is left open: without labels the
function cannot tell whether a lone class is the positive or the negative one, unless it
takes the docstring's +1/-1 encoding literally. That is a design choice for the
maintainers (raise, warn, or read +1 as positive). Say this in the issue.

CONFIDENCE

Medium overall (orchestrator's reading, 27 November 2026). The value is wrong and the
argument is silently ignored, but the docstring's line for `labels` ends "Used in
multiclass hinge loss.", so a maintainer may answer that the binary branch is documented
as ignoring it and that a single-class y_true is degenerate input. Lead with the weight
check: the same two rows score 1.0 when a third row with weight 0 is present, and 1.5
when it is absent. The labels=None case is a judgment call for the maintainers.
Impact is low to moderate: hinge_loss is used for evaluating linear SVM-style models, and
per-batch or per-group evaluation can easily produce a group with one class.
