# Correctness testing of the open-source ML stack

A testing campaign that looks for real, unreported correctness bugs in widely used Python
libraries for machine learning and scientific computing, and keeps only the ones that
survive a strict bar. Nothing has been filed upstream; see [QUEUE.md](QUEUE.md).

## Method

- **Differential testing:** the same computation on a library's latest release and its
  development build, and across implementations (PyTorch against NumPy, exported ONNX
  graphs against ONNX Runtime, with the ONNX reference implementation as a third opinion).
- **Metamorphic and property-based testing:** properties that must hold without knowing
  the right answer, such as round-trips, a sampled value belonging to its declared space,
  a function agreeing with the Python method its documentation says it calls.
- **Triage:** every candidate is minimised, rerun on both builds, checked against the
  documentation, and searched for in the upstream tracker, with the searches recorded.

Libraries covered in round one: Gymnasium, Stable-Baselines3, NumPy, PyTorch (eager and
ONNX export), h3 and XGBoost. Round two: the rest of `numpy.strings` (bytes arrays,
`translate`, `mod`, mixed StringDType and fixed-width arguments, string-to-number casts),
NumPy functions added in 2.x, SciPy (sparse arrays against dense, n-D COO, `differentiate`,
`tanhsinh`, `nsum`, `cumulative_simpson`, the new distribution classes against the old
ones) and scikit-learn (metrics with weights against repeated rows, clustering metrics
against their definitions, sparse against dense transformers, encoder round trips,
`partial_fit` against `fit`). Round three: one generic property over a whole surface,
every scikit-learn estimator instance from scikit-learn's common-test generator and every
public metric (input mutation, sparse against dense, weights against repetition), and
every continuous distribution in SciPy's test list through the new distribution
infrastructure, under shifts and scalings, against the old objects and impossible values.

## Result

| Outcome | Round 1 | Round 2 | Round 3 | Total |
| --- | ---: | ---: | ---: | ---: |
| Candidates generated | 21 | 25 | 21 | 67 |
| Queued (meets every bar) | 1 | 4 | 3 | 8 |
| Uncertain (one or more checks missing) | 2 | 1 | 1 | 4 |
| Rejected: already reported upstream | 9 | 3 | 0 | 12 |
| Rejected: harness error | 6 | 9 | 7 | 22 |
| Rejected: fixed on the development build or main | 1 | 3 | 0 | 4 |
| Rejected: documented, by design, or invalid input | 2 | 3 | 5 | 10 |
| Rejected: within tolerance or floating-point noise | 0 | 0 | 3 | 3 |
| Rejected: merged into another item, or under upstream discussion | 0 | 2 | 2 | 4 |

The counts come from `scripts/check.ps1` (`results/check.json`, by round; the round-two
and round-three runs are saved as `results/check-round2.out` and `results/check-round3.out`). Raw runs are in `results/runs/`.
Round one's ONNX Runtime duplicate, found by web search, is now recorded in its
candidate file too.

Round one's yield was low: the trackers of the most popular libraries already hold many
reports from similar automated campaigns. Round two moved to newer or rarely combined
code paths and to relations with exact answers, and queued four findings (three in
scikit-learn, one in SciPy), each with a tested patch. Three real round-two mismatches
were still duplicates, one filed the same morning. Round three queued three more
(TfidfTransformer and SpectralEmbedding in scikit-learn, quadrature-based moments in
SciPy) from 21 candidates; the input-mutation sweep over 228 estimators and 79 metrics
found nothing beyond the OrdinalEncoder bug already queued.

## Limits

- PyTorch, ONNX and the RL libraries were not revisited after round one; pandas and
  polars were not reached.
- ONNX export was tested on the development build with eight examples per operator.
- Microsoft's repositories could not be searched from this PC, so two findings rest on a
  web search instead of a tracker search.
- Patches were tested against copies of the nightly wheels with the patched files
  dropped in, not source builds; the SciPy patch targets main's new file layout, which
  no available nightly has yet.
- Some development fixes landed on main after the newest Windows nightly (NumPy
  25 November, SciPy 16 November); for those, "still on main" rests on reading the source.

## Reproducing

Run `scripts\local.ps1`, then `scripts\check.ps1`. The environments are under `.envs\`
(one release and one development build per library).
