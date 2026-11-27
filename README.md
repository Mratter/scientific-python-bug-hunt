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
ONNX export), h3 and XGBoost.

## Result

| Outcome | Count |
| --- | ---: |
| Candidates generated | 21 |
| Queued (meets every bar) | 1 |
| Uncertain (one or more checks missing) | 2 |
| Rejected: already reported upstream | 9 |
| Rejected: harness error | 6 |
| Rejected: fixed on the development build | 1 |
| Rejected: documented behaviour | 1 |
| Rejected: invalid input | 1 |

The counts come from `scripts/check.ps1` (`results/check.json`), plus one duplicate found
afterwards by web search; raw runs are in `results/runs/`.

The honest headline is that yield was low. The trackers of the most popular libraries
already contain many reports from similar automated campaigns, so most real mismatches
turned out to be known. One finding, in NumPy, is new as far as 27 recorded searches can
tell.

## Limits

- Round one only; SciPy and scikit-learn were not tested.
- ONNX export was tested on the development build with eight examples per operator.
- Microsoft's repositories could not be searched from this PC, so two findings rest on a
  web search instead of a tracker search.
- No fix patches were written.

## Reproducing

Run `scripts\local.ps1`, then `scripts\check.ps1`. The environments are under `.envs\`
(one release and one development build per library).
