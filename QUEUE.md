# Queue

Findings from the campaign, ranked. Nothing here has been filed. The owner decides what to
file and writes it in their own words where a project requires that.

Tallies (from `scripts/check.ps1`, in `results/check.json`): 21 candidates generated,
1 queued, 2 uncertain, 18 rejected (9 already reported upstream, 6 harness errors, 1 fixed
on the development build, 1 documented behaviour, 1 invalid input).

## 1. NumPy: `np.strings` case functions silently truncate (queued)

- **Folder:** `queue/numpy/strings-case-truncation/`
- **What is wrong:** `np.strings.upper`, `lower`, `swapcase`, `capitalize` and `title`
  return a truncated result when the case mapping changes the string's length and the
  array has a fixed-width `str_` dtype. `np.strings.upper(np.array(['ß']))` returns
  `['S']`; Python's `'ß'.upper()` is `'SS'`. No error or warning.
- **Why it counts:** the docstrings say the functions call `str.upper` (and so on)
  element-wise. Widening the dtype first (`'U5'`) gives the right answer, so the cause is
  the output width, not the mapping.
- **Evidence:** reproduced on NumPy 2.5.5 and on main (`dbc9d8f`) by the agent, and
  again on 2.5.5 by the orchestrator. 27 tracker searches recorded in `dedup.json` found
  no existing report.
- **Confidence:** medium-high that it is real and unreported. Impact is low to moderate:
  silent text corruption for a small set of characters.
- **No patch:** whether to widen the output or document the truncation is NumPy's design
  decision.
- **Policy:** NumPy does not allow AI-generated issue or pull-request text. The owner
  writes the issue themselves from the notes in the folder. A pull request must disclose
  AI use and its role.

## 2. onnxscript: exported `trace` and `diagonal` return NaN with an infinite off-diagonal element (uncertain, one check short)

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

## 3. ONNX export edge cases at NaN, infinity and negative zero (uncertain, not triaged)

- **Folder:** `queue/_uncertain/onnx-export-nonfinite-edges/`
- A group of export mismatches (`signbit(-0.0)`, a clamp that drops NaN, floor-divide by
  infinity and others), seen on the nightly only and not yet checked one by one. Several
  similar reports already exist upstream, so expect duplicates.

## Rejected after review

- **ONNX Runtime ReduceMax and ReduceMin dropping NaN** (`queue/_uncertain/ort-reducemax-nan/`):
  already reported upstream as microsoft/onnxruntime issue 34001, with a fix proposed in
  pull request 34016. Duplicate.

## What the campaign showed

Gymnasium, Stable-Baselines3 and PyTorch came up clean or duplicate: their trackers
already hold many reports from similar automated testing campaigns, and duplicates were
the main reason candidates were rejected. Low yield is the honest result here.
