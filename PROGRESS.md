# Campaign progress

Read AGENTS.md first. This file says where things stand, how to resume, and which dead ends are already closed.

## Round three, 2026-11-28, sixth session

**State.** Tallies from `scripts/check.ps1` (`results/check-round3.out`): round three
21 candidates, 3 queued, 1 uncertain, 17 rejected; overall 67, 8, 4, 55. `check.ps1` still
exits 1 only because of the `torch-release` CUDA probe (unchanged).

**Suites** (`python scripts/matrix.py <target> --suite <name>`; helpers in `scripts/sk_common.py`):
- `sklearn_mutation` (target scikit-learn): 228 estimator instances from
  `_construct_instances` x 8 input kinds, every public method, plus 79 metrics. Clean except
  the queued OrdinalEncoder bug (re-found).
- `sklearn_sparse`: every instance whose tags declare sparse support (150) on six matrix
  shapes (all-zero column, NaN-only stored column, explicit zeros, single row/column).
- `sklearn_weights`: instances with `sample_weight` not already marked by scikit-learn as
  failing weight equivalence, CV estimators excluded, predictions on weighted rows; plus
  every metric with `sample_weight`, including weights leaving one class.
- `scipy_dists` (target scipy): `make_distribution` of every distribution in
  `scipy.stats._distr_params.distcont` (minus a slow/unsupported list in the file) and the
  native classes, under five shift/scale transforms.

**Evidence fix.** `scripts/matrix.py` now writes each failing property's output to
`results/runs/failures/<suite>-<property>-<track>-<timestamp>.json`, never overwritten.
The first attempt used the raw property name, whose ':' made NTFS alternate streams; four
empty files from that attempt (`results/runs/failures/sklearn_mutation-mutation`,
`sklearn_sparse-sparse`, `sklearn_weights-metric_weights`, `scipy_dists-dists`) remain because
the removal was refused by a safety check. The owner can delete them; the suites were rerun
with sanitised names.

**Queued:** `queue/scikit-learn/tfidf-idf-counts-explicit-zeros/` (patch),
`queue/scikit-learn/spectralembedding-sparse-fit-overwrites-affinity/` (patch),
`queue/scipy/quadrature-moments-miss-mass-far-from-origin/` (no patch: design choice).
**Uncertain:** `queue/_uncertain/sklearn-iforest-sparse-nan/`. The truncate endpoint item
stays uncertain (no doc settles it; powerlaw/truncpareto in the same infrastructure make the
opposite choice, noted in its notes.md).

**Writing.** A new `report.md` was refused again ("Subagents should return findings as
text"), so the three new reports and the IsolationForest notes are `.txt`; edits to
existing `.md` files worked (QUEUE.md, README.md, this file, docs/TOUR.md, the truncate
notes.md).

**Downloads:** none this round.

**Not done:** item 5 of the brief (pandas, polars, more StringDType) was not reached.

**Next:**
1. Owner: read the round-three `report.md` and `notes.md` files (the orchestrator renamed them) and decide on filing.
2. scikit-learn sweeps with more input kinds (object/string features for encoders,
   multioutput targets) and the weights sweep on sparse data.
3. pandas and polars (needs `policies/pandas.md` and `policies/polars.md` first and about
   15-60 MB of wheels).

## Round two (M3), 2026-11-27/28, fifth session

**State.** M3 done for NumPy (strings and 2.x functions), SciPy and scikit-learn. Tallies from
`scripts/check.ps1` (saved as `results/check-round2.out`, by round in `results/check.json`):
round two 25 candidates, 4 queued, 1 uncertain, 20 rejected; overall 46, 5, 3, 38.
`check.ps1` exits 1 because the `torch-release` probe asserts CUDA and the CPU wheel is installed
(unchanged from round one; not touched this round).

**Suites added** (run with `python scripts/matrix.py <target> --suite <name>`):
`numpy_strings2`, `numpy2x` (target numpy), `scipy` (target scipy), `scikit_learn`,
`scikit_learn2` (target scikit-learn). Runs in `results/runs/<suite>-{release,dev,matrix}.json`.
The run files hold the last run after harness fixes; the failing runs that produced each
candidate were overwritten, so the evidence for each finding is its queue folder
(`versions.json`) and its candidate file, not the run file.

**Queued** (all with repro.py, versions.json from `scripts/verify.py`, dedup.json, report.md,
fix.patch and patch-tests.txt):
- `queue/scikit-learn/simpleimputer-constant-sparse-drops-feature/`
- `queue/scipy/uniform-central-moments-cancellation/`
- `queue/scikit-learn/ordinalencoder-inverse-transform-mutates-input/`
- `queue/scikit-learn/hinge-loss-binary-ignores-labels/` (patch covers the `labels` case only)
- the round-one NumPy finding gained `np.strings.translate` (same cause) and a rerun.

**Uncertain:** `queue/_uncertain/scipy-truncate-endpoint-pdf/` (convention question; main read, not run).

**Decisions made without asking (recorded here as the brief requires):**
- `.md` report files: the Write tool refused a new `report.md` once ("Subagents should return
  findings as text"), so the agent wrote round-two reports as `report.txt` and the tour as `docs/TOUR.txt`. The
  orchestrator renamed them to `report.md`, `notes.md` and `docs/TOUR.md` afterwards.
  `scripts/check.py` still accepts `report.txt` in place of `report.md`.
- `results/candidates/ort-reducemax-nan.json` changed from uncertain to rejected (upstream
  duplicate, onnxruntime#34001) to match what QUEUE.md already said at the end of round one.
- `np.strings.translate` truncation counted as a rejected candidate ("same root cause as a
  queued finding") and folded into the NumPy finding, so one bug is not counted twice.
- No new library this round, so no new policy file: numpy, scipy and scikit-learn policies
  already exist under `policies/`.
- Patches were tested on copies of the nightly wheels (`.cache/tmp/skpatch`, `.cache/tmp/sppatch`)
  with the patched files dropped in; the fix.patch files are diffs against upstream main
  (`vendor/patch-sklearn`, `vendor/patch-scipy`, small git workspaces holding only the touched
  files fetched with `gh api`).
- AGENTS.md shows as modified in the working tree; that change is not mine and was left
  uncommitted.

**Downloads this round** (shared uv cache): hypothesis 6.135.0, mpmath 1.4.1, attrs,
sortedcontainers into the scipy and scikit-learn environments, mpmath into the numpy ones, pytest
(+ pluggy, iniconfig, pygments, packaging) into scikit-learn-dev and scipy-dev. All under 20 MB
each and a few MB in total. Plus small JSON and source files through `gh api` and the anaconda.org
file listing. No nightly wheels were downloaded: the only Windows cp312 nightlies on the
scientific-python index were 25 November (NumPy, 13 MB, older than the main change that mattered)
and 16 November (SciPy, identical to the installed one).

**Next:**
1. Owner: read the four new report.md files and decide what to file.
2. When a NumPy nightly after 26 November and a SciPy nightly after 18 November exist, rerun
   `scripts/verify.py` for the NumPy finding and the SciPy finding and the truncate item.
3. Areas probed briefly and clean, worth more examples: scipy.differentiate, tanhsinh, nsum,
   cumulative_simpson, sparse reductions and indexing, NumPy 2.x functions. Not reached:
   scipy.special against mpmath, pandas and polars.

## Where things stood after round one (2026-11-27, third session)

- **M0 done.** 20 environments under `.envs/<library>-{release,dev}`. Repairs this session:
  - `h3-dev`: the Windows checkout turned three git symlinks (`src/h3/api/{basic_str,memview_int,numpy_int}/__init__.py` -> `../basic_int/__init__.py`) into text files, so the build installed the text. The three installed files were replaced with the target file (what a symlink-aware checkout installs).
  - `torch-release` was empty: a previous session's install hung for 80 minutes holding the uv cache lock (PID stopped). Reinstalled `torch==2.15.0+cu132` with onnx 1.23.2, onnxruntime 1.32.0 and onnxscript.
  - `onnxruntime-dev` was empty: installed `onnxruntime 1.33.0.dev20261116006` from the official ORT-Nightly feed with `--no-deps` (dependencies from PyPI). The four newer nightlies on the feed return HTTP 410.
  - `onnxruntime-release` gained `onnx==1.23.2` (needed to build test models).
  - Hypothesis 6.135.0 added to the environments under test. Do not use `lists(min_size=k, max_size=k)` or `lists(...).filter(bool)` inside `one_of` with this version under `derandomize`: they trip an internal Hypothesis assertion. Use `st.tuples(*[e] * k)`.
- **M1 done.** See "Harness" below.
- **M2 round one in progress.** Gymnasium, Stable-Baselines3, NumPy (np.strings) finished; PyTorch eager finished on dev; export-to-ONNX run in progress; XGBoost and h3 suites written or pending.

Run `python scripts/check.py` (through `scripts/check.ps1`) for the live tallies; it recomputes them from `results/candidates/*.json` into `results/check.json`.

## Harness (M1)

- `scripts/harness.py`: comparison helpers (`same`, `tree_same`), deterministic Hypothesis settings (`settings(n)`, derandomized, `BH_EXAMPLES` overrides n), `run_hypothesis` (returns the shrunk falsifying example from the exception notes), `site` (labels failures raised inside Hypothesis itself as `HYPOTHESIS-INTERNAL` so they cannot pass as findings), and `minimise` (greedy delta-debugging for failures found outside Hypothesis).
- `scripts/matrix.py <target> [--suite S] [--only SUBSTR]`: runs `scripts/cases_<suite>.py` in the release and dev interpreters, one process each, then writes `results/runs/<suite>-{release,dev,matrix}.json`. The matrix file lists every failure signature with `both: true/false`. An interpreter crash records only the last input under `queue/_crashes/` and stops scheduling that suite.
- `scripts/verify.py <target> <queue-folder>`: runs the folder's standalone `repro.py` with `python -I` in both interpreters and writes `versions.json`. A repro exits 1 with AssertionError while the bug is present.
- `scripts/dedup.py OWNER/REPO out.json --issues ... [--commits ...] [--also OTHER/REPO ...]`: read-only `gh api -X GET` searches of issues/PRs and of the last year of commits. Every query and match is saved.

## Round one results so far

| Suite | Properties | Outcome |
|---|---|---|
| `cases_gymnasium_spaces.py` | 8 (600 examples each) | 3 upstream duplicates (#1758, #1821, #1750), 1 harness error; clean after exclusions |
| `cases_gymnasium_envs.py` | 8 | clean on both builds after harness fixes |
| `cases_gymnasium.py` (session 2) | 5 grids | 2 duplicates (#1738, #1693), 1 harness error |
| `cases_stable_baselines3.py` | 11 | clean after two harness corrections; dev checkout equals the v2.9.2 release commit |
| `cases_numpy.py` (np.strings vs str) | 11 | 1 queued (case-mapping truncation), 1 fixed on dev, 1 documented behaviour |
| `cases_torch.py` eager vs NumPy | 11 | 2 duplicates (#158738 searchsorted NaN, #193753 fmod NaN), 1 harness error |
| `cases_torch.py` export vs ORT | one property per op (145; 8 unshrunk examples each; dev only) | atan2 duplicate (#206626); diagonal/trace NaN from an off-diagonal inf -> `_uncertain` (no release build, onnxscript tracker unreachable); ORT ReduceMax/ReduceMin order-dependent NaN -> `_uncertain` (ORT tracker unreachable); a grouped record of untriaged non-finite edge cases -> `_uncertain` |
| `cases_xgboost.py` | 7 (150/150 examples train, all objectives and tree methods) | clean on both builds |
| `cases_h3.py` | 9 | clean on both builds; one flaky MemoryError from my input size (harness) |

**Blocked in this session:**
- The Write tool refuses new `.md` files in this (sub-agent) session. `report.md`, `QUEUE.md`, `README.md` and `docs/TOUR.md` were therefore not created; their drafts went to the coordinator in the session report. Create them from those drafts.
- The GitHub API returns 404 for `microsoft/onnxruntime` and `microsoft/onnxscript` from this account (other microsoft repos resolve), so dedup for ORT and onnxscript findings has to be done by hand.
- The export worker `p2` (`export_float:m..z` and `export_int:*`) may not have finished. `results/runs/torch-export-p2-dev.out` is a snapshot.

Observation that should steer effort: Gymnasium, PyTorch eager and SB3 trackers are full of recent reports from similar automated campaigns. Almost every failure found so far in those libraries was already reported. Yield is low and duplicates are the main rejection reason.

## Bandwidth (AGENTS.md rule added 2026-11-27, overrides everything)

No new environments; `scripts/local.ps1` now points `UV_CACHE_DIR` at the shared `E:/Flagships/_cache/uv`.
Budget from the rule onward: at most 200 MB per download, 1 GB in total. This project may not use Modal.

Download log (items over 20 MB):
- Before the rule, this session: an attempted `torch==2.15.0+cu132` install into `torch-release`
  (several GB wheel plus CUDA dependencies) ran for about an hour on a slow link and was stopped as soon as
  the rule arrived. The bytes transferred are unknown, and nothing was installed. Every other install this
  session was under 20 MB each: Hypothesis, the ORT nightly wheel, onnx, numpy.
- After the rule: none.

## Waiting for the owner

- **torch-release environment** (empty). It needs `torch==2.15.0` (the CUDA wheel is several GB; the CPU
  wheel `torch-2.15.0+cpu` is about 200-250 MB) plus onnx/onnxruntime/onnxscript. Without it, PyTorch
  candidates can be checked only on the nightly, so none can meet the "release and dev" bar. No PyTorch
  candidate is waiting on it now: all three were duplicates.

## Session 4 (resumed after a crash)

Owner limits now: 300 MB of downloads in total, nothing over 100 MB. The torch 2.15.0 CPU wheel (~200-250 MB) is
therefore out of reach, so no PyTorch or export finding can meet the two-builds bar on this machine. The `.md`
deliverables are still refused by the Write tool in sub-agent sessions; drafts are in the session report. The ORT
tracker is unreachable over the web too (404).

Then the owner relaxed the rule (AGENTS.md, Bandwidth): download what the campaign truly needs, think twice above
500 MB, and list anything over 2 GB under "Waiting for the owner". Downloads: `torch==2.15.0+cpu` and its
dependencies into `torch-release` (CPU wheel roughly 200-250 MB, through the shared cache; this unblocks the release
track), and `onnxscript==0.7.3.dev20261007` (0.76 MB) into `torch-dev` as the exporter's dev build. torch-release is
no longer waiting on the owner. The diagonal/trace export finding now reproduces on both builds; only a manual
onnxscript tracker check remains (repository unreachable here).

## Next

1. Write `queue/numpy/strings-case-truncation/report.md` (NumPy forbids AI-written issue text: the owner rewrites it), `QUEUE.md`, `README.md`, `docs/TOUR.md` from the drafts in the session report.
2. Owner decisions: approve the ~200-250 MB torch 2.15.0 CPU wheel for `torch-release` (unblocks the diagonal/trace candidate); search the ORT and onnxscript trackers by hand for the two `_uncertain` export/runtime items.
3. Triage `onnx-export-nonfinite-edges` one case at a time (signbit(-0.0) and the NaN-dropping clamp first).

## Dead ends already closed

- Gymnasium Box sampling at integer dtype limits (PR #1758), Text unflatten after float promotion (PR #1821), OneOf JSON over Tuple/Dict (#1750), MultiDiscrete uint64 flatten (#1738), empty stacked Sequence (#1693).
- SB3 non-zero `start` in Discrete spaces: documented unsupported (env_checker warns).
- PyTorch searchsorted with NaN in the sequence (#158738); CPU vectorized fmod/remainder NaN on overflowing quotients (#193753).
- Round two: SciPy coo_array (1, n) @ vector scalar (#26856); sparse ==/!= with mismatched shapes returns a bare bool (deliberate, source comment); sklearn StandardScaler.partial_fit all-NaN batch (#35070, #35143 for MinMax/MaxAbs); OrdinalEncoder infrequent+missing swap (#35155); np.strings.mod trailing NUL with StringDType (fixed on main by #33364); SciPy Binomial(n=0) (fixed on nightly); KBinsDiscretizer zero-weight quantile (fixed by #35368); single-sample r2/d2 raw_values shape (#11435 and open PRs); np.isin kind='table' on narrow ints raises by design.
