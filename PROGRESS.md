# Campaign progress

Read AGENTS.md first. This file says where things stand, how to resume, and which dead ends are already closed.

## Where things stand (2026-11-27, third session)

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
| `cases_torch.py` export vs ORT | one property per op (145) | in progress: ReduceMax/ReduceMin NaN (ORT), atan2(+0,-0) (exporter) under triage |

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

## Next

1. Finish triage of the export run (`results/runs/` and the candidate list), with a three-way check against `onnx.reference`.
2. Run `cases_xgboost.py` and write/run an h3 suite (API-variant differential: basic_int vs basic_str vs numpy_int).
3. M4 for queued findings: report.md per project template and policy, `dedup.json`, `versions.json`; then QUEUE.md, README.md tallies, docs/TOUR.md.

## Dead ends already closed

- Gymnasium Box sampling at integer dtype limits (PR #1758), Text unflatten after float promotion (PR #1821), OneOf JSON over Tuple/Dict (#1750), MultiDiscrete uint64 flatten (#1738), empty stacked Sequence (#1693).
- SB3 non-zero `start` in Discrete spaces: documented unsupported (env_checker warns).
- PyTorch searchsorted with NaN in the sequence (#158738); CPU vectorized fmod/remainder NaN on overflowing quotients (#193753).
