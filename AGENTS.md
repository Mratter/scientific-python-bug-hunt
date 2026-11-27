# Brief: find real bugs in the open-source ML stack

## What this is

A testing campaign that finds real, previously unreported bugs in widely used open-source
machine-learning and scientific Python libraries, using differential, metamorphic and
property-based testing. Its output is a local queue of verified, minimal, deduplicated
bug reports, each with a reproduction script and, where the fix is clear, a candidate
patch tested against the upstream test suite.

**Nothing is posted by you.** The owner reads every report and decides what to file under
their own name. Your job ends at the local queue.

The owner's earlier project verified a NumPy autograd framework against PyTorch. This
campaign turns that comparison around: it uses agreement between independent
implementations to find where the mature ones are wrong.

## The bar

A false or duplicate report costs maintainers time and costs the owner credibility, so
precision matters more than count. Fifteen airtight reports beat a hundred doubtful ones.
A candidate enters the queue only when all of these hold:

- It reproduces on the latest release **and** on the current nightly or main branch.
- The reproduction is minimal: one short script, no harness imports, pinned versions
  printed at the top.
- It is not documented behaviour, not a documented unsupported combination, and not
  floating-point noise within the tolerance the library documents.
- A read-only search of the upstream issue tracker and recent commits found no existing
  report or fix. Record the searches made.
- You can state what the correct behaviour is and why (the specification, the docs, the
  mathematics, or agreement among other implementations).

Anything short of that goes in `queue/_uncertain/` with a note on what is missing.

**Correctness only.** This campaign looks for wrong results and for behaviour that
contradicts the documentation. It is not security research. Do not look for, analyse or
try to trigger memory-safety problems or anything exploitable, and do not write about how
a finding could be misused. If a test happens to crash the interpreter, record the input
and the fact in `queue/_crashes/`, do no further analysis, and move on. The owner decides
what to do with those.

## Targets

Start with the libraries the owner has already used in their own projects, then widen by
yield:

- PyTorch on CPU and on the local RTX 3050 (CPU against CUDA is a differential pair), and
  the PyTorch to ONNX export path checked against ONNX Runtime.
- Gymnasium and Stable-Baselines3.
- XGBoost, NumPy, h3-py.
- Then SciPy, scikit-learn and others where the first rounds suggest bugs are findable.

## Methods

- **Differential:** the same computation across implementations, devices, dtypes and
  execution modes (CPU against CUDA, eager against compiled or exported, float32 against
  float64, batched against unbatched, library against a NumPy reference).
- **Metamorphic:** properties that must hold without knowing the right answer:
  round-trips through save/load and export/import, permutation and batching invariance,
  seeding determinism, a sampled value belonging to its declared space, a wrapper's
  declared observation space matching the observations it returns, vectorized
  environments matching single ones.
- **Documentation against behaviour:** what the docstring promises at the edges (empty
  inputs, zero-dimensional inputs, NaN and infinity, extreme sizes, non-contiguous
  memory, negative strides, unusual dtypes) against what happens.
- **Property-based generation** with shrinking, so failures arrive nearly minimal.

## Milestones

- **M0 Setup.** One isolated environment per library with both the latest release and
  the nightly or main build. For each project write `policies/<library>.md`: how they
  want bugs reported, their contribution rules, any policy on AI-assisted contributions,
  and whether a contributor agreement is required. Quote the source for each.
- **M1 Harness.** The differential, metamorphic and property-based engines, an automatic
  minimizer, a version matrix runner, and a deduplication tool that searches upstream
  issues read-only.
- **M2 Round one** over the first target group. Triage every candidate against the bar.
- **M3 Round two** over the wider group, steering effort toward what is yielding.
- **M4 Queue.** Each accepted finding is `queue/<library>/<id>/` containing `report.md`
  (written the way that project's issue template asks), `repro.py`, the version evidence,
  the deduplication searches, and `fix.patch` when the fix is clear and the relevant
  upstream tests pass with it. `QUEUE.md` indexes everything, ranked by confidence and by
  impact, with one line on why each matters.
- **M5 Write-up.** `README.md` describing the method and the tallies as measured
  (candidates generated, rejected at each bar and why, queued), and `docs/TOUR.md`.

## Patches and reports

- **Patches: use the Ponytail skill.** The smallest change that fully fixes the bug,
  written in the upstream project's own style and conventions, with the regression test
  that project would expect. No drive-by refactors, no new abstractions, no comments that
  explain the obvious.
- **Prose: use the Humanizer skill.** Reports follow that project's issue template and
  read like a careful engineer wrote them: what happens, what should happen, how to
  reproduce it, why it matters. No filler, no headings the template does not ask for.
- **Follow each project's policy.** Where `policies/<library>.md` shows a project asks
  for disclosure of AI assistance, the draft includes that disclosure in the form they
  ask for. Where a project does not accept AI-assisted contributions, say so against
  those findings in `QUEUE.md` and note what the policy still allows (for example a bug
  report without a patch).

## Ground rules

- **Read-only toward the outside world.** No issues, comments, pull requests, forks,
  pushes, emails or posts. Reading issue trackers, docs and source is fine. Clone upstream
  repositories into git-ignored `vendor/` to build nightlies and test patches locally.
- **Numbers are measured.** Tallies come from scripts whose raw output is committed under
  `results/`. Never inflate a count. A rejected candidate stays recorded as rejected.
- **Continuity.** Keep `PROGRESS.md` current: where things stand, what is next, and dead
  ends already tried. Commit in small steps. A new session must be able to resume from
  the repository alone.
- **Shared machine.** Other builds run at the same time on this PC (16 cores, 32 GB RAM,
  one RTX 3050 with 8 GB). Cap parallelism at 6 jobs, keep GPU use short and bounded, and
  keep this project under 30 GB on disk.
- **Installs.** Official installers and registries only (uv, PyPI, conda-forge, the
  projects' own nightly indexes). Use per-library environments, not the system Python.
  Do not change security settings.
- **Other folders are read-only.** Do not modify anything outside this directory.
- **No paid compute.** Do not use Modal or any cloud service for this project.
- **Secrets.** Never print or commit tokens or credentials.
- **The owner has to be able to explain all of it.** `docs/TOUR.md` walks through how the
  harness works, why each queued finding is a real bug, and 25 questions a skeptical
  maintainer or interviewer would ask, with answers.

## Status report

End every session with: the milestone reached, the tallies and the script that produced
them, the three strongest findings in one line each, what is unverified, and the next
three steps.
