"""Quick recheck of the eight queued findings against upstream main (read-only)."""
import re
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
QUEUE = Path(__file__).resolve().parents[1] / "queue"
SINCE = "2026-11-26T00:00:00Z"
SK, SP, NP = "scikit-learn/scikit-learn", "scipy/scipy", "numpy/numpy"

FINDINGS = [
    (1, SK, "scikit-learn/simpleimputer-constant-sparse-drops-feature", None),
    (2, SK, "scikit-learn/ordinalencoder-inverse-transform-mutates-input", None),
    (3, SK, "scikit-learn/tfidf-idf-counts-explicit-zeros", None),
    (4, SK, "scikit-learn/spectralembedding-sparse-fit-overwrites-affinity", None),
    (5, SP, "scipy/quadrature-moments-miss-mass-far-from-origin",
     ("scipy/stats/_univariate_distribution/_core.py", r"ignore the status", "status")),
    (6, SP, "scipy/uniform-central-moments-cancellation", None),
    (7, NP, "numpy/strings-case-truncation",
     ("numpy/_core/strings.py", r"_vec_string\(\s*a_arr,\s*a_arr\.dtype,\s*'upper'", "'upper'")),
    (8, SK, "scikit-learn/hinge-loss-binary-ignores-labels", None),
]

SEARCHES = [
    (1, SK, "SimpleImputer sparse"), (2, SK, "OrdinalEncoder inverse_transform"),
    (3, SK, "TfidfTransformer"), (4, SK, "SpectralEmbedding"),
    (5, SP, "quadrature moment"), (5, SP, "order_statistic mean"),
    (6, SP, "Uniform moment"), (6, SP, "Uniform kurtosis"),
    (7, NP, "strings upper"), (7, NP, "np.strings"), (8, SK, "hinge_loss"),
]


def gh(*args):
    run = subprocess.run(["gh", *args], capture_output=True, text=True, encoding="utf-8")
    return (run.stdout, None) if run.returncode == 0 else (None, run.stderr.strip()[:200])


def source(repo, path):
    return gh("api", f"repos/{repo}/contents/{path}", "-H", "Accept: application/vnd.github.raw")


def commits(repo, path):
    out, err = gh("api", "-X", "GET", f"repos/{repo}/commits", "-f", f"path={path}", "-f", f"since={SINCE}",
                  "--jq", r'.[] | "\(.sha[0:7]) \(.commit.committer.date[0:10]) \(.commit.message | split("\n")[0])"')
    return err if err else (out.strip().splitlines() or [])


def patch_files(patch):
    files, current = {}, None
    for line in patch.read_text(encoding="utf-8").splitlines():
        if line.startswith("diff --git"):
            current = line.split(" b/")[-1]
            files[current] = ([], [])
        elif current and line.startswith("-") and not line.startswith("---"):
            files[current][0].append(line[1:].strip())
        elif current and line.startswith("+") and not line.startswith("+++"):
            files[current][1].append(line[1:].strip())
    return {name: lines for name, lines in files.items() if "/tests/" not in name}


for number, repo, folder, marker in FINDINGS:
    print(f"== {number}. {folder}")
    if marker:
        targets = {marker[0]: None}
    else:
        targets = patch_files(QUEUE / folder / "fix.patch")
    for path, lines in targets.items():
        text, err = source(repo, path)
        if err:
            print(f"   {path}: COULD NOT FETCH ({err})")
            continue
        have = {line.strip() for line in text.splitlines()}
        if marker:
            found = re.search(marker[1], text)
            print(f"   {path}: buggy marker {'STILL PRESENT' if found else 'NOT FOUND'}")
            if not found:
                for line in [l.strip() for l in text.splitlines() if marker[2] in l][:8]:
                    print("      |", line[:150])
        else:
            removed = [l for l in lines[0] if l]
            added = [l for l in lines[1] if len(l) > 12]
            old_there = sum(l in have for l in removed)
            new_there = sum(l in have for l in added)
            verdict = "UNCHANGED (buggy lines on main)" if old_there == len(removed) and new_there < max(1, len(added)) else "CHANGED, LOOK"
            print(f"   {path}: {verdict}; buggy lines present {old_there}/{len(removed)}, our fix lines present {new_there}/{len(added)}")
        log = commits(repo, path)
        if isinstance(log, str):
            print("   commits: COULD NOT LIST", log)
        else:
            print(f"   commits to this file since 26 Nov: {len(log)}")
            for row in log[:6]:
                print("      -", row[:140])

print("\n== New issues and pull requests since 25 Nov")
for number, repo, words in SEARCHES:
    out, err = gh("api", "-X", "GET", "search/issues", "-f", f"q=repo:{repo} {words} created:>2026-11-25",
                  "-f", "per_page=8", "--jq", r'.items[] | "#\(.number) \(.state) \(.created_at[0:10]) \(.title)"')
    rows = [err] if err else out.strip().splitlines()
    print(f"-- {number}. {repo.split('/')[1]}: {words!r}: {len(rows) if not err else 'error'}")
    for row in rows[:8]:
        print("     ", row[:150])
