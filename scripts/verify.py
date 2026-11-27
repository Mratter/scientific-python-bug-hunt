"""Run a standalone repro.py in the release and dev interpreters and record the evidence.

    python scripts/verify.py <env-target> <folder-with-repro.py> [--env OTHER-TARGET ...]

Convention: repro.py prints its pinned versions first, exits 1 (AssertionError) while the bug
is present and 0 once it is fixed. The folder receives versions.json with both runs.
`reproduces_on_both` is true only when every track exits with the assertion failure.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def run(env, repro):
    exe = ROOT / ".envs" / env / "Scripts/python.exe"
    # -I: isolated mode, so nothing from the harness or the folder leaks into the run.
    proc = subprocess.run([str(exe), "-I", "-B", str(repro)], capture_output=True, text=True,
                          errors="replace", timeout=600, cwd=repro.parent,
                          env={k: v for k, v in os.environ.items() if not k.startswith("PYTHON")})
    tail = proc.stderr.strip().splitlines()[-3:]
    return dict(env=env, exit_code=proc.returncode, stdout=proc.stdout.strip().splitlines()[-40:],
                stderr_tail=tail, assertion=any(l.startswith("AssertionError") for l in tail))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target")
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    repro = (a.folder / "repro.py").resolve()
    runs = [run(f"{a.target}-{track}", repro) for track in ("release", "dev")]
    out = dict(at=datetime.now(timezone.utc).isoformat(), repro=str(repro.relative_to(ROOT)), runs=runs,
               reproduces_on_both=all(r["exit_code"] == 1 and r["assertion"] for r in runs))
    (a.folder / "versions.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for r in runs:
        print(r["env"], r["exit_code"], *(r["stdout"][:3]), *r["stderr_tail"][-1:], sep="\n  ")
    print("reproduces_on_both:", out["reproduces_on_both"])
    raise SystemExit(0 if out["reproduces_on_both"] else 1)
