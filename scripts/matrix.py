"""Version-matrix runner: run a target's properties in its release and dev interpreters.

    python scripts/matrix.py <target> [<target> ...] [--suite NAME] [--only SUBSTRING]

A case module `scripts/cases_<suite>.py` defines `properties()`, yielding either
`(name, axes, check)` for an exhaustive grid (axes ordered simplest first) or
`(name, test)` for a Hypothesis @given test, which shrinks its own failures.
Each track writes results/runs/<suite>-<track>.json; the pair is summarised in
results/runs/<suite>-matrix.json with every failure signature and the tracks it appears on.
Tracks run one after the other, one worker process each.
"""
import argparse
import importlib
import itertools
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))


def emit(event, **data):
    print("CASE " + json.dumps(dict(event=event, **data), default=str), flush=True)


def exercise(name, axes, check):
    """Grid property. Keep the first and the simplest failing input of each failure site."""
    cases = list(itertools.product(*axes))
    failures = {}
    for case in reversed(cases):
        emit("input", name=name, case=case)
        try:
            check(*case)
        except Exception as exc:
            from harness import first_line, site
            key = (site(exc), type(exc).__name__)
            first = failures.get(key, {}).get("first", case)
            failures[key] = dict(site=key[0], first=first, minimal=case,
                                 error=[type(exc).__name__, first_line(exc)])
    emit("result", name=name, kind="grid", examples=len(cases), failures=list(failures.values()))


def worker(suite, only):
    import importlib.metadata as md
    from harness import run_hypothesis
    emit("environment", python=sys.version.split()[0], packages={
        p.metadata["Name"]: p.version for p in md.distributions()})
    module = importlib.import_module("cases_" + suite.replace("-", "_"))
    for item in module.properties():
        name = item[0]
        if only and not any(o in name for o in only.split(",")):
            continue
        if len(item) == 3:
            exercise(*item)
        else:
            emit("input", name=name, case="hypothesis")
            out = run_hypothesis(item[1])
            failures = [] if out["passed"] else [dict(site=out["site"], error=out["error"], minimal=out["minimal"])]
            emit("result", name=name, kind="hypothesis", failures=failures, skipped=out.get("skipped"))


def run(target, track, suite, only, timeout):
    crash_dir = ROOT / "queue/_crashes"
    if list(crash_dir.glob(f"{suite}-*/input.json")):
        raise SystemExit(f"See {crash_dir} before scheduling this suite again")
    exe = ROOT / ".envs" / f"{target}-{track}/Scripts/python.exe"
    command = [str(exe), "-B", __file__, "--worker", suite] + (["--only", only] if only else [])
    env = dict(os.environ, BH_TRACK=f"{suite}-{track}")
    try:
        proc = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=timeout,
                              env=env, cwd=ROOT)
        stdout, code, stderr = proc.stdout, proc.returncode, proc.stderr
    except subprocess.TimeoutExpired as exc:
        stdout, code, stderr = (exc.stdout or b"").decode(errors="replace"), "timeout", ""
    rows = [json.loads(line[5:]) for line in stdout.splitlines() if line.startswith("CASE ")]
    summary = dict(target=target, track=track, suite=suite, only=only, at=datetime.now(timezone.utc).isoformat(),
                   exit_code=code, environment=next((r for r in rows if r["event"] == "environment"), {}),
                   properties=[r for r in rows if r["event"] == "result"])
    if code:
        last = next((r for r in reversed(rows) if r["event"] == "input"), None)
        summary["last_input"] = last
        if code != "timeout" and (code < 0 or code >= 0x80000000):
            # Interpreter crash: record the input only. No further analysis by design.
            folder = crash_dir / f"{suite}-{track}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "input.json").write_text(json.dumps(dict(input=last, exit_code=code), indent=2))
        else:
            summary["error"] = stderr.strip().splitlines()[-10:]
    tag = suite + (f"-{only}" if only else "")
    # Keep every failing property's output in its own timestamped file, so later reruns
    # after harness fixes cannot overwrite the evidence behind a candidate.
    stamp = summary["at"].replace(":", "").replace("-", "")[:15]
    for prop in summary["properties"]:
        if prop["failures"]:
            safe = re.sub(r"[^A-Za-z0-9_.#()+-]", "_", prop["name"])[:120]  # ':' would make an NTFS stream
            keep = ROOT / f"results/runs/failures/{suite}-{safe}-{track}-{stamp}.json"
            keep.parent.mkdir(parents=True, exist_ok=True)
            keep.write_text(json.dumps(dict(target=target, track=track, suite=suite, at=summary["at"],
                                            environment_python=summary["environment"].get("python"),
                                            versions={k: v for k, v in summary["environment"].get(
                                                "packages", {}).items()
                                                if k.lower() in ("numpy", "scipy", "scikit-learn")},
                                            property=prop), indent=2) + "\n", encoding="utf-8")
    path = ROOT / f"results/runs/{tag}-{track}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".tmp").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    path.with_suffix(".tmp").replace(path)
    print(target, track, [(r["name"], len(r["failures"])) for r in summary["properties"]],
          summary.get("error", ""), flush=True)
    return summary


def compare(target, suite, only, summaries):
    """Failure signatures and the tracks on which each appears (the 'both builds' bar)."""
    seen = {}
    for s in summaries:
        for prop in s["properties"]:
            for f in prop["failures"]:
                key = f"{prop['name']} | {f['error'][0]} | {f['site']}"
                seen.setdefault(key, dict(property=prop["name"], error=f["error"], tracks={}))
                seen[key]["tracks"][s["track"]] = f.get("minimal")
    versions = {s["track"]: s["environment"].get("packages", {}).get(
        {"stable-baselines3": "stable_baselines3"}.get(target, target), None) for s in summaries}
    out = dict(target=target, suite=suite, only=only, at=datetime.now(timezone.utc).isoformat(),
               versions=versions, properties=sorted({p["name"] for s in summaries for p in s["properties"]}),
               exit_codes={s["track"]: s["exit_code"] for s in summaries},
               failures=[dict(signature=k, both=set(v["tracks"]) == {"release", "dev"}, **v)
                         for k, v in sorted(seen.items())])
    tag = suite + (f"-{only}" if only else "")
    (ROOT / f"results/runs/{tag}-matrix.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for f in out["failures"]:
        print("  ", "BOTH" if f["both"] else "ONE ", f["signature"], "::", f["error"][1][:120])
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        only = sys.argv[4] if len(sys.argv) > 4 else None
        worker(sys.argv[2], only)
        raise SystemExit(0)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("targets", nargs="+")
    p.add_argument("--suite", help="case module suffix (default: the target name)")
    p.add_argument("--only", help="run only properties whose name contains this (comma = any of)")
    p.add_argument("--timeout", type=int, default=900)
    a = p.parse_args()
    bad = 0
    for target in a.targets:
        suite = a.suite or target
        summaries = [run(target, track, suite, a.only, a.timeout) for track in ("release", "dev")]
        compare(target, suite, a.only, summaries)
        bad |= any(s["exit_code"] for s in summaries)
    sys.exit(int(bad))
