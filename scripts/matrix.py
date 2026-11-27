"""Run bounded correctness properties in isolated interpreters. One worker per track."""
import importlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def emit(event, **data):
    print("CASE " + json.dumps(dict(event=event, **data)), flush=True)


def exercise(name, axes, check):
    """Axes are ordered simplest first. Keep the first failure of each kind."""
    cases = list(itertools.product(*axes))
    failures = {}
    for case in reversed(cases):
        emit("input", name=name, case=case)
        try:
            check(*case)
        except Exception as exc:
            key = (type(exc).__name__, str(exc).splitlines()[0] if str(exc) else "")
            # Keep the assertion site stable across inputs with different values.
            tb = exc.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            site = (key[0], Path(tb.tb_frame.f_code.co_filename).name, tb.tb_lineno)
            first = failures.get(site, {}).get("first", case)
            failures[site] = dict(first=first, minimum=case, error=key)
    emit("result", name=name, examples=len(cases), failures=list(failures.values()))


def worker(target):
    import importlib.metadata as md
    emit("environment", python=sys.version.split()[0], packages={
        p.metadata["Name"]: p.version for p in md.distributions()})
    module = importlib.import_module("cases_" + target.replace("-", "_"))
    for name, axes, check in module.properties():
        exercise(name, axes, check)


def run(target, track):
    crash_dir = ROOT / "queue/_crashes"
    if list(crash_dir.glob(f"{target}-*/input.json")):
        raise SystemExit(f"See {crash_dir} before scheduling this target again")
    exe = ROOT / ".envs" / f"{target}-{track}/Scripts/python.exe"
    command = [exe, "-B", __file__, "--worker", target]
    proc = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=300)
    rows = [json.loads(line[5:]) for line in proc.stdout.splitlines() if line.startswith("CASE ")]
    summary = dict(target=target, track=track, at=datetime.now(timezone.utc).isoformat(),
                   exit_code=proc.returncode, environment=next((r for r in rows if r["event"] == "environment"), {}),
                   properties=[r for r in rows if r["event"] == "result"])
    if proc.returncode:
        last = next((r for r in reversed(rows) if r["event"] == "input"), None)
        if proc.returncode < 0 or proc.returncode >= 0x80000000:
            folder = crash_dir / f"{target}-{track}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "input.json").write_text(json.dumps(dict(input=last, exit_code=proc.returncode), indent=2))
        else:
            summary["error"] = proc.stderr.strip().splitlines()[-10:]
    path = ROOT / f"results/runs/{target}-{track}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".tmp").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    path.with_suffix(".tmp").replace(path)
    print(target, track, [(r["name"], r["examples"], len(r["failures"])) for r in summary["properties"]],
          summary.get("error", ""), flush=True)
    return proc.returncode


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        errors = [run(target, track) for target in sys.argv[1:] for track in ("release", "dev")]
        sys.exit(int(any(errors)))
