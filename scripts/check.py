"""Check target imports and recompute campaign tallies from the evidence tree."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from releases import TARGETS


ROOT = Path(__file__).resolve().parents[1]


def inspect(target, track, release):
    exe = ROOT / ".envs" / f"{target}-{track}" / "Scripts/python.exe"
    if not exe.exists():
        return {"status": "missing interpreter"}
    try:
        run = subprocess.run([exe, "-B", ROOT / "scripts/probe.py", target, track],
                             capture_output=True, encoding="utf-8", errors="replace", timeout=90)
    except subprocess.TimeoutExpired:
        return {"status": "probe timed out"}
    if run.returncode:
        return {"status": "probe failed", "exit_code": run.returncode,
                "reason": (run.stderr or run.stdout).strip().splitlines()[-1:]}
    record = json.loads(run.stdout.splitlines()[-1])
    if track == "release" and record["version"].split("+")[0] != release:
        return {**record, "status": "release differs from PyPI snapshot"}
    if track == "dev" and not (record.get("checkout_head") or "dev" in record["version"]):
        return {**record, "status": "missing evidence of a development build"}
    return {**record, "status": "passed"}


def tally():
    rows = [json.loads(p.read_text(encoding="utf-8-sig")) for p in sorted((ROOT / "results/candidates").glob("*.json"))]
    incomplete = []
    counts = Counter(row["status"] for row in rows)
    assert set(counts) <= {"queued", "uncertain", "security", "rejected"}, counts
    for row in rows:
        if row["status"] == "rejected":
            assert row["reason"]
        else:
            folder = row["library"] if row["status"] == "queued" else "_" + row["status"]
            directory = ROOT / "queue" / folder / row["id"]
            assert directory.is_dir(), directory
            if row["status"] == "queued":
                # report.txt stands in for report.md where the agent's file tool refused .md files
                missing = [f for f in ("report.md", "repro.py", "versions.json", "dedup.json")
                           if not (directory / f).is_file()
                           and not (f == "report.md" and (directory / "report.txt").is_file())]
                if missing:
                    incomplete.append(dict(id=row["id"], missing=missing))
    assert len({row["id"] for row in rows}) == len(rows)
    return {"generated": len(rows), **{k: counts[k] for k in ("queued", "uncertain", "security", "rejected")},
            "rejected_by_reason": dict(Counter(r["reason"] for r in rows if r["status"] == "rejected")),
            "by_library": {lib: dict(Counter(r["status"] for r in rows if r["library"] == lib))
                           for lib in sorted({r["library"] for r in rows})},
            "by_round": {n: {"generated": sum(r.get("round", 1) == n for r in rows),
                             **dict(Counter(r["status"] for r in rows if r.get("round", 1) == n)),
                             "rejected_by_reason": dict(Counter(r["reason"] for r in rows
                                                                if r.get("round", 1) == n
                                                                and r["status"] == "rejected"))}
                         for n in sorted({r.get("round", 1) for r in rows})},
            "queue_incomplete": incomplete}


if __name__ == "__main__":
    catalog = json.loads((ROOT / "results/releases.json").read_text())
    matrix = {f"{target}-{track}": inspect(target, track, catalog["releases"][target]["version"])
              for target in TARGETS for track in ("release", "dev")}
    result = {"checked_at": datetime.now(timezone.utc).isoformat(),
              "release_snapshot": catalog["as_of"],
              "environments_passed": sum(v["status"] == "passed" for v in matrix.values()),
              "environments_expected": len(matrix), "candidates": tally(), "environments": matrix}
    dest = ROOT / "results/check.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temp.replace(dest)
    print(json.dumps({k: v for k, v in result.items() if k != "environments"}, indent=2))
    for key, value in matrix.items():
        if value["status"] != "passed":
            print(key, value["status"], *value.get("reason", []))
    sys.exit(int(result["environments_passed"] != len(matrix)))
