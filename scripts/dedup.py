"""Capture issue/PR and recent commit searches from GitHub's read-only REST API."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode


def search(repo, kind, terms):
    query = f"repo:{repo} {terms}"
    suffix = "issues" if kind == "issues" else "commits"
    if kind == "commits":
        since = (datetime.now(timezone.utc) - timedelta(days=365)).date()
        query += f" committer-date:>={since}"
    rows = []
    page = 1
    while True:
        url = "https://api.github.com/search/" + suffix + "?" + urlencode(
            dict(q=query, per_page=100, page=page))
        cmd = ["curl.exe", "-fsSL", "--retry", "2", "--max-time", "30", url]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode:
            return dict(query=query, kind=kind, url=url, error=res.stderr.decode(errors="replace").strip())
        data = json.loads(res.stdout)
        for item in data["items"]:
            title = item["title"] if kind == "issues" else item["commit"]["message"].splitlines()[0]
            rows.append(dict(title=title, url=item["html_url"]))
        if data["incomplete_results"] or len(rows) >= data["total_count"] or page == 10:
            return dict(query=query, kind=kind, url=url, total=data["total_count"],
                        complete=not data["incomplete_results"] and len(rows) == data["total_count"], matches=rows)
        page += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("output", type=Path)
    parser.add_argument("--issues", nargs="+", required=True)
    parser.add_argument("--commits", nargs="+", required=True)
    args = parser.parse_args()
    searches = [search(args.repo, kind, q) for kind in ("issues", "commits") for q in getattr(args, kind)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(), searches=searches),
                                      indent=2) + "\n", encoding="utf-8")
    for s in searches:
        print(s["query"], s.get("total", s.get("error")))
    raise SystemExit(int(any(not s.get("complete") for s in searches)))
