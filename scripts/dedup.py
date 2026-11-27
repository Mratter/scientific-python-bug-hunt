"""Read-only duplicate search: upstream issues/PRs and recent commits through `gh api` GET.

    python scripts/dedup.py OWNER/REPO results/searches/<id>.json --issues "terms" ... --commits "terms" ...

Only GET requests are made (search/issues and search/commits). Nothing is written upstream.
Every query, its total and its matches are saved, so the search record can be audited.
Pass --also OWNER/REPO to repeat the issue searches in a related repository (for example
the exporter and the runtime for an ONNX finding).
"""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import time


def gh_get(endpoint, params):
    cmd = ["gh", "api", "-X", "GET", endpoint]
    for k, v in params.items():
        cmd += ["-f", f"{k}={v}"]
    err = ""
    for attempt in range(3):
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        except subprocess.TimeoutExpired:
            err = "gh api timed out after 60 s"
            continue
        if res.returncode == 0:
            return json.loads(res.stdout), None
        err = res.stderr.strip()[-300:]
        time.sleep(20 * (attempt + 1))  # search API: 30 requests per minute when signed in
    return None, err


def search(repo, kind, terms):
    query = f"repo:{repo} {terms}"
    if kind == "commits":
        since = (datetime.now(timezone.utc) - timedelta(days=365)).date()
        query += f" committer-date:>={since}"
    rows, page = [], 1
    while True:
        data, err = gh_get(f"search/{kind}", dict(q=query, per_page=100, page=page))
        if err:
            return dict(query=query, kind=kind, error=err)
        for item in data["items"]:
            if kind == "issues":
                rows.append(dict(title=item["title"], url=item["html_url"], state=item["state"]))
            else:
                rows.append(dict(title=item["commit"]["message"].splitlines()[0], url=item["html_url"]))
        if data["incomplete_results"] or len(rows) >= data["total_count"] or page == 3:
            return dict(query=query, kind=kind, total=data["total_count"],
                        complete=not data["incomplete_results"] and len(rows) == data["total_count"],
                        matches=rows)
        page += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo")
    parser.add_argument("output", type=Path)
    parser.add_argument("--issues", nargs="+", required=True)
    parser.add_argument("--commits", nargs="*", default=[])
    parser.add_argument("--also", nargs="*", default=[], help="related repositories for the issue searches")
    args = parser.parse_args()
    searches = [search(r, "issues", q) for r in [args.repo, *args.also] for q in args.issues]
    searches += [search(args.repo, "commits", q) for q in args.commits]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(), searches=searches),
                                      indent=2) + "\n", encoding="utf-8")
    for s in searches:
        print(s["query"], s.get("total", s.get("error")))
        for m in s.get("matches", [])[:8]:
            print("    ", m.get("state", "commit"), m["title"][:110], m["url"])
    raise SystemExit(int(any("error" in s for s in searches)))
