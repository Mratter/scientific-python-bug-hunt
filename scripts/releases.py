import concurrent.futures
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

TARGETS = ("torch", "onnx", "onnxruntime", "gymnasium", "stable-baselines3",
           "xgboost", "numpy", "h3", "scipy", "scikit-learn")


def release(target):
    url = f"https://pypi.org/pypi/{target}/json"
    data = json.loads(subprocess.check_output(
        ["curl.exe", "-fsSL", "--max-time", "60", url]))
    assert data["info"]["name"].lower() == target
    return target, {"version": data["info"]["version"], "url": url}


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        releases = dict(pool.map(release, TARGETS))
    snapshot = {"as_of": datetime.now(timezone.utc).isoformat(), "releases": releases}
    print(json.dumps(snapshot, indent=2))
