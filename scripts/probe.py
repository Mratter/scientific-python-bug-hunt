"""Probe from inside the target's isolated interpreter."""
import hashlib
import importlib
import importlib.metadata as md
import json
from pathlib import Path
import platform
import subprocess
import sys

name, track = sys.argv[1:]
module = {"stable-baselines3": "stable_baselines3", "scikit-learn": "sklearn"}.get(name, name)
package = importlib.import_module(module)
assert Path(package.__file__).is_relative_to(sys.prefix), package.__file__
dist_name = "onnx-weekly" if (name, track) == ("onnx", "dev") else name
dist = md.distribution(dist_name)
result = {
    "python": platform.python_version(),
    "runtime_version": package.__version__,
    "distribution": dist_name,
    "version": dist.version,
    "record_sha256": hashlib.sha256(dist.read_text("RECORD").encode()).hexdigest(),
    "packages": dict(sorted((p.metadata["Name"], p.version) for p in md.distributions())),
}
direct = dist.read_text("direct_url.json")
if direct:
    source = json.loads(direct)
    if "dir_info" in source:
        checkout = {"gymnasium": "Gymnasium", "h3": "h3-py", "stable-baselines3": "stable-baselines3"}[name]
        repo = Path(__file__).resolve().parents[1] / "vendor" / checkout
        assert repo.as_uri().casefold() == source["url"].casefold(), source["url"]
        result["checkout"] = checkout
        result["checkout_head"] = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    else:
        result["source"] = source
if name in ("numpy", "scipy"):
    result["git_revision"] = package.version.git_revision
if name == "h3":
    result["versions"] = package.versions()
if name == "onnxruntime":
    result["providers"] = package.get_available_providers()
if name == "torch":
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    result["git_revision"] = torch.version.git_version
    result["cuda"] = torch.version.cuda
    result["device"] = torch.cuda.get_device_name(0)
    x = torch.tensor([2, 3], dtype=torch.float32)
    assert torch.equal(x + x, (x.cuda() + x.cuda()).cpu())
    class Double(torch.nn.Module):
        def forward(self, x):
            return x + x
    program = torch.onnx.export(Double(), (x,), dynamo=True, verbose=False)
    proto = program.model_proto
    onnx.checker.check_model(proto)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(proto.SerializeToString(), options, providers=["CPUExecutionProvider"])
    actual, = session.run(None, {session.get_inputs()[0].name: x.numpy()})
    np.testing.assert_array_equal(actual, (x + x).numpy())
    result["smoke"] = "cpu == cuda, eager == ONNX Runtime for float32 [2, 3] + itself"
print(json.dumps(result))
