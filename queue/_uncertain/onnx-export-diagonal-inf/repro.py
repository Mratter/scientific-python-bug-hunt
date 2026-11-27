import contextlib
import io
import sys
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import onnxscript
import torch

warnings.filterwarnings("ignore")
print("python", sys.version.split()[0], "torch", torch.__version__, "onnxscript", onnxscript.__version__,
      "onnx", onnx.__version__, "onnxruntime", ort.__version__)


class Trace(torch.nn.Module):
    def forward(self, x):
        return torch.trace(x)


class Diagonal(torch.nn.Module):
    def forward(self, x):
        return torch.diagonal(x)


# The infinity is off the diagonal, so neither result depends on it.
x = torch.tensor([[1.0, 2.0], [float("inf"), 4.0]])
bad = []
for module in (Trace(), Diagonal()):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        program = torch.onnx.export(module, (x,), dynamo=True)
    model = program.model_proto
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    got = session.run(None, {model.graph.input[0].name: x.numpy()})[0]
    expected = module(x).numpy()
    print(type(module).__name__, "eager", expected.tolist(), "onnx", got.tolist(),
          "nodes", [n.op_type for n in model.graph.node])
    if not np.array_equal(got, expected, equal_nan=True):
        bad.append(type(module).__name__)

assert not bad, f"{bad}: an off-diagonal inf turns the exported result into NaN"
