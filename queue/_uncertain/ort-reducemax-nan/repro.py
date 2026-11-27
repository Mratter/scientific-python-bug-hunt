import sys

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator
import onnxruntime as ort

print("python", sys.version.split()[0], "numpy", np.__version__, "onnx", onnx.__version__,
      "onnxruntime", ort.__version__)

x = np.array([[0.0, np.nan], [np.nan, 0.0], [1.0, 2.0]], dtype=np.float32)
bad = []
for op, ref in (("ReduceMax", np.max), ("ReduceMin", np.min)):
    node = helper.make_node(op, ["x", "axes"], ["y"], keepdims=0)
    graph = helper.make_graph(
        [node], "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [3])],
        [helper.make_tensor("axes", TensorProto.INT64, [1], [1])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    onnx.checker.check_model(model)
    got = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    reference = ReferenceEvaluator(model).run(None, {"x": x})[0]
    print(f"{op}: onnxruntime {got.tolist()}  onnx.reference {reference.tolist()}  numpy {ref(x, axis=1).tolist()}")
    # Rows [0, nan] and [nan, 0] hold the same values; the result must not depend on their order.
    if not np.array_equal(got, reference, equal_nan=True):
        bad.append(op)

assert not bad, f"{bad}: NaN is dropped when it is not the first element of the reduced axis"
