"""Build the two weight-free ONNX operations used for CUDA reference search."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


def build(shortlist):
    def matrix(name, dims):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)

    inputs = [matrix("queries", ["Q", "D"]), matrix("refs", ["R", "D"])]
    nodes = []
    right = "refs"
    if shortlist:
        inputs.append(
            helper.make_tensor_value_info("indices", TensorProto.INT64, ["K"])
        )
        nodes.append(
            helper.make_node("Gather", ["refs", "indices"], ["selected"], axis=0)
        )
        right = "selected"
    nodes.append(helper.make_node("Gemm", ["queries", right], ["scores"], transB=1))
    name = "shortlist" if shortlist else "similarity"
    graph = helper.make_graph(
        nodes, name, inputs, [matrix("scores", ["Q", "K" if shortlist else "R"])]
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )
    onnx.checker.check_model(model)
    onnx.save(
        model,
        Path(__file__).resolve().parents[1]
        / "src/iconlens/detection"
        / (name + ".onnx"),
    )


if __name__ == "__main__":
    build(False)
    build(True)
