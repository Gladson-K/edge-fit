"""Small sample models for demos and tests."""
import numpy as np
from onnx import TensorProto, helper, numpy_helper, save


def _w(name, *shape):
    rng = np.random.default_rng(0)
    return numpy_helper.from_array(rng.standard_normal(shape).astype(np.float32) * 0.1, name)


def make_cnn(path, dynamic_batch=False):
    n = "N" if dynamic_batch else 1
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [n, 3, 32, 32])
    y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [n, 10])
    nodes = [
        helper.make_node("Conv", ["input", "cw", "cb"], ["c1"], name="conv1", pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"], name="relu1"),
        helper.make_node("GlobalAveragePool", ["r1"], ["g1"], name="gap"),
        helper.make_node("Flatten", ["g1"], ["f1"], name="flatten", axis=1),
        helper.make_node("Gemm", ["f1", "fw", "fb"], ["logits"], name="fc", transB=1),
    ]
    inits = [_w("cw", 8, 3, 3, 3), _w("cb", 8), _w("fw", 10, 8), _w("fb", 10)]
    g = helper.make_graph(nodes, "cnn", [x], [y], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    save(m, str(path))
    return path


def make_transformer_block(path):
    x = helper.make_tensor_value_info("tokens", TensorProto.FLOAT, ["batch", 16, 64])
    y = helper.make_tensor_value_info("out", TensorProto.FLOAT, ["batch", 16, 64])
    nodes = [
        helper.make_node("LayerNormalization", ["tokens", "ln_s", "ln_b"], ["h"], name="ln", axis=-1),
        helper.make_node("MatMul", ["h", "wq"], ["q"], name="q_proj"),
        helper.make_node("MatMul", ["h", "wk"], ["k"], name="k_proj"),
        helper.make_node("MatMul", ["h", "wv"], ["v"], name="v_proj"),
        helper.make_node("Transpose", ["k"], ["kt"], name="k_t", perm=[0, 2, 1]),
        helper.make_node("MatMul", ["q", "kt"], ["s"], name="scores"),
        helper.make_node("Softmax", ["s"], ["p"], name="softmax", axis=-1),
        helper.make_node("MatMul", ["p", "v"], ["a"], name="context"),
        helper.make_node("Erf", ["a"], ["e"], name="erf_act"),
        helper.make_node("Add", ["a", "e"], ["out"], name="residual"),
    ]
    inits = [_w("ln_s", 64), _w("ln_b", 64), _w("wq", 64, 64), _w("wk", 64, 64), _w("wv", 64, 64)]
    g = helper.make_graph(nodes, "attn", [x], [y], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    save(m, str(path))
    return path
