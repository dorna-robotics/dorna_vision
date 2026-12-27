"""
A trained TensorRT model -> the file that ships in dorna_vision/model/:

    python3 tools/ship_model.py best.pkl dorna_vision/model/hand.pkl

The same pickle with its weights stored as FP16, half the size (GitHub
refuses a file over 100 MB; an RF-DETR is about 115). For a model whose
engine runs at FP16 anyway (meta["precision"]), which RF-DETR's does.
Commit the new file: every unit gets it, and builds its engine, with its
next upgrade.
"""
import pickle
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

BIG = 1024      # numbers in a weight worth halving


def halve(onnx_bytes):
    model = onnx.load_from_string(onnx_bytes)
    graph, casts = model.graph, []
    for w in graph.initializer:
        if w.data_type != TensorProto.FLOAT or np.prod(w.dims) < BIG:
            continue
        a = numpy_helper.to_array(w)
        half = a.astype(np.float16)
        if not np.isfinite(half).all():
            raise ValueError("%s: a weight does not fit FP16" % w.name)
        name = w.name
        w.CopyFrom(numpy_helper.from_array(half, name + "_fp16"))
        casts.append(helper.make_node("Cast", [name + "_fp16"], [name], name=name + "_cast", to=TensorProto.FLOAT))
    nodes = casts + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    return model.SerializeToString()


if __name__ == "__main__":
    source, target = sys.argv[1:]
    with open(source, "rb") as f:
        data = pickle.load(f)
    if data["meta"]["precision"] != "fp16":
        raise SystemExit("%s: its engine runs at %s, not fp16" % (source, data["meta"]["precision"]))
    before = len(data["onnx"])
    data["onnx"] = halve(data["onnx"])
    with open(target, "wb") as f:
        pickle.dump(data, f)
    print("%s: %.0f MB -> %.0f MB" % (target, before / 1e6, len(data["onnx"]) / 1e6))
