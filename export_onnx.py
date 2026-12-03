"""Export the checkpoint to ONNX with half-precision weights for the browser demo."""

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from vgg13char.model import VGG13Small

OUT = "docs/model/vgg13_chars_fp16.onnx"


def main():
    model = VGG13Small().eval()
    model.load_state_dict(torch.load("models/vgg13_chars.pth", map_location="cpu", weights_only=True))
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), OUT, input_names=["image"],
                      output_names=["logits"], opset_version=17, dynamo=False)

    # Store large weights as float16 and cast back at load time: half the download.
    proto = onnx.load(OUT)
    casts = []
    for init in list(proto.graph.initializer):
        array = numpy_helper.to_array(init)
        if init.data_type != TensorProto.FLOAT or array.size < 1024:
            continue
        name = init.name
        init.CopyFrom(numpy_helper.from_array(array.astype(np.float16), name + "_fp16"))
        casts.append(helper.make_node("Cast", [name + "_fp16"], [name], to=TensorProto.FLOAT))
    nodes = casts + list(proto.graph.node)
    del proto.graph.node[:]
    proto.graph.node.extend(nodes)
    onnx.checker.check_model(proto)
    onnx.save(proto, OUT)


if __name__ == "__main__":
    main()
