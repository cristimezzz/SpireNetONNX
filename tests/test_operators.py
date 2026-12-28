from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import torch

from spirenet_onnx.exporter import OPSET, TraceOps, _operators, _portable


class Aggregation(torch.nn.Module):
    def forward(self, tokens, owners, features, bits):
        combined = tokens.index_add(0, owners, features)
        maxes = tokens.scatter_reduce(
            0, owners, features, reduce="amax", include_self=True
        )
        return combined, maxes, ~bits & 7, torch.where(bits > 0, bits > 1, bits == 0)


def test_owner_reduction_and_integer_complement(tmp_path):
    model = Aggregation().eval()
    args = (
        torch.zeros(4),
        torch.tensor([0, 0, 0, 1]),
        torch.tensor([1.0, 3.0, 5.0, 9.0]),
        torch.tensor([0, 1, 2, 7]),
    )
    with _operators():
        torch.onnx.export(
            model,
            args,
            str(tmp_path / "ops.onnx"),
            dynamo=False,
            opset_version=OPSET,
            input_names=["tokens", "owners", "features", "bits"],
        )
    graph = _portable(onnx.load(tmp_path / "ops.onnx"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        graph.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    values = session.run(
        None,
        {
            inp.name: x.numpy()
            for inp, x in zip(session.get_inputs(), args, strict=True)
        },
    )
    for result, ref in zip(values, model(*args), strict=True):
        np.testing.assert_array_equal(result, ref.numpy())


def test_masked_attention():
    model = SimpleNamespace(config=SimpleNamespace(fool_control_v1=True))
    generator = torch.Generator().manual_seed(724)
    q, k, v = torch.randn(3, 1, 8, 7, 48, generator=generator)
    mask = torch.tensor([True] * 5 + [False] * 2).view(1, 1, 1, 7)
    fn = torch.nn.functional.scaled_dot_product_attention
    expected = fn(q, k, v, attn_mask=mask)
    with TraceOps(model):
        result = fn(q, k, v, attn_mask=mask)
    torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-5)
