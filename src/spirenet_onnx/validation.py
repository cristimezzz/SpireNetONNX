"""Independent PyTorch/ORT comparison, including action legality."""

import logging

import numpy as np
import onnxruntime as ort
import torch

from .adapters.samples import combat_batches, probe
from .exporter import TraceOps, Wrapper

log = logging.getLogger(__name__)
ATOL = 1e-5
RTOL = 1e-4


def compare(name, ref, got):
    if got.shape != ref.shape or got.dtype != ref.dtype:
        raise ValueError(f"{name}: {got.shape}/{got.dtype} != {ref.shape}/{ref.dtype}")
    if name == "logits":
        if not np.array_equal(np.isneginf(ref), np.isneginf(got)):
            raise ValueError("logits: illegal action mask differs")
        if not np.isfinite(ref).any():
            raise ValueError("logits: no valid action")
    mask = ~np.isneginf(ref) if name == "logits" else np.ones_like(ref, dtype=bool)
    x, y = ref[mask].astype(np.float64), got[mask].astype(np.float64)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError(f"{name}: unexpected NaN or infinity")
    delta = np.abs(x - y)
    ratio = delta / (ATOL + RTOL * np.abs(x))
    if ratio.max(initial=0) > 1:
        k = ratio.argmax()
        pos = np.argwhere(mask)[k].tolist()
        raise ValueError(f"{name}{pos}: expected {x[k]}, got {y[k]}, error {delta[k]}")
    return {
        "max_abs": float(delta.max(initial=0)),
        "max_tolerance_fraction": float(ratio.max(initial=0)),
    }


def ranking(ref, got):
    a, b = int(ref.argmax()), int(got.argmax())
    return {
        "torch_top": a,
        "onnx_top": b,
        "warning": a != b,
        "scores": [
            {"action": k, "torch": float(ref[0, k]), "onnx": float(got[0, k])}
            for k in sorted({a, b})
        ],
    }


@torch.no_grad()
def validate(model, path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.log_severity_level = 3
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    inputs = [x.name for x in session.get_inputs()]
    outputs = [x.name for x in session.get_outputs()]
    max_abs = 0.0
    batches = [probe(model, i) for i in range(4)]
    batches.extend(combat_batches(model))
    for i, batch in enumerate(batches):
        try:
            ref = model.net(batch)
            wrapper = Wrapper(model.net, batch).eval()
            with TraceOps(model.net):
                check = wrapper(*batch.values())
            for name, tensor in zip(wrapper.heads, check, strict=True):
                compare(name, ref[name].numpy(), tensor.numpy())
            feed = {
                k: (
                    batch[k].int() if batch[k].dtype == torch.int16 else batch[k]
                ).numpy()
                for k in inputs
            }
            if set(outputs) != set(wrapper.heads):
                raise ValueError(f"Unexpected output names: {list(outputs)}")
            result = dict(zip(outputs, session.run(None, feed), strict=True))
            for name, got in result.items():
                error = compare(name, ref[name].numpy(), got)
                max_abs = max(max_abs, error["max_abs"])
            top = ranking(ref["logits"].numpy(), result["logits"])
            if top["warning"]:
                log.warning("Sample %d changed top action: %s", i, top["scores"])
        except Exception as exc:
            raise ValueError(f"sample {i}: {exc}") from exc
    return max_abs
