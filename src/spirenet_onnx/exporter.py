"""Single-state export for SpireAdvisor. All custom lowerings emit standard ONNX."""

import math
import warnings
from contextlib import contextmanager

import numpy as np
import onnx
import torch
from onnx import TensorProto as T
from onnx import helper, numpy_helper
from torch.nn import functional as F
from torch.onnx.symbolic_helper import _get_const

OPSET = 18
AXES = {name: {0: "M"} for name in ("types", "raw", "rel", "dest")}
AXES.update(
    edges={0: "E"},
    tok_mask={1: "T"},
    act_mask={1: "A"},
    kid_mask={0: "K"},
    var_mask={0: "V"},
    logits={1: "A"},
)
HEADS = ("logits", "value", "value_logits", "pwin_logit", "floors_pred", "hp_pred")


class Wrapper(torch.nn.Module):
    def __init__(self, net, batch):
        super().__init__()
        self.net = net
        self.keys = list(batch)
        results = net(batch)
        self.heads = [k for k in HEADS if k in results]
        if not {"value", "logits"} <= set(results):
            raise ValueError("Missing SpireNet outputs")

    def forward(self, *args):
        result = self.net(dict(zip(self.keys, args, strict=True)))
        return tuple(result[k] for k in self.heads)


def _index_add(g, x, dim, index, src, alpha):
    # The stock lowering loses updates when multiple children share a parent.
    if _get_const(dim, "i", "dim") != 0 or _get_const(alpha, "i", "alpha") != 1:
        raise ValueError("Unsupported index_add")
    axes = g.op("Constant", value_t=torch.tensor([1]))
    return g.op("ScatterND", x, g.op("Unsqueeze", index, axes), src, reduction_s="add")


def _scatter(g, x, dim, index, src, reduce, include):
    if not _get_const(include, "b", "include_self"):
        raise ValueError("scatter_reduce requires include_self")
    mode = {"amax": "max", "amin": "min", "sum": "add"}[
        _get_const(reduce, "s", "reduce")
    ]
    return g.op(
        "ScatterElements",
        x,
        index,
        src,
        axis_i=_get_const(dim, "i", "dim"),
        reduction_s=mode,
    )


def _or(g, x, y):
    if x.type().scalarType() == "Bool":
        return g.op("Or", x, y)
    return g.op("BitwiseOr", x, g.op("CastLike", y, x))


def _not(g, x):
    # Fool stores the three melodies in an integer bit field.
    return g.op("Not" if x.type().scalarType() == "Bool" else "BitwiseNot", x)


@contextmanager
def _operators():
    handlers = {
        "index_add": _index_add,
        "scatter_reduce": _scatter,
        "__or_": _or,
        "bitwise_or": _or,
        "bitwise_not": _not,
    }
    for op, fn in handlers.items():
        torch.onnx.register_custom_op_symbolic("aten::" + op, fn, OPSET)
    try:
        yield
    finally:
        for op in handlers:
            torch.onnx.unregister_custom_op_symbolic("aten::" + op, OPSET)


class TraceOps(torch.overrides.TorchFunctionMode):
    """Local decompositions, without mutating the reference network or torch functions."""

    def __init__(self, net):
        super().__init__()
        self.scale_after_dot = net.config.fool_control_v1

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        name = func.__name__
        if name in {
            "__and__",
            "__or__",
            "bitwise_and",
            "bitwise_or",
            "__rand__",
            "__ror__",
        }:
            args = tuple(torch.tensor(a) if isinstance(a, bool) else a for a in args)
        if name == "scatter_" and len(args) == 4 and isinstance(args[3], bool):
            args = (
                *args[:3],
                torch.full_like(args[2], int(args[3]), dtype=args[0].dtype),
            )
        if name == "unfold":
            x, dim, size, step = args
            if step != 1:
                raise ValueError("Unexpected sliding window stride")
            return torch.stack(
                [x.narrow(dim, i, x.shape[dim] - size + 1) for i in range(size)], -1
            )
        if func is F.scaled_dot_product_attention and self.scale_after_dot:
            # Use the score scaling order of CPU flash attention for Fool.
            # The default symbolic scales Q and K separately before multiplication.
            if set(kw) != {"attn_mask"} or kw["attn_mask"].dtype != torch.bool:
                raise ValueError("Unsupported attention mask or parameters")
            q, k, v = args
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
            scores = scores.masked_fill(~kw["attn_mask"], float("-inf"))
            return scores.softmax(-1) @ v
        if func is F.embedding_bag:
            x, table = args[:2]
            if kw.get("mode") != "sum" or kw.get("padding_idx") != 0 or x.ndim != 2:
                raise ValueError("Unexpected embedding bag layout")
            return (table[x] * (x != 0).unsqueeze(-1)).sum(1)
        if name == "repeat_interleave":
            # Both consumers repeat the one state vector along axis zero.
            x, count = args[:2]
            if x.shape[0] != 1 or (len(args) > 2 and args[2] != 0):
                raise ValueError("Expected a single state")
            return x.expand(count, *x.shape[1:])
        if name == "__setitem__" and isinstance(args[1], tuple):
            x, key, v = args
            # Explicitly broadcast tactical map features. The implicit copy_ path
            # records trace-time token count as a constant [T, 6] reshape.
            if key == (slice(None), slice(0, 6)) and v.shape[1] == 1:
                args = (x, key, v.expand(-1, 6))
        return func(*args, **kw)


def _widen(tensor):
    if tensor.data_type == T.INT16:
        array = numpy_helper.to_array(tensor).astype(np.int32)
        tensor.CopyFrom(numpy_helper.from_array(array, tensor.name))


def _portable(model):
    # ORT CPU cannot execute Where with short payloads. Keep the source value
    # range but use INT32 at the Android boundary and throughout the graph.
    graph = onnx.shape_inference.infer_shapes(model).graph
    types = {
        v.name: v.type.tensor_type.elem_type for v in [*graph.value_info, *graph.output]
    }
    for v in graph.input:
        if v.type.tensor_type.elem_type == T.INT16:
            v.type.tensor_type.elem_type = T.INT32
    for t in graph.initializer:
        _widen(t)
    nodes = []
    for n in graph.node:
        for attr in n.attribute:
            if attr.type == onnx.AttributeProto.TENSOR:
                _widen(attr.t)
            if attr.name == "to" and attr.i == T.INT16:
                attr.i = T.INT32
        if n.op_type == "Where" and types.get(n.output[0]) == T.BOOL:
            c, a, b = n.input
            out = n.output[0]
            nodes.extend(
                [
                    helper.make_node("Not", [c], [out + "_not"]),
                    helper.make_node("And", [c, a], [out + "_yes"]),
                    helper.make_node("And", [out + "_not", b], [out + "_no"]),
                    helper.make_node("Or", [out + "_yes", out + "_no"], [out]),
                ]
            )
        else:
            nodes.append(n)
    del graph.value_info[:]
    del graph.node[:]
    graph.node.extend(nodes)
    model.graph.CopyFrom(graph)
    return model


def _deduplicate(graph):
    """Share identical pure expressions, especially the many constants and slices."""
    seen, aliases, kept = {}, {}, []
    public = {v.name for v in graph.output}
    for n in graph.node:
        for i, key in enumerate(n.input):
            if key in aliases:
                n.input[i] = aliases[key]
        if (
            n.op_type
            in {
                "Constant",
                "Shape",
                "Gather",
                "Cast",
                "Slice",
                "Unsqueeze",
                "Concat",
                "Reshape",
                "Expand",
                "ConstantOfShape",
                "Equal",
                "And",
                "Or",
                "Not",
                "Greater",
                "Less",
                "Where",
            }
            and n.output[0] not in public
        ):
            signature = (
                n.op_type,
                tuple(n.input),
                tuple(a.SerializeToString() for a in n.attribute),
            )
            if signature in seen:
                aliases[n.output[0]] = seen[signature]
                continue
            seen[signature] = n.output[0]
        kept.append(n)
    del graph.node[:]
    graph.node.extend(kept)


def export(net, example, path):
    wrapped = Wrapper(net, example).eval()
    with _operators(), warnings.catch_warnings(), TraceOps(net):
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        # Torch 2.10's TorchScript path exposes operator symbolics for index_add
        # and scatter_reduce and can preserve the variable padded row counts.
        torch.onnx.export(
            wrapped,
            tuple(example.values()),
            str(path),
            dynamo=False,
            input_names=wrapped.keys,
            output_names=wrapped.heads,
            opset_version=OPSET,
            dynamic_axes=AXES,
            external_data=False,
        )
    model = _portable(onnx.load(path))
    _deduplicate(model.graph)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return model.ir_version
