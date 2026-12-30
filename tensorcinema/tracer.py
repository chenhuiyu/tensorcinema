"""PyTorch operation tracer built on TorchDispatchMode.

Intercepts every aten op executed inside the context, snapshots the real
input/output tensors into the IR, and lets execution proceed untouched.
"""
from __future__ import annotations

import functools
import inspect
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from .ir import OpNode, TensorSnapshot, Trace

_KIND_MAP = {
    "matmul": "matmul", "mm": "matmul", "bmm": "matmul", "addmm": "matmul",
    "mv": "matmul", "dot": "matmul", "linear": "matmul",
    "t": "transpose", "transpose": "transpose", "permute": "transpose",
    "softmax": "softmax", "_softmax": "softmax", "log_softmax": "softmax",
    "relu": "activation", "gelu": "activation", "sigmoid": "activation",
    "tanh": "activation", "silu": "activation",
    "add": "elementwise", "sub": "elementwise", "mul": "elementwise",
    "div": "elementwise", "pow": "elementwise", "rsqrt": "elementwise",
    "mean": "reduction", "sum": "reduction", "var": "reduction",
    "view": "reshape", "reshape": "reshape", "squeeze": "reshape",
    "unsqueeze": "reshape", "expand": "reshape", "contiguous": "reshape",
    "clone": "reshape", "cat": "reshape", "stack": "reshape",
    "embedding": "embedding", "index": "indexing", "select": "indexing",
    "slice": "indexing", "gather": "indexing",
    "layer_norm": "norm", "native_layer_norm": "norm",
    "expand": "reshape", "_unsafe_view": "reshape",
    "nll_loss_forward": "loss", "nll_loss_backward": "gradient",
    "_log_softmax_backward_data": "gradient",
    "threshold_backward": "gradient", "relu_backward": "gradient",
    "batch_norm": "norm", "group_norm": "norm",
}

_TITLES = {
    "matmul": "Matrix multiply", "mm": "Matrix multiply",
    "bmm": "Batched matrix multiply", "addmm": "Linear (xWᵀ + b)",
    "linear": "Linear layer",
    "t": "Transpose", "transpose": "Transpose", "permute": "Permute axes",
    "softmax": "Softmax", "_softmax": "Softmax",
    "relu": "ReLU", "gelu": "GELU", "sigmoid": "Sigmoid", "tanh": "Tanh",
    "add": "Add", "sub": "Subtract", "mul": "Multiply", "div": "Divide",
    "mean": "Mean", "sum": "Sum", "var": "Variance",
    "view": "Reshape (view)", "reshape": "Reshape",
    "embedding": "Embedding lookup", "layer_norm": "LayerNorm",
    "expand": "Expand (broadcast view)", "_unsafe_view": "Reshape (view)",
    "log_softmax": "Log-softmax", "_log_softmax": "Log-softmax", "nll_loss_forward": "Cross-entropy loss",
    "nll_loss_backward": "Loss backward (dL/dlogits)",
    "_log_softmax_backward_data": "Log-softmax backward",
    "threshold_backward": "ReLU backward (gate)",
    "native_layer_norm": "LayerNorm",
}

_NOTES = {
    "matmul": "C[i,j] = Σₖ A[i,k]·B[k,j] — every output cell is a dot product of a row and a column.",
    "transpose": "Axes swap; no values change, only how they are indexed.",
    "softmax": "exp(xᵢ) / Σⱼ exp(xⱼ) along the last axis — each row becomes a probability distribution summing to 1.",
    "activation": "Applied element by element; shape is preserved.",
    "elementwise": "Applied element by element (with broadcasting).",
    "reduction": "Collapses an axis into a summary statistic.",
    "reshape": "Same data, new shape metadata.",
    "norm": "Normalizes activations to stabilize training.",
    "loss": "A scalar: how wrong the prediction is. Backward starts here.",
    "gradient": "Backward pass: gradients flow opposite to activations, transposes turn shapes around.",
    "embedding": "Looks up rows of the embedding table by token id.",
}

# Book-keeping ops that add noise without teaching anything.
_SKIP = {
    "empty", "empty_like", "zeros", "ones", "full", "arange",
    "randn", "rand", "randint", "normal_", "uniform_", "bernoulli",
    "detach", "alias", "lift_fresh", "_local_scalar_dense", "ones_like",
    "is_same_size", "sym_size", "size", "stride", "dim",
}


def _base(op_name: str) -> str:
    # "aten.mm.default" / "aten::mm" -> "mm"
    parts = op_name.replace("::", ".").split(".")
    return parts[1] if len(parts) > 1 and parts[0] == "aten" else parts[0]


def _classify(op_name: str) -> tuple[str, str]:
    base = _base(op_name)
    return _KIND_MAP.get(base, "other"), _TITLES.get(base, base.replace("_", " ").title())


def _collect_tensors(obj: Any, out: list[Any]) -> None:
    import torch

    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_tensors(v, out)


class _DispatchTracer:
    """TorchDispatchMode subclass, built lazily so importing this module
    does not require torch."""

    def __new__(cls, trace_obj: Trace):
        from torch.utils._python_dispatch import TorchDispatchMode

        class _Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                result = func(*args, **kwargs)
                op_name = str(func)
                base = _base(op_name)
                if base not in _SKIP:
                    kind, title = _classify(op_name)
                    in_tensors: list[Any] = []
                    _collect_tensors(args, in_tensors)
                    _collect_tensors(list(kwargs.values()), in_tensors)
                    out_tensors: list[Any] = []
                    _collect_tensors(result, out_tensors)
                    scalars = {
                        f"arg{i}": a
                        for i, a in enumerate(args)
                        if isinstance(a, (int, float, bool))
                    }
                    scalars.update(
                        {k: v for k, v in kwargs.items()
                         if isinstance(v, (int, float, bool, str))}
                    )
                    idx = len(trace_obj.nodes)
                    trace_obj.nodes.append(
                        OpNode(
                            index=idx,
                            op=op_name,
                            kind=kind,
                            title=title,
                            inputs=[
                                TensorSnapshot.from_tensor(f"in{j}", t)
                                for j, t in enumerate(in_tensors)
                            ],
                            outputs=[
                                TensorSnapshot.from_tensor(f"out{j}", t)
                                for j, t in enumerate(out_tensors)
                            ],
                            scalars=scalars,
                            note=_NOTES.get(kind, ""),
                        )
                    )
                return result

        return _Mode()


@contextmanager
def trace(title: str = "TensorCinema") -> Iterator[Trace]:
    """Trace every PyTorch op executed in the block.

    >>> with trace("attention") as t:
    ...     y = attention(q, k, v)
    >>> t.export_html("attention.html")
    """
    tr = Trace(title=title)
    mode = _DispatchTracer(tr)
    with mode:
        yield tr


def visualize(
    fn: Callable | None = None,
    *,
    output: str | None = None,
    title: str | None = None,
    gif: str | None = None,
):
    """Decorator: run the function for real, trace it, export the movie.

    >>> @visualize(output="attention.html", gif="attention.gif")
    ... def attention(q, k, v): ...
    """

    def deco(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            name = title or func.__name__.replace("_", " ").title()
            with trace(name) as tr:
                result = func(*args, **kwargs)
            try:
                tr.source = inspect.getsource(func)
            except (OSError, TypeError):
                pass
            wrapper.last_trace = tr  # type: ignore[attr-defined]
            if output:
                tr.export_html(output)
            if gif:
                tr.export_gif(gif)
            return result

        wrapper.last_trace = None  # type: ignore[attr-defined]
        return wrapper

    return deco(fn) if fn is not None else deco
