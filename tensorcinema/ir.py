"""TensorCinema intermediate representation.

Every number stored here comes from a real tensor produced during a real
forward pass. Nothing is synthesized by an LLM or a template.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any

MAX_ELEMENTS = 4096


@dataclass
class TensorSnapshot:
    name: str
    shape: list[int]
    dtype: str
    values: Any  # nested lists (possibly truncated), or a scalar
    truncated: bool = False
    vmin: float | None = None
    vmax: float | None = None
    mean: float | None = None

    @classmethod
    def from_tensor(cls, name: str, tensor: Any) -> "TensorSnapshot":
        import torch

        t = tensor.detach().cpu()
        shape = list(t.shape)
        truncated = t.numel() > MAX_ELEMENTS
        view = t
        if truncated:
            # Keep a leading slice that fits the budget, per leading dim.
            while view.numel() > MAX_ELEMENTS and view.dim() > 1:
                view = view[0]
            if view.numel() > MAX_ELEMENTS:
                view = view.reshape(-1)[:MAX_ELEMENTS]
        if t.numel() == 0:
            values: Any = []
            vmin = vmax = mean = None
        elif t.is_floating_point() or t.is_complex():
            values = _round_nested(view.tolist())
            flat = t.float()
            vmin, vmax, mean = float(flat.min()), float(flat.max()), float(flat.mean())
        else:
            values = view.tolist()
            flat = t.float()
            vmin, vmax, mean = float(flat.min()), float(flat.max()), float(flat.mean())
        return cls(
            name=name,
            shape=shape,
            dtype=str(t.dtype).replace("torch.", ""),
            values=values,
            truncated=truncated,
            vmin=vmin,
            vmax=vmax,
            mean=mean,
        )


def _round_nested(x: Any, ndigits: int = 4) -> Any:
    if isinstance(x, list):
        return [_round_nested(v, ndigits) for v in x]
    if isinstance(x, float):
        return round(x, ndigits)
    return x


@dataclass
class OpNode:
    index: int
    op: str  # e.g. "aten::matmul"
    kind: str  # matmul | transpose | softmax | elementwise | reduction | other
    title: str
    inputs: list[TensorSnapshot] = field(default_factory=list)
    outputs: list[TensorSnapshot] = field(default_factory=list)
    scalars: dict[str, Any] = field(default_factory=dict)
    note: str = ""


@dataclass
class Trace:
    title: str = "TensorCinema"
    nodes: list[OpNode] = field(default_factory=list)
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)

    def export_html(self, path: str) -> str:
        from .render import export_html

        return export_html(self, path)

    def export_gif(self, path: str, **kwargs: Any) -> str:
        from .gif import export_gif

        return export_gif(self, path, **kwargs)

    def __len__(self) -> int:
        return len(self.nodes)

    def summary(self) -> str:
        lines = [f"{self.title}: {len(self.nodes)} ops"]
        for n in self.nodes:
            ins = " × ".join(_shape_str(s.shape) for s in n.inputs) or "—"
            outs = ", ".join(_shape_str(s.shape) for s in n.outputs) or "—"
            lines.append(f"  {n.index + 1:>2}. {n.title:<28} {ins}  →  {outs}")
        return "\n".join(lines)


def _shape_str(shape: list[int]) -> str:
    return "(" + "×".join(str(d) for d in shape) + ")" if shape else "scalar"
