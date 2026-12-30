"""Activation patching — from watching the model to intervening in it.

Probing (the Neural Microscope) shows *where* information lives.
Patching tests whether the model actually *uses* it: run a clean prompt
and a corrupted prompt, transplant one activation from the clean run
into the corrupted run, and measure how much of the clean answer comes
back.  Correlation becomes a causal claim you can point at.

    clean:      "The capital of France is the city of"  -> " Paris"
    corrupted:  "The capital of China  is the city of"  -> " Beijing"

Patch the residual stream at the subject token (" France" -> " China")
layer by layer and the answer flips back almost completely in early
layers, then stops mattering.  Patch the *last* token instead and the
opposite happens: nothing until the final blocks, then full recovery.
Together the two curves show information physically moving house —
carried at the subject position early, delivered to the output
position late.  That crossing point is the interesting part, and you
cannot see it by probing alone.

Metric: logit difference ``logit(target) - logit(baseline)``, reported
as a recovery fraction::

    recovery = (patched - corrupted) / (clean - corrupted)

1.0 = the transplant fully restored the clean answer, 0.0 = it did
nothing.  (Meng et al., "Locating and Editing Factual Associations in
GPT", NeurIPS 2022, popularised this causal-tracing setup.)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

__all__ = ["PatchResult", "recovery_fraction", "find_decoder_layers"]


def recovery_fraction(patched: float, corrupted: float, clean: float) -> float:
    """Fraction of the clean-vs-corrupted logit gap a patch restored."""
    gap = clean - corrupted
    if abs(gap) < 1e-12:
        return 0.0
    return (patched - corrupted) / gap


@dataclass
class PatchResult:
    """One clean/corrupted pair, patched at every layer and position."""

    model_name: str
    clean_prompt: str
    corrupted_prompt: str
    target_token: str          # clean answer, e.g. " Paris"
    baseline_token: str        # corrupted answer, e.g. " Beijing"
    clean_logit_diff: float
    corrupted_logit_diff: float
    clean_target_prob: float
    corrupted_target_prob: float
    # position label -> recovery fraction per decoder block
    recovery: dict = field(default_factory=dict)
    # position label -> P(target) per decoder block
    target_prob: dict = field(default_factory=dict)
    positions: dict = field(default_factory=dict)  # label -> description

    @property
    def n_layers(self) -> int:
        return len(next(iter(self.recovery.values()))) if self.recovery else 0

    def best_layer(self, position: str) -> int:
        curve = self.recovery[position]
        return int(max(range(len(curve)), key=lambda i: curve[i]))

    def summary(self) -> str:
        lines = [
            f"Activation patching — {self.model_name}",
            f'  clean:     {self.clean_prompt!r} -> {self.target_token!r} '
            f"(P={self.clean_target_prob:.3f})",
            f'  corrupted: {self.corrupted_prompt!r} -> {self.baseline_token!r} '
            f"(P(target)={self.corrupted_target_prob:.4f})",
        ]
        for label, curve in self.recovery.items():
            best = self.best_layer(label)
            lines.append(
                f"  patch @ {label} ({self.positions.get(label, '')}): "
                f"recovery peaks at block {best} ({curve[best]:.2f}); "
                f"block 0 = {curve[0]:.2f}, final block = {curve[-1]:.2f}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "model": self.model_name,
            "clean_prompt": self.clean_prompt,
            "corrupted_prompt": self.corrupted_prompt,
            "target_token": self.target_token,
            "baseline_token": self.baseline_token,
            "clean_target_prob": round(self.clean_target_prob, 4),
            "corrupted_target_prob": round(self.corrupted_target_prob, 4),
            "recovery": {k: [round(v, 4) for v in curve]
                         for k, curve in self.recovery.items()},
            "target_prob": {k: [round(v, 4) for v in curve]
                            for k, curve in self.target_prob.items()},
            "positions": dict(self.positions),
        }


def find_decoder_layers(model) -> Sequence:
    """Locate the decoder block list across common HF architectures."""
    candidates = [
        ("model", "layers"),        # Llama / Qwen2 / Mistral
        ("transformer", "h"),       # GPT-2
        ("gpt_neox", "layers"),     # GPT-NeoX
        ("model", "decoder", "layers"),
    ]
    for path in candidates:
        obj = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None and len(obj) > 0:
            return obj
    raise ValueError(
        f"cannot find decoder layers on {type(model).__name__}; "
        "supported: Llama/Qwen/Mistral, GPT-2, GPT-NeoX layouts")


def find_final_norm(model):
    """Locate the final norm applied before the LM head, if any."""
    for path in [("model", "norm"), ("transformer", "ln_f"),
                 ("gpt_neox", "final_layer_norm"), ("model", "final_layer_norm")]:
        obj = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None:
            return obj
    return None
