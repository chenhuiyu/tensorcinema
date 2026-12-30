"""Scaled dot-product attention, filmed.

Run:  python examples/attention.py
Produces attention.html (interactive) and attention.gif in the cwd.
"""
import torch

from tensorcinema import visualize

torch.manual_seed(7)


@visualize(output="attention.html", gif="attention.gif",
           title="Scaled Dot-Product Attention")
def attention(q, k, v):
    scores = q @ k.transpose(-2, -1)               # (4×8) @ (8×4) -> (4×4)
    weights = torch.softmax(scores / q.shape[-1] ** 0.5, dim=-1)
    return weights @ v                             # (4×4) @ (4×8) -> (4×8)


if __name__ == "__main__":
    q = torch.randn(4, 8)
    k = torch.randn(4, 8)
    v = torch.randn(4, 8)
    out = attention(q, k, v)
    print(attention.last_trace.summary())
    print("output shape:", tuple(out.shape))
    print("wrote attention.html + attention.gif")
