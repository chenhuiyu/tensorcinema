"""Multi-head attention, filmed head by head.

Run:  python examples/multihead_attention.py
Produces docs/multihead.html + docs/assets/multihead.gif.

The interesting step is the reshape: (4 tokens x 16 dims) becomes
(4 heads x 4 tokens x 4 dims), and from there every head runs its own
softmax over the same four tokens.  In the movie, the batched tensors
render as side-by-side slices — one slice per head — so you can see
that heads do not agree: each one builds a different attention map
from the same input.  Every head's weights really sum to 1.
"""
from pathlib import Path

import torch

from tensorcinema import trace

torch.manual_seed(11)
ROOT = Path(__file__).resolve().parent.parent
TOKENS, DIM, HEADS = 4, 16, 4
D_HEAD = DIM // HEADS


def multihead_attention(x, w_q, w_k, w_v, w_o):
    q, k, v = x @ w_q, x @ w_k, x @ w_v            # (4x16) each
    # Split into heads: (tokens, heads, d_head) -> (heads, tokens, d_head)
    q = q.view(TOKENS, HEADS, D_HEAD).transpose(0, 1)
    k = k.view(TOKENS, HEADS, D_HEAD).transpose(0, 1)
    v = v.view(TOKENS, HEADS, D_HEAD).transpose(0, 1)
    weights = torch.softmax(q @ k.transpose(-2, -1) / D_HEAD ** 0.5, dim=-1)
    heads = weights @ v                             # (heads, tokens, d_head)
    concat = heads.transpose(0, 1).reshape(TOKENS, DIM)
    return concat @ w_o, weights


if __name__ == "__main__":
    x = torch.randn(TOKENS, DIM)
    w_q, w_k, w_v, w_o = (torch.randn(DIM, DIM) * 0.3 for _ in range(4))
    with trace("Multi-Head Attention (4 heads)") as t:
        out, weights = multihead_attention(x, w_q, w_k, w_v, w_o)
    print(t.summary())
    print("per-head attention row sums (must all be 1):")
    print(weights.sum(-1))
    print("output shape:", tuple(out.shape))
    t.export_html(str(ROOT / "docs" / "multihead.html"))
    t.export_gif(str(ROOT / "docs" / "assets" / "multihead.gif"))
    print("wrote docs/multihead.html + docs/assets/multihead.gif")
