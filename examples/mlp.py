"""A two-layer MLP forward pass, filmed.

Run:  python examples/mlp.py
Produces mlp.html (interactive) and mlp.gif in the cwd.
"""
import torch
import torch.nn.functional as F

from tensorcinema import trace

torch.manual_seed(3)


def mlp(x, w1, b1, w2, b2):
    h = F.relu(x @ w1 + b1)      # (6×5) @ (5×8) -> (6×8), ReLU kills negatives
    return h @ w2 + b2           # (6×8) @ (8×3) -> (6×3) logits


if __name__ == "__main__":
    x = torch.randn(6, 5)
    w1, b1 = torch.randn(5, 8) * 0.5, torch.zeros(8)
    w2, b2 = torch.randn(8, 3) * 0.5, torch.zeros(3)
    with trace("Two-Layer MLP") as t:
        logits = mlp(x, w1, b1, w2, b2)
    print(t.summary())
    print("logits shape:", tuple(logits.shape))
    t.export_html("mlp.html")
    t.export_gif("mlp.gif")
    print("wrote mlp.html + mlp.gif")
