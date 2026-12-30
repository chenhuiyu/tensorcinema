"""Forward + backward, filmed as one movie.

Run:  python examples/gradient.py
Produces docs/gradient.html + docs/assets/gradient.gif.

The tracer does not care which direction autograd is walking: wrap
``loss.backward()`` in the same ``trace()`` block and the second act
appears — cross-entropy backward, the transposes that turn activations
into gradient shapes, ReLU's gate (threshold_backward zeroes the rows
that were off), and the final matmul that produces dL/dW1.  The last
frame's output is the real ``w1.grad``, not a diagram of it.
"""
from pathlib import Path

import torch
import torch.nn.functional as F

from tensorcinema import trace

torch.manual_seed(3)
ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    x = torch.randn(3, 4)
    w1 = torch.randn(4, 5, requires_grad=True)
    b1 = torch.zeros(5, requires_grad=True)
    w2 = torch.randn(5, 2, requires_grad=True)
    target = torch.tensor([0, 1, 0])

    with trace("MLP Forward + Backward (gradients)") as t:
        h = torch.relu(x @ w1 + b1)          # act I: forward
        logits = h @ w2
        loss = F.cross_entropy(logits, target)
        loss.backward()                       # act II: backward

    print(t.summary())
    print(f"loss = {float(loss.detach()):.4f}")
    print("w1.grad (the movie's final frame):")
    print(w1.grad)
    t.export_html(str(ROOT / "docs" / "gradient.html"))
    t.export_gif(str(ROOT / "docs" / "assets" / "gradient.gif"))
    print("wrote docs/gradient.html + docs/assets/gradient.gif")
