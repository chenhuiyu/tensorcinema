# 🎬 TensorCinema

**Make tensors visible.**

TensorCinema traces a *real* PyTorch forward pass and turns it into an
interactive movie. Every heatmap cell is a number your model actually
computed — traced with `TorchDispatchMode`, never illustrated by an LLM,
never faked for the diagram.

![Scaled dot-product attention, filmed from a real forward pass](docs/assets/attention.gif)

*Scaled dot-product attention: transpose → matmul → scale → softmax → matmul.
The softmax rows really sum to 1, because they are the real weights.*

## Install

```bash
pip install git+https://github.com/chenhuiyu/tensorcinema
```

Requires Python ≥ 3.10 and PyTorch.

## Quick start

Decorate any function:

```python
import torch
from tensorcinema import visualize

@visualize(output="attention.html", gif="attention.gif")
def attention(q, k, v):
    scores = q @ k.transpose(-2, -1)
    weights = torch.softmax(scores / q.shape[-1] ** 0.5, dim=-1)
    return weights @ v

out = attention(torch.randn(4, 8), torch.randn(4, 8), torch.randn(4, 8))
print(attention.last_trace.summary())
```

Or trace a block:

```python
from tensorcinema import trace

with trace("Two-Layer MLP") as t:
    h = torch.relu(x @ w1 + b1)
    logits = h @ w2 + b2

t.export_html("mlp.html")   # self-contained, interactive, no server needed
t.export_gif("mlp.gif")     # for READMEs, slides, social posts
print(t.to_json())          # the IR: ops, shapes, real intermediate values
```

![Two-layer MLP forward pass](docs/assets/mlp.gif)

## What you get

- **Interactive HTML** — step through ops with ←/→ or press play; hover any
  cell for its exact value; shape transformations `(4×8) × (8×4) → (4×4)`
  on every step; computation graph overview; source code embedded.
- **Animated GIF** — rendered with Pillow from the same traced values,
  ready to drop into a README or a post.
- **A clean IR** — `Trace → OpNode → TensorSnapshot`, JSON-serializable.
  Build your own renderer on top of it.
- **Honest data** — snapshots are taken from the actual tensors during
  execution. If softmax rows don't sum to 1 in your movie, they didn't
  sum to 1 in your model.

## How it works

```
your code ──▶ TorchDispatchMode ──▶ IR (ops + shapes + real values)
                                        ├──▶ interactive HTML
                                        ├──▶ animated GIF
                                        └──▶ JSON
```

The tracer intercepts every `aten` op, classifies it (matmul / transpose /
softmax / activation / reduction / …), snapshots inputs and outputs
(truncating very large tensors), and lets execution proceed untouched.
Your function's return value is exactly what it would have been.

## Examples

```bash
python examples/attention.py   # scaled dot-product attention
python examples/mlp.py         # two-layer MLP
```

Pre-rendered interactive demos live in [`docs/`](docs/)
([attention](docs/attention.html) · [mlp](docs/mlp.html)) — open them in a browser.

## Roadmap

- [ ] Backward-pass filming (gradients as a second act)
- [ ] Multi-head attention view (per-head slices side by side)
- [ ] MP4 export and narrated walkthroughs
- [ ] Diff mode: same input, two checkpoints, side-by-side movies
- [ ] `nn.Module` hook mode for whole-model filming

## Why

Most tensor diagrams are drawings. The numbers are invented, the shapes are
aspirational, and the one case that would have taught you something — the
real intermediate values on *your* data — is exactly what's missing.
TensorCinema films the computation you actually ran.

---

**中文简介**：TensorCinema 把一次真实的 PyTorch 前向传播拍成可交互的"电影"。
每个热力图格子都是模型真实算出的数（用 `TorchDispatchMode` 追踪，不是画的、
不是 LLM 编的）。装饰器一行接入，导出交互式 HTML、GIF 和 JSON IR，
适合教学、调试和写技术博客。

MIT © Huiyu Chen
