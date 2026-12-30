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

## 🔬 Neural Microscope: one concept, eight languages

The same concept, written in eight languages — *water, 水, 水, eau, Wasser,
agua, вода, 물* — fed through one model, with every layer's hidden state
extracted and compared. Does the model keep a language-neutral concept
space, and if so, where?

```bash
pip install "tensorcinema[microscope]"
python examples/neural_microscope.py            # Qwen/Qwen2.5-0.5B, CPU
```

```python
from tensorcinema.microscope import NeuralMicroscope, DEFAULT_CONCEPTS

scope = NeuralMicroscope("Qwen/Qwen2.5-0.5B")   # any HF causal LM
result = scope.probe(DEFAULT_CONCEPTS)           # 8 concepts x 8 languages
print(result.summary())
result.export_html("microscope.html")            # interactive, self-contained
```

The page tells it as a four-act story — *meaning first, language in the
middle, meaning returns* — with clickable chapters that jump the layer
slider, one main **PCA concept-space** plot (colour = meaning, label =
language, lines to each concept's centre), and a folded evidence chain:
**alignment curve**, **similarity matrix**, and **concept-selective
neurons**, each with a plain-language "how to read this" and what to look
for. Every number on the page is computed from the probe data, so the
story updates itself when you swap the model.

What the bundled demo actually found on Qwen2.5-0.5B (64 probes, 25 layers;
[open it](docs/microscope.html)):

- **Concept alignment peaks early**: layer 2, same-concept cosine 0.089 vs
  different-concept −0.026 (gap +0.115), and re-emerges at the final layer
  (+0.096). Embeddings already carry some of it (+0.086).
- **Middle layers keep language, not meaning**: same-language similarity
  reaches ≈0.31 while same-concept sits at ≈0.03 — the residual stream
  remembers *which language* far more strongly than *which concept*.
- **One neuron tries to drown everything**: #62 holds 96–97% of raw
  variance in layers 3–21 (a textbook massive activation) and raw cosine
  saturates at ≈1.000. The microscope z-scores per neuron by default and
  flags the culprit; `normalize="none"` shows you the saturated version.

Single words, no carrier sentence — early layers therefore also encode
script and tokenisation. Bring your own concepts:
`probe({"dog": {"en": "dog", "zh": "狗", ...}, ...})`, or a carrier
template: `probe(..., template="The word is {word}")`.

## Examples

```bash
python examples/attention.py        # scaled dot-product attention
python examples/mlp.py              # two-layer MLP
python examples/neural_microscope.py  # cross-lingual concept space (needs [microscope])
```

Pre-rendered interactive demos live in [`docs/`](docs/)
([attention](docs/attention.html) · [mlp](docs/mlp.html) · [neural microscope](docs/microscope.html)) — open them in a browser.

## Roadmap

- [ ] Backward-pass filming (gradients as a second act)
- [ ] Multi-head attention view (per-head slices side by side)
- [ ] MP4 export and narrated walkthroughs
- [ ] Diff mode: same input, two checkpoints, side-by-side movies
- [x] Neural Microscope: cross-lingual concept-space probing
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
适合教学、调试和写技术博客。新增 Neural Microscope：把同一概念的八种语言
（water/水/eau/Wasser/вода…）喂进同一个模型，逐层提取神经元激活，
看概念空间在哪里形成、哪些神经元只认含义不认语言。

MIT © Huiyu Chen
