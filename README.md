# TensorCinema

**Turn a PyTorch forward pass into a movie.** Step through operations, inspect tensor values and export an interactive HTML file or a GIF.

[Trace your model](#quick-start) · [中文实验室](https://chenhuiyu.github.io/attention-lab/?lang=zh) · [Offline lab](docs/attention-lab.html)

### Three attention experiments you can run in your browser

| Experiment | Try this | Watch |
|---|---|---|
| [01 · Mask](https://chenhuiyu.github.io/attention-lab/?lab=1&t=4) | Hide the future token | Which key wins? |
| [02 · Scale](https://chenhuiyu.github.io/attention-lab/?lab=2&t=10) | Toggle √d scaling at 1,024 dimensions | How peaked is softmax? |
| [03 · Values](https://chenhuiyu.github.io/attention-lab/?lab=3&t=-2) | Mute a value carrying 50% of the weight | Can removing a contribution increase the output? |

Each link opens a specific starting state. Change the controls and copy a link to your result. These examples use synthetic inputs. Run `node tests/attention-lab.cjs` from the repository root to check the calculations in both languages.

**Can C give itself 90% attention?** Start with scores `[0, 1, 2, 4]` for A, B, C, D. Try lowering the temperature. Then switch on the causal mask.

<details>
<summary>Reveal the answer and reproduce it in PyTorch</summary>

At T = 0.4, C gets **0.67%** with all keys visible and **91.84%** when D is hidden. Positive temperature preserves the ranking. Masking D changes which key can win.

```python
import torch

scores = torch.tensor([0., 1., 2., 4.])
for causal in (False, True):
    logits = scores / 0.4
    if causal:
        logits[3] = -torch.inf
    print(f"{logits.softmax(0)[2].item():.2%}")
```

Download the offline HTML and open it in a browser to play locally.

</details>

### Inside a PyTorch forward pass

The movie below uses a real PyTorch trace captured with `TorchDispatchMode`.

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

import torch

x, w1, b1 = torch.randn(4, 8), torch.randn(8, 6), torch.zeros(6)
w2, b2 = torch.randn(6, 3), torch.zeros(3)
with trace("Two-Layer MLP") as t:
    h = torch.relu(x @ w1 + b1)
    logits = h @ w2 + b2

t.export_html("mlp.html")   # self-contained, interactive, no server needed
t.export_gif("mlp.gif")     # for READMEs, slides, social posts
print(t.to_json())          # the IR: ops, shapes, real intermediate values
```

![Two-layer MLP forward pass](docs/assets/mlp.gif)

## What to inspect in your first trace

For the example above, pause before and after softmax. The shapes below describe the mathematical steps. A backend can expose additional operations in the trace.

| Step | Expected shape | Check |
| --- | --- | --- |
| Transpose keys | 8 × 4 | Each column now describes one key. |
| Multiply Q by Kᵀ | 4 × 4 | Row 0 contains four scores for the first query. |
| Divide by √8 | 4 × 4 | The largest entry in each row stays in the same column. |
| Softmax over keys | 4 × 4 | Each row sums to approximately one. |
| Multiply by V | 4 × 8 | Each output row mixes four value vectors. |

Try changing only V to zeros. The attention weights stay the same and the final output becomes zero. Keep Q and K fixed between runs. Use synthetic inputs when sharing a trace because exported snapshots can contain actual data.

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

```mermaid
flowchart TD
  A[PyTorch forward pass] --> B[TorchDispatchMode]
  B --> C[Operations, shapes and values]
  C --> D[Interactive HTML]
  C --> E[Animated GIF]
  C --> F[JSON trace]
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
pip install "tensorcinema[microscope] @ git+https://github.com/chenhuiyu/tensorcinema"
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

### Act V — Logit lens: force the model to speak mid-network

Probing shows where meaning lives. The logit lens asks what the model
would *say* if each layer had to answer: final norm + LM head applied to
every layer's hidden state, with a carrier sentence
(`"The word is {word} and it means"`).

```python
result.lens = scope.logit_lens(DEFAULT_CONCEPTS)
```

On Qwen2.5-0.5B the convergence is startling: at **layer 21, all eight
languages' top word for water is the English " water"** (P = 0.51–0.97,
whether the input was *water*, 水, *eau*, *Wasser*, *вода* or 물) —
then the final layers convert meaning back into grammar (" the", " a").
*Freedom* does the same a layer earlier. Middle layers, honestly, are
mostly noise: massive activations hijack the unembedding and the top
word is junk. The page shows that too, labelled as what it is. This is
the three-stage pattern of Wendler et al. (ACL 2024) — input space →
concept space → output space — reproduced on a 0.5B model on CPU.

### Final act — Activation patching: don't just watch, intervene

Correlation is not causation, so the last act transplants activations:

```python
result.patching = scope.patch(
    clean_prompt="The capital of France is the city of",
    corrupted_prompt="The capital of China is the city of",
    target_token=" Paris", baseline_token=" Beijing",
    positions={"subject token": (3, 3), "last token": (-1, -1)})
```

Patch the **subject token** (" France" → " China") and recovery is
≈1.00 in early blocks, decaying to 0.00 at the end. Patch the **last
token** and it is the mirror image: ≈0.00 until blocks 17–21, then
0.99. The two curves cross where the fact physically moves house —
carried at the subject position early, delivered to the output position
late. You cannot see that crossing by probing; you have to intervene.
(Method: causal tracing, Meng et al., NeurIPS 2022. Caveats — single-token
answers, one prompt pair is an anecdote — are on the page and in
[`docs/interpretability.md`](docs/interpretability.md), which maps the
whole ladder: probing → logit lens → patching, and where
TransformerLens / SAELens / circuit-tracer take over.)

## Examples

```bash
python examples/attention.py          # scaled dot-product attention
python examples/multihead_attention.py  # 4 heads, side-by-side slices
python examples/mlp.py                # two-layer MLP
python examples/gradient.py           # forward + backward in one movie
python examples/neural_microscope.py  # probing + logit lens + patching (needs [microscope])
python examples/patching.py           # causal transplant table (needs [microscope])
```

**Multi-head attention** films the reshape `(4×16) → (4 heads × 4 × 4)`:
batched tensors render as one slice per head, so you can watch four
heads build four different attention maps from the same input — every
row really sums to 1. **Gradient** wraps `loss.backward()` in the same
`trace()` block: act II is cross-entropy backward, the transposes that
turn activations into gradient shapes, ReLU's gate zeroing dead rows,
and a final frame that is the real `w1.grad`.

![Multi-head attention, filmed head by head](docs/assets/multihead.gif)

Pre-rendered interactive demos live in [`docs/`](docs/)
([attention](docs/attention.html) · [multi-head](docs/multihead.html) ·
[mlp](docs/mlp.html) · [gradient](docs/gradient.html) ·
[neural microscope](docs/microscope.html)) — open them in a browser.

## Roadmap

- [x] Backward-pass filming (gradients as a second act)
- [x] Multi-head attention view (per-head slices side by side)
- [x] Logit lens overlay (what each layer would say)
- [x] Activation patching (causal verification, subject vs last token)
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
适合教学、调试和写技术博客。Neural Microscope 把同一概念的八种语言
（water/水/eau/Wasser/вода…）喂进同一个模型，逐层看概念空间；logit lens
逼模型在中间层开口（第 21 层八种语言的 water 全部汇合到英文 " water"）；
activation patching 把一块激活从 France 的句子移植到 China 的句子，
看答案在第几层搬家——从观察升级到因果干预。

[Explore the project map](https://github.com/chenhuiyu/chenhuiyu.github.io#项目地图--project-map) · [Historical algorithms](https://github.com/chenhuiyu/PaleoCompute)

MIT © Huiyu Chen
