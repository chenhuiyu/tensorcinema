"""Neural Microscope — watch the same concept light up across languages.

Feed one model the same concept written in many languages ("water", "水",
"eau", "Wasser", "вода", …), extract the hidden state at every layer, and
ask three questions of the real activations:

1. **Alignment** — at which layer do different languages expressing the
   *same* concept become more similar to each other than to other concepts?
   (The cross-lingual "concept space" is usually a middle-layer phenomenon:
   early layers see script and tokens, late layers prepare the next token
   in a specific language.)
2. **Geometry** — project each layer to 2D with PCA and watch the points
   reorganise from "clustered by language/script" to "clustered by meaning"
   and back.
3. **Neurons** — which individual neurons are *concept-selective*: firing
   for one concept no matter which language expresses it?  Ranked by a
   between-concept / within-concept variance ratio (an F-statistic over
   languages), so a neuron only scores high if language barely moves it
   but concept does.

Everything is computed from the model's actual hidden states.  Nothing is
illustrated, interpolated, or generated.

>>> from tensorcinema.microscope import NeuralMicroscope, DEFAULT_CONCEPTS
>>> scope = NeuralMicroscope("Qwen/Qwen2.5-0.5B")   # any HF causal LM
>>> result = scope.probe(DEFAULT_CONCEPTS)
>>> print(result.summary())
>>> result.export_html("microscope.html")          # self-contained, interactive

Requires the optional ``transformers`` dependency for :class:`NeuralMicroscope`
(``pip install tensorcinema[microscope]``).  The analysis half
(:func:`analyze`) is pure NumPy and works on hidden states from any source.
"""
from __future__ import annotations

import html as _html
import json
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "DEFAULT_CONCEPTS",
    "LANGUAGES",
    "MicroscopeResult",
    "NeuralMicroscope",
    "analyze",
]

#: Language code -> display name, for the default concept set.
LANGUAGES: Dict[str, str] = {
    "en": "English",
    "zh": "中文",
    "ja": "日本語",
    "fr": "Français",
    "es": "Español",
    "de": "Deutsch",
    "ru": "Русский",
    "ko": "한국어",
}

#: concept -> {language code: word}.  Eight concepts × eight languages,
#: chosen to span scripts (Latin / Han / Kana / Cyrillic / Hangul) so that
#: early-layer script clustering is visible before meaning takes over.
DEFAULT_CONCEPTS: Dict[str, Dict[str, str]] = {
    "water":   {"en": "water",   "zh": "水",   "ja": "水",   "fr": "eau",
                "es": "agua",    "de": "Wasser", "ru": "вода",    "ko": "물"},
    "love":    {"en": "love",    "zh": "爱",   "ja": "愛",   "fr": "amour",
                "es": "amor",    "de": "Liebe",  "ru": "любовь",  "ko": "사랑"},
    "king":    {"en": "king",    "zh": "国王", "ja": "王",   "fr": "roi",
                "es": "rey",     "de": "König",  "ru": "король",  "ko": "왕"},
    "cat":     {"en": "cat",     "zh": "猫",   "ja": "猫",   "fr": "chat",
                "es": "gato",    "de": "Katze",  "ru": "кошка",   "ko": "고양이"},
    "freedom": {"en": "freedom", "zh": "自由", "ja": "自由", "fr": "liberté",
                "es": "libertad", "de": "Freiheit", "ru": "свобода", "ko": "자유"},
    "money":   {"en": "money",   "zh": "钱",   "ja": "お金", "fr": "argent",
                "es": "dinero",  "de": "Geld",   "ru": "деньги",  "ko": "돈"},
    "sun":     {"en": "sun",     "zh": "太阳", "ja": "太陽", "fr": "soleil",
                "es": "sol",     "de": "Sonne",  "ru": "солнце",  "ko": "태양"},
    "book":    {"en": "book",    "zh": "书",   "ja": "本",   "fr": "livre",
                "es": "libro",   "de": "Buch",   "ru": "книга",   "ko": "책"},
}

Label = Tuple[str, str, str]  # (concept, language code, surface text)


# --------------------------------------------------------------------------
# Pure-NumPy analysis (no torch / transformers needed)
# --------------------------------------------------------------------------

def _cosine_matrix(x: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity of row vectors."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    unit = x / np.maximum(norms, 1e-12)
    return unit @ unit.T


def _pca2(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project rows to 2D with PCA. Returns (coords [n,2], var_ratio [2])."""
    centered = x - x.mean(axis=0, keepdims=True)
    # Economy SVD; n (samples) is small, d (hidden) can be thousands.
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    coords = u[:, :2] * s[:2]
    var = s ** 2
    ratio = var[:2] / max(var.sum(), 1e-12)
    # Deterministic sign: make the largest-magnitude loading positive.
    for j in range(2):
        pivot = np.argmax(np.abs(coords[:, j]))
        if coords[pivot, j] < 0:
            coords[:, j] *= -1
    return coords, ratio


def _alignment_stats(cos: np.ndarray, labels: Sequence[Label]) -> Dict[str, float]:
    """Same-concept vs different-concept cosine means for one layer."""
    n = len(labels)
    same_concept, diff_concept, same_lang = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            ci, li, _ = labels[i]
            cj, lj, _ = labels[j]
            if ci == cj:
                same_concept.append(cos[i, j])
            else:
                diff_concept.append(cos[i, j])
                if li == lj:
                    same_lang.append(cos[i, j])
    same = float(np.mean(same_concept)) if same_concept else 0.0
    diff = float(np.mean(diff_concept)) if diff_concept else 0.0
    lang = float(np.mean(same_lang)) if same_lang else 0.0
    return {
        "same_concept": same,          # cross-lingual meaning alignment
        "diff_concept": diff,          # baseline similarity
        "same_language": lang,         # script/language clustering strength
        "gap": same - diff,            # the headline number
    }


def _concept_selectivity(x: np.ndarray, labels: Sequence[Label]) -> np.ndarray:
    """Per-neuron F-like score: between-concept var / within-concept var.

    Within-concept variance is variance *across languages* expressing the
    same concept, so a high score means: this neuron cares about meaning
    and (almost) not about which language carried it.
    """
    concepts = sorted({c for c, _, _ in labels})
    grand = x.mean(axis=0)
    between = np.zeros(x.shape[1])
    within = np.zeros(x.shape[1])
    for concept in concepts:
        rows = x[[i for i, (c, _, _) in enumerate(labels) if c == concept]]
        centre = rows.mean(axis=0)
        between += len(rows) * (centre - grand) ** 2
        within += ((rows - centre) ** 2).sum(axis=0)
    return between / np.maximum(within, 1e-12)


@dataclass
class MicroscopeResult:
    """Everything the microscope measured, ready to render or inspect."""

    model_name: str
    labels: List[Label]                       # one per probe input
    hidden: np.ndarray                        # [layers, n, d] float32
    pooling: str = "mean"
    template: str = "{word}"
    normalize: str = "zscore"
    # Filled by analyze():
    alignment: List[Dict[str, float]] = field(default_factory=list)
    pca_coords: List[np.ndarray] = field(default_factory=list)   # per layer [n,2]
    pca_var: List[np.ndarray] = field(default_factory=list)      # per layer [2]
    cosine: List[np.ndarray] = field(default_factory=list)       # per layer [n,n]
    selectivity: List[np.ndarray] = field(default_factory=list)  # per layer [d]
    massive: List[Tuple[int, float]] = field(default_factory=list)  # (neuron, var share)

    @property
    def n_layers(self) -> int:
        return int(self.hidden.shape[0])

    @property
    def concepts(self) -> List[str]:
        return sorted({c for c, _, _ in self.labels})

    @property
    def languages(self) -> List[str]:
        seen: List[str] = []
        for _, lang, _ in self.labels:
            if lang not in seen:
                seen.append(lang)
        return seen

    @property
    def best_layer(self) -> int:
        """Layer with the largest same-vs-different concept cosine gap."""
        return int(np.argmax([a["gap"] for a in self.alignment]))

    def top_neurons(self, layer: int, k: int = 24) -> List[Tuple[int, float, str]]:
        """Top-k concept-selective neurons at a layer.

        Returns (neuron index, selectivity score, concept it prefers most —
        the concept whose mean activation is highest).
        """
        scores = self.selectivity[layer]
        order = np.argsort(scores)[::-1][:k]
        x = self.hidden[layer]
        out = []
        for neuron in order:
            means = {
                c: float(x[[i for i, (cc, _, _) in enumerate(self.labels)
                            if cc == c], neuron].mean())
                for c in self.concepts
            }
            preferred = max(means, key=means.get)
            out.append((int(neuron), float(scores[neuron]), preferred))
        return out

    def summary(self) -> str:
        best = self.best_layer
        a = self.alignment[best]
        lines = [
            f"Neural Microscope — {self.model_name}",
            f"{len(self.concepts)} concepts × {len(self.languages)} languages "
            f"= {len(self.labels)} probes, {self.n_layers} layers "
            f"(embedding + {self.n_layers - 1} blocks), {self.pooling}-pooled",
            f"Peak cross-lingual alignment at layer {best}: "
            f"same-concept cosine {a['same_concept']:.3f} vs "
            f"different-concept {a['diff_concept']:.3f} (gap {a['gap']:+.3f})",
            f"Layer 0 (embeddings) gap {self.alignment[0]['gap']:+.3f}; "
            f"final layer gap {self.alignment[-1]['gap']:+.3f}; "
            f"same-language similarity at layer 0 "
            f"{self.alignment[0]['same_language']:.3f}",
        ]
        worst = max(range(self.n_layers), key=lambda i: self.massive[i][1])
        if self.massive[worst][1] > 0.5:
            lines.append(
                f"Massive activation: neuron #{self.massive[worst][0]} holds "
                f"{self.massive[worst][1]:.0%} of variance at layer {worst} "
                f"({self.normalize} normalisation keeps it from drowning the geometry)")
        top = self.top_neurons(best, k=5)
        lines.append(
            f"Most concept-selective neurons at layer {best}: "
            + ", ".join(f"#{n} ({c}, F={s:.1f})" for n, s, c in top)
        )
        return "\n".join(lines)

    # -- rendering ---------------------------------------------------------
    def _payload(self, top_k: int = 24) -> dict:
        """JSON-able, rounded data for the interactive HTML."""
        layers = []
        for layer in range(self.n_layers):
            neurons = self.top_neurons(layer, k=top_k)
            idx = [n for n, _, _ in neurons]
            fingerprint = self.hidden[layer][:, idx].T  # [k, n]
            # Normalise each neuron row to [-1, 1] for display; raw range kept.
            scale = np.maximum(np.abs(fingerprint).max(axis=1, keepdims=True), 1e-12)
            layers.append({
                "alignment": {k: round(v, 4) for k, v in self.alignment[layer].items()},
                "pca": np.round(self.pca_coords[layer], 3).tolist(),
                "pca_var": [round(float(v), 4) for v in self.pca_var[layer]],
                "cosine": np.round(self.cosine[layer], 3).tolist(),
                "neurons": [
                    {"id": n, "score": round(s, 2), "concept": c}
                    for n, s, c in neurons
                ],
                "fingerprint": np.round(fingerprint / scale, 3).tolist(),
                "massive": {"id": self.massive[layer][0],
                            "share": round(self.massive[layer][1], 4)},
            })
        return {
            "model": self.model_name,
            "pooling": self.pooling,
            "normalize": self.normalize,
            "template": self.template,
            "labels": [
                {"concept": c, "lang": lang, "text": text}
                for c, lang, text in self.labels
            ],
            "concepts": self.concepts,
            "languages": self.languages,
            "language_names": {k: LANGUAGES.get(k, k) for k in self.languages},
            "best_layer": self.best_layer,
            "layers": layers,
        }

    def export_html(self, path: str) -> str:
        """Write the self-contained interactive microscope page."""
        data = json.dumps(self._payload(), ensure_ascii=False)
        page = _HTML_TEMPLATE.replace("__DATA__", data).replace(
            "__MODEL__", _html.escape(self.model_name))
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(page)
        return path

    def to_json(self) -> str:
        return json.dumps(self._payload(), ensure_ascii=False)


def analyze(
    hidden: np.ndarray,
    labels: Sequence[Label],
    model_name: str = "unknown model",
    pooling: str = "mean",
    template: str = "{word}",
    normalize: str = "zscore",
) -> MicroscopeResult:
    """Run the full analysis on pre-extracted hidden states.

    ``hidden`` is ``[layers, n_probes, hidden_dim]``; ``labels`` is one
    ``(concept, language, text)`` triple per probe.

    ``normalize`` prepares each layer before cosine/PCA: ``"zscore"``
    (default) centres and scales every neuron across probes, ``"center"``
    only centres, ``"none"`` is raw.  This matters: transformer residual
    streams are famously anisotropic and carry *massive activations* —
    on Qwen2.5-0.5B a single neuron (#62) holds 96–97% of the variance in
    layers 3–21 and raw cosine saturates at ≈1.000 for everything, hiding
    the concept geometry underneath.  Z-scoring gives quiet neurons a vote;
    selectivity scores are scale-invariant either way.
    """
    hidden = np.asarray(hidden, dtype=np.float32)
    if hidden.ndim != 3:
        raise ValueError(f"hidden must be [layers, n, d], got shape {hidden.shape}")
    if hidden.shape[1] != len(labels):
        raise ValueError(
            f"{hidden.shape[1]} probe vectors but {len(labels)} labels")
    if normalize not in ("zscore", "center", "none"):
        raise ValueError(f"normalize must be zscore/center/none, got {normalize!r}")
    result = MicroscopeResult(
        model_name=model_name, labels=list(labels), hidden=hidden,
        pooling=pooling, template=template, normalize=normalize)
    for layer in range(result.n_layers):
        x = hidden[layer].astype(np.float64)
        if normalize in ("center", "zscore"):
            x = x - x.mean(axis=0, keepdims=True)
        if normalize == "zscore":
            x = x / np.maximum(x.std(axis=0, keepdims=True), 1e-9)
        cos = _cosine_matrix(x)
        coords, ratio = _pca2(x)
        result.cosine.append(cos)
        result.alignment.append(_alignment_stats(cos, result.labels))
        result.pca_coords.append(coords)
        result.pca_var.append(ratio)
        result.selectivity.append(_concept_selectivity(x, result.labels))
        raw = hidden[layer].astype(np.float64)
        var = raw.var(axis=0)
        result.massive.append((int(var.argmax()), float(var.max() / max(var.sum(), 1e-12))))
    return result


# --------------------------------------------------------------------------
# Model probing (optional transformers dependency)
# --------------------------------------------------------------------------

class NeuralMicroscope:
    """Probe a Hugging Face causal LM's concept space across languages."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B", device: str = "cpu"):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - exercised by users
            raise ImportError(
                "NeuralMicroscope needs the optional microscope extra: "
                "pip install tensorcinema[microscope]"
            ) from exc
        self.model_name = model_name
        self.device = device
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32)
        self.model.to(device)
        self.model.eval()

    def probe(
        self,
        concepts: Mapping[str, Mapping[str, str]] = DEFAULT_CONCEPTS,
        pooling: str = "mean",
        template: str = "{word}",
        normalize: str = "zscore",
    ) -> MicroscopeResult:
        """Extract every layer's hidden state for each concept × language.

        ``pooling`` is ``"mean"`` (average over the word's tokens) or
        ``"last"`` (final token — for a causal LM, the position that has
        seen the whole word).  ``template`` wraps each word, e.g.
        ``"The word for this is {word}"`` for carrier-sentence probing.
        """
        if pooling not in ("mean", "last"):
            raise ValueError(f"pooling must be 'mean' or 'last', got {pooling!r}")
        torch = self._torch
        labels: List[Label] = []
        per_layer: Optional[List[List[np.ndarray]]] = None
        for concept, by_lang in concepts.items():
            for lang, word in by_lang.items():
                text = template.format(word=word)
                ids = self.tokenizer(text, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    out = self.model(**ids, output_hidden_states=True)
                states = out.hidden_states  # tuple: embedding + each block
                if per_layer is None:
                    per_layer = [[] for _ in states]
                for layer, state in enumerate(states):
                    vec = state[0]  # [tokens, d]
                    pooled = vec.mean(dim=0) if pooling == "mean" else vec[-1]
                    per_layer[layer].append(pooled.float().cpu().numpy())
                labels.append((concept, lang, word))
        assert per_layer is not None
        hidden = np.stack([np.stack(rows) for rows in per_layer])
        return analyze(hidden, labels, model_name=self.model_name,
                       pooling=pooling, template=template, normalize=normalize)


# --------------------------------------------------------------------------
# Interactive HTML (self-contained; data embedded as JSON)
# --------------------------------------------------------------------------

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Neural Microscope — __MODEL__</title>
<style>
  :root{--bg:#0d1117;--panel:#161b22;--line:#30363d;--fg:#e6edf3;--dim:#8b949e}
  *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--fg);
    font:15px/1.55 -apple-system,"Segoe UI",Roboto,"PingFang SC","Microsoft YaHei",sans-serif}
  header{padding:28px 32px 8px} h1{margin:0;font-size:26px} h1 .sub{color:var(--dim);font-size:15px;font-weight:400}
  .lede{color:var(--dim);max-width:880px;margin:8px 0 0}
  .controls{display:flex;gap:14px;align-items:center;padding:16px 32px;flex-wrap:wrap;
    position:sticky;top:0;background:var(--bg);z-index:5;border-bottom:1px solid var(--line)}
  .controls input[type=range]{flex:1;min-width:220px;accent-color:#f0883e}
  button{background:var(--panel);color:var(--fg);border:1px solid var(--line);
    border-radius:8px;padding:6px 14px;cursor:pointer;font-size:14px}
  button:hover{border-color:#f0883e} #layerLabel{font-variant-numeric:tabular-nums;min-width:230px}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:18px;padding:20px 32px}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 18px}
  .card h2{margin:0 0 4px;font-size:16px} .card p{margin:0 0 10px;color:var(--dim);font-size:13px}
  canvas{width:100%;height:auto;display:block} .legend{display:flex;flex-wrap:wrap;gap:6px 14px;margin-top:8px;font-size:13px}
  .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
  #tooltip{position:fixed;pointer-events:none;background:#010409;border:1px solid var(--line);
    border-radius:8px;padding:6px 10px;font-size:13px;display:none;z-index:9;max-width:320px}
  footer{padding:4px 32px 30px;color:var(--dim);font-size:13px;max-width:920px}
  .stat{font-variant-numeric:tabular-nums} b.hot{color:#f0883e}
</style></head><body>
<header>
  <h1>🔬 Neural Microscope <span class="sub">— __MODEL__</span></h1>
  <p class="lede" id="lede"></p>
</header>
<div class="controls">
  <button id="play">▶ Play layers</button>
  <input type="range" id="layer" min="0" step="1">
  <span id="layerLabel"></span>
</div>
<div class="grid">
  <section class="card">
    <h2>Concept space (PCA of this layer)</h2>
    <p>Each point is one word: a concept in one language. Colour = concept,
       label = language. Drag the layer slider and watch points regroup —
       by script early, by meaning in the middle layers.</p>
    <canvas id="pca" width="860" height="620"></canvas>
    <div class="legend" id="legend"></div>
  </section>
  <section class="card">
    <h2>Cross-lingual alignment by layer</h2>
    <p>Mean cosine similarity: same concept in different languages (orange)
       vs different concepts (grey) vs same language, different concept (blue).
       The orange–grey gap is the concept-space signal.</p>
    <canvas id="curve" width="860" height="620"></canvas>
    <p class="stat" id="curveStat"></p>
  </section>
  <section class="card">
    <h2>Similarity matrix (this layer)</h2>
    <p>Every probe against every probe, grouped by concept. Bright blocks on
       the diagonal = the model treats translations of one concept alike.
       Hover for exact values.</p>
    <canvas id="heat" width="860" height="860"></canvas>
  </section>
  <section class="card">
    <h2>Concept-selective neurons (this layer)</h2>
    <p>The neurons whose firing depends most on <i>which concept</i> and least
       on <i>which language</i> (between/within-concept variance ratio).
       Rows = neurons, columns = probes grouped by concept; each row is
       normalised to its own max. Hover for details.</p>
    <canvas id="finger" width="860" height="620"></canvas>
    <p class="stat" id="neuronStat"></p>
  </section>
</div>
<footer id="foot"></footer>
<div id="tooltip"></div>
<script>
const D = __DATA__;
const COLORS = ["#f0883e","#58a6ff","#3fb950","#bc8cff","#f778ba","#e3b341","#39c5cf","#ff7b72","#a5d6ff","#ffa657"];
const conceptColor = {}; D.concepts.forEach((c,i)=>conceptColor[c]=COLORS[i%COLORS.length]);
const n = D.labels.length, L = D.layers.length;
const $ = id => document.getElementById(id);
const tooltip = $("tooltip");
function showTip(ev, text){ tooltip.style.display="block"; tooltip.textContent=text;
  tooltip.style.left=(ev.clientX+14)+"px"; tooltip.style.top=(ev.clientY+14)+"px"; }
function hideTip(){ tooltip.style.display="none"; }

$("lede").textContent =
  `The same ${D.concepts.length} concepts, written in ${D.languages.length} languages ` +
  `(${D.languages.map(l=>D.language_names[l]).join(" · ")}), fed through ${D.model}. ` +
  `Every number below is a real hidden state, ${D.pooling}-pooled over each word's tokens. ` +
  `Peak alignment is at layer ${D.best_layer} of ${L-1}.`;
$("legend").innerHTML = D.concepts.map(c =>
  `<span><span class="dot" style="background:${conceptColor[c]}"></span>${c}</span>`).join("");
$("foot").textContent =
  "Method: hidden states extracted at the embedding layer and after every transformer block; " +
  "cosine similarity on per-neuron z-scored pooled vectors (raw residual-stream cosine saturates " +
  "near 1.0 in middle layers — massive activations hide the geometry); PCA per layer; " +
  "neuron selectivity = between-concept variance / within-concept (across-language) variance. " +
  "Single words, no carrier sentence — early layers therefore also encode script and tokenisation. " +
  "Built with TensorCinema's Neural Microscope; the data is the model's, not an illustration.";

const slider = $("layer"); slider.max = L-1; slider.value = D.best_layer;

function drawPCA(layer){
  const cv=$("pca"), ctx=cv.getContext("2d"), W=cv.width, H=cv.height, pad=46;
  ctx.clearRect(0,0,W,H);
  const pts=D.layers[layer].pca;
  const xs=pts.map(p=>p[0]), ys=pts.map(p=>p[1]);
  const [x0,x1]=[Math.min(...xs),Math.max(...xs)], [y0,y1]=[Math.min(...ys),Math.max(...ys)];
  const sx=v=>pad+(v-x0)/Math.max(x1-x0,1e-9)*(W-2*pad);
  const sy=v=>H-pad-(v-y0)/Math.max(y1-y0,1e-9)*(H-2*pad);
  ctx.strokeStyle="#30363d"; ctx.strokeRect(pad,pad,W-2*pad,H-2*pad);
  ctx.fillStyle="#8b949e"; ctx.font="22px sans-serif";
  const [v1,v2]=D.layers[layer].pca_var;
  ctx.fillText(`PC1 (${(v1*100).toFixed(1)}% var)`, W/2-90, H-12);
  ctx.save(); ctx.translate(20,H/2+90); ctx.rotate(-Math.PI/2);
  ctx.fillText(`PC2 (${(v2*100).toFixed(1)}% var)`,0,0); ctx.restore();
  pts.forEach((p,i)=>{
    const lab=D.labels[i];
    ctx.beginPath(); ctx.arc(sx(p[0]),sy(p[1]),11,0,7);
    ctx.fillStyle=conceptColor[lab.concept]; ctx.fill();
    ctx.strokeStyle="#0d1117"; ctx.lineWidth=2; ctx.stroke();
    ctx.fillStyle="#e6edf3"; ctx.font="bold 19px sans-serif"; ctx.textAlign="center";
    ctx.fillText(lab.lang, sx(p[0]), sy(p[1])+6); ctx.textAlign="left";
  });
  cv.onmousemove=ev=>{
    const r=cv.getBoundingClientRect();
    const mx=(ev.clientX-r.left)*W/r.width, my=(ev.clientY-r.top)*H/r.height;
    let best=-1,bd=1e9;
    pts.forEach((p,i)=>{const d=(sx(p[0])-mx)**2+(sy(p[1])-my)**2; if(d<bd){bd=d;best=i;}});
    if(best>=0&&bd<900){const l=D.labels[best];
      showTip(ev,`${l.text} — ${l.concept} in ${D.language_names[l.lang]}`);} else hideTip();
  };
  cv.onmouseleave=hideTip;
}

function drawCurve(layer){
  const cv=$("curve"), ctx=cv.getContext("2d"), W=cv.width, H=cv.height, pad=56;
  ctx.clearRect(0,0,W,H);
  const series=[
    ["same_concept","#f0883e","same concept, diff language"],
    ["same_language","#58a6ff","same language, diff concept"],
    ["diff_concept","#8b949e","different concept"]];
  let lo=1,hi=-1;
  D.layers.forEach(l=>series.forEach(([k])=>{lo=Math.min(lo,l.alignment[k]);hi=Math.max(hi,l.alignment[k]);}));
  lo=Math.floor(lo*10)/10-0.05; hi=Math.ceil(hi*10)/10+0.05;
  const sx=i=>pad+i/(L-1)*(W-2*pad), sy=v=>H-pad-(v-lo)/(hi-lo)*(H-2*pad);
  ctx.strokeStyle="#30363d"; ctx.fillStyle="#8b949e"; ctx.font="20px sans-serif";
  for(let g=lo;g<=hi+1e-9;g+=0.2){ctx.beginPath();ctx.moveTo(pad,sy(g));ctx.lineTo(W-pad,sy(g));ctx.stroke();
    ctx.fillText(g.toFixed(1),8,sy(g)+6);}
  ctx.fillText("layer",W/2-24,H-10);
  series.forEach(([k,color,name],si)=>{
    ctx.beginPath(); ctx.strokeStyle=color; ctx.lineWidth=3.5;
    D.layers.forEach((l,i)=>{const x=sx(i),y=sy(l.alignment[k]); i?ctx.lineTo(x,y):ctx.moveTo(x,y);});
    ctx.stroke();
    ctx.fillStyle=color; ctx.fillRect(pad+6,pad+si*30-16,26,5);
    ctx.fillStyle="#e6edf3"; ctx.fillText(name,pad+42,pad+si*30);
  });
  ctx.strokeStyle="#f0883e"; ctx.setLineDash([6,6]); ctx.lineWidth=2;
  ctx.beginPath(); ctx.moveTo(sx(layer),pad); ctx.lineTo(sx(layer),H-pad); ctx.stroke();
  ctx.setLineDash([]);
  const a=D.layers[layer].alignment;
  $("curveStat").innerHTML =
    `Layer ${layer}: same-concept <b class="hot">${a.same_concept.toFixed(3)}</b> · ` +
    `different-concept ${a.diff_concept.toFixed(3)} · gap <b class="hot">${a.gap>=0?"+":""}${a.gap.toFixed(3)}</b>` +
    (layer===D.best_layer?" · ← peak alignment":"");
}

function heatColor(v){ // diverging blue -> dark -> orange, v in [-1,1]
  const t=Math.max(-1,Math.min(1,v));
  const c=t<0?[88,166,255]:[240,136,62], a=Math.abs(t);
  return `rgb(${Math.round(22+(c[0]-22)*a)},${Math.round(27+(c[1]-27)*a)},${Math.round(34+(c[2]-34)*a)})`;
}
function drawHeat(layer){
  const cv=$("heat"), ctx=cv.getContext("2d"), W=cv.width, pad=8;
  const cell=(W-2*pad)/n, cos=D.layers[layer].cosine;
  ctx.clearRect(0,0,W,W);
  for(let i=0;i<n;i++)for(let j=0;j<n;j++){
    ctx.fillStyle=heatColor(cos[i][j]);
    ctx.fillRect(pad+j*cell,pad+i*cell,cell-0.5,cell-0.5);
  }
  // concept block separators
  ctx.strokeStyle="#e6edf3"; ctx.lineWidth=1.6;
  let start=0;
  for(let i=1;i<=n;i++){
    if(i===n||D.labels[i].concept!==D.labels[start].concept){
      ctx.strokeRect(pad+start*cell,pad+start*cell,(i-start)*cell,(i-start)*cell);
      start=i;
    }
  }
  cv.onmousemove=ev=>{
    const r=cv.getBoundingClientRect();
    const j=Math.floor(((ev.clientX-r.left)*W/r.width-pad)/cell);
    const i=Math.floor(((ev.clientY-r.top)*W/r.width-pad)/cell);
    if(i>=0&&i<n&&j>=0&&j<n){
      const a=D.labels[i],b=D.labels[j];
      showTip(ev,`${a.text} (${a.concept}/${a.lang}) × ${b.text} (${b.concept}/${b.lang}) = ${cos[i][j].toFixed(3)}`);
    } else hideTip();
  };
  cv.onmouseleave=hideTip;
}

function drawFinger(layer){
  const cv=$("finger"), ctx=cv.getContext("2d"), W=cv.width, H=cv.height, pad=8;
  const rows=D.layers[layer].fingerprint, k=rows.length;
  const cw=(W-2*pad)/n, ch=(H-2*pad)/k;
  ctx.clearRect(0,0,W,H);
  rows.forEach((row,r)=>row.forEach((v,j)=>{
    ctx.fillStyle=heatColor(v);
    ctx.fillRect(pad+j*cw,pad+r*ch,cw-0.5,ch-1.5);
  }));
  const top=D.layers[layer].neurons.slice(0,5)
    .map(x=>`#${x.id}→${x.concept} (F=${x.score.toFixed(1)})`).join(" · ");
  const m=D.layers[layer].massive;
  $("neuronStat").textContent=`Top selective neurons at layer ${layer}: ${top}` +
    (m.share>0.5?` · ⚠ massive neuron #${m.id} holds ${(m.share*100).toFixed(0)}% of raw variance here`:"");
  cv.onmousemove=ev=>{
    const r=cv.getBoundingClientRect();
    const j=Math.floor(((ev.clientX-r.left)*W/r.width-pad)/cw);
    const row=Math.floor(((ev.clientY-r.top)*H/r.height-pad)/ch);
    if(row>=0&&row<k&&j>=0&&j<n){
      const neu=D.layers[layer].neurons[row], lab=D.labels[j];
      showTip(ev,`neuron #${neu.id} (prefers ${neu.concept}, F=${neu.score.toFixed(1)}) × `+
        `${lab.text} (${lab.concept}/${lab.lang}): ${rows[row][j].toFixed(2)} of row max`);
    } else hideTip();
  };
  cv.onmouseleave=hideTip;
}

function render(){
  const layer=+slider.value;
  $("layerLabel").textContent =
    `Layer ${layer} / ${L-1}` + (layer===0?" (embeddings)":layer===L-1?" (final)":"") +
    (layer===D.best_layer?" · peak alignment ★":"");
  drawPCA(layer); drawCurve(layer); drawHeat(layer); drawFinger(layer);
}
slider.addEventListener("input",render);
let timer=null;
$("play").onclick=()=>{
  if(timer){clearInterval(timer);timer=null;$("play").textContent="▶ Play layers";return;}
  $("play").textContent="⏸ Pause";
  if(+slider.value>=L-1) slider.value=0;
  timer=setInterval(()=>{
    slider.value=+slider.value+1; render();
    if(+slider.value>=L-1){clearInterval(timer);timer=null;$("play").textContent="▶ Play layers";}
  },650);
};
document.addEventListener("keydown",ev=>{
  if(ev.key==="ArrowRight"&&+slider.value<L-1){slider.value=+slider.value+1;render();}
  if(ev.key==="ArrowLeft"&&+slider.value>0){slider.value=+slider.value-1;render();}
});
render();
</script></body></html>
"""
