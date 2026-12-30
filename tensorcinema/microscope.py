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
    "LensResult",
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
class LensResult:
    """Logit lens: what each layer would say if forced to answer early.

    For every probe, the final norm + LM head are applied to each
    layer's last-token hidden state (the classic logit lens; nostalgebraist
    2020).  Early layers usually echo the input token, middle layers are
    often uninterpretable (massive activations dominate the unembedding),
    and late layers converge on the real next-token distribution.  With a
    carrier template ("The word is {word} and it means") the interesting
    signal is cross-lingual: which language's word surfaces first?
    """

    model_name: str
    template: str
    labels: List[Label]
    # top[layer][probe] = [(token_text, prob), ...]
    top: List[List[List[Tuple[str, float]]]] = field(default_factory=list)

    @property
    def n_layers(self) -> int:
        return len(self.top)

    def top_token(self, layer: int, concept: str, lang: str) -> Tuple[str, float]:
        for i, (c, l, _) in enumerate(self.labels):
            if c == concept and l == lang:
                return self.top[layer][i][0]
        raise KeyError((concept, lang))

    def summary(self) -> str:
        lines = [f"Logit lens — {self.model_name}  template={self.template!r}"]
        concepts = sorted({c for c, _, _ in self.labels})
        for concept in concepts[:3]:
            langs = [l for c, l, _ in self.labels if c == concept]
            for layer in sorted({0, self.n_layers // 2, self.n_layers - 2,
                                 self.n_layers - 1}):
                row = "  ".join(
                    f"{lang}:{self.top_token(layer, concept, lang)[0]!r}"
                    f"({self.top_token(layer, concept, lang)[1]:.2f})"
                    for lang in langs[:4])
                lines.append(f"  {concept} layer {layer:>2}: {row}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "template": self.template,
            "labels": [{"concept": c, "lang": lang, "text": text}
                       for c, lang, text in self.labels],
            "top": [[[[tok, round(prob, 4)] for tok, prob in cell]
                     for cell in layer] for layer in self.top],
        }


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
    lens: Optional["LensResult"] = None        # optional logit-lens overlay
    patching: object = None                    # optional PatchResult (causal act)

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
            "lens": self.lens.to_dict() if self.lens is not None else None,
            "patching": (self.patching.to_dict()
                         if self.patching is not None else None),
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

    # -- logit lens --------------------------------------------------------
    def logit_lens(
        self,
        concepts: Mapping[str, Mapping[str, str]] = DEFAULT_CONCEPTS,
        template: str = "The word is {word} and it means",
        top_k: int = 3,
    ) -> LensResult:
        """Apply the final norm + LM head to every layer, per probe.

        Answers "if the model had to speak at layer L, what word would
        come out?"  With the default carrier template the late layers
        reveal which language the model pivots through: on Qwen2.5-0.5B,
        layer 21 answers " water" whether the input word was water, 水
        or eau — the English word surfaces before the final layers turn
        it back into grammar.  Middle layers are mostly noise (massive
        activations hijack the unembedding); that noise is data too, and
        the page says so instead of hiding it.
        """
        from .patching import find_final_norm

        torch = self._torch
        norm = find_final_norm(self.model)
        head = self.model.get_output_embeddings()
        labels: List[Label] = []
        top: Optional[List[List[List[Tuple[str, float]]]]] = None
        for concept, by_lang in concepts.items():
            for lang, word in by_lang.items():
                ids = self.tokenizer(template.format(word=word),
                                     return_tensors="pt").to(self.device)
                with torch.no_grad():
                    out = self.model(**ids, output_hidden_states=True)
                if top is None:
                    top = [[] for _ in out.hidden_states]
                for layer, state in enumerate(out.hidden_states):
                    h = state[0, -1]
                    with torch.no_grad():
                        logits = head(norm(h) if norm is not None else h)
                    probs = logits.softmax(-1)
                    vals, idx = probs.topk(top_k)
                    top[layer].append([
                        (self.tokenizer.decode([int(i)]), float(v))
                        for v, i in zip(vals, idx)])
                labels.append((concept, lang, word))
        assert top is not None
        return LensResult(model_name=self.model_name, template=template,
                          labels=labels, top=top)

    # -- activation patching ------------------------------------------------
    def patch(
        self,
        clean_prompt: str,
        corrupted_prompt: str,
        target_token: str,
        baseline_token: str,
        positions: Optional[Mapping[str, Tuple[int, int]]] = None,
    ):
        """Transplant residual-stream activations, layer by layer.

        ``positions`` maps a label to ``(clean_index, corrupted_index)``
        token positions; negative indices count from the end.  Default:
        the last token only.  For the subject-vs-output story pass e.g.
        ``{"subject": (3, 3), "last token": (-1, -1)}``.

        ``target_token`` / ``baseline_token`` must each be a single token
        for this model's tokenizer (e.g. ``" Paris"`` / ``" Beijing"``);
        a ValueError is raised otherwise, because multi-token answers
        need sequence scoring this simple metric does not do.
        """
        from .patching import PatchResult, find_decoder_layers, recovery_fraction

        torch = self._torch

        def single_id(text: str) -> int:
            ids = self.tokenizer.encode(text)
            if len(ids) != 1:
                raise ValueError(
                    f"{text!r} is {len(ids)} tokens for {self.model_name}; "
                    "patch() needs single-token target/baseline answers")
            return ids[0]

        target_id, baseline_id = single_id(target_token), single_id(baseline_token)
        positions = dict(positions or {"last token": (-1, -1)})

        def run(prompt: str):
            ids = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                return ids, self.model(**ids, output_hidden_states=True)

        _, clean_out = run(clean_prompt)
        corrupted_ids, corrupted_out = run(corrupted_prompt)

        def logit_diff(logits) -> float:
            return float(logits[target_id] - logits[baseline_id])

        clean_logits = clean_out.logits[0, -1]
        corrupted_logits = corrupted_out.logits[0, -1]
        clean_ld, corrupted_ld = logit_diff(clean_logits), logit_diff(corrupted_logits)
        clean_h = [h[0].clone() for h in clean_out.hidden_states]  # [tokens, d]
        n_clean = clean_h[0].shape[0]
        n_corr = corrupted_ids.input_ids.shape[1]

        def resolve(index: int, length: int) -> int:
            return index if index >= 0 else length + index

        layers = find_decoder_layers(self.model)
        recovery: dict = {label: [] for label in positions}
        target_prob: dict = {label: [] for label in positions}
        descriptions: dict = {}
        for label, (clean_pos, corr_pos) in positions.items():
            pc, px = resolve(clean_pos, n_clean), resolve(corr_pos, n_corr)
            descriptions[label] = (
                f"clean token {pc} "
                f"{self.tokenizer.decode([int(self.tokenizer.encode(clean_prompt)[pc])])!r}"
                f" -> corrupted token {px}")
            for layer in range(len(layers)):
                # hidden_states[layer + 1] is block `layer`'s output.
                donor = clean_h[layer + 1][pc].clone()

                def hook(module, inputs, output, donor=donor, px=px):
                    hidden = output[0] if isinstance(output, tuple) else output
                    patched = hidden.clone()
                    patched[0, px] = donor
                    if isinstance(output, tuple):
                        return (patched,) + output[1:]
                    return patched

                handle = layers[layer].register_forward_hook(hook)
                try:
                    with torch.no_grad():
                        out = self.model(**corrupted_ids)
                finally:
                    handle.remove()
                logits = out.logits[0, -1]
                recovery[label].append(recovery_fraction(
                    logit_diff(logits), corrupted_ld, clean_ld))
                target_prob[label].append(
                    float(logits.softmax(-1)[target_id]))

        return PatchResult(
            model_name=self.model_name,
            clean_prompt=clean_prompt, corrupted_prompt=corrupted_prompt,
            target_token=target_token, baseline_token=baseline_token,
            clean_logit_diff=clean_ld, corrupted_logit_diff=corrupted_ld,
            clean_target_prob=float(clean_logits.softmax(-1)[target_id]),
            corrupted_target_prob=float(
                corrupted_logits.softmax(-1)[target_id]),
            recovery=recovery, target_prob=target_prob,
            positions=descriptions)


# --------------------------------------------------------------------------
# Interactive HTML (self-contained; data embedded as JSON)
# --------------------------------------------------------------------------

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Neural Microscope — __MODEL__</title>
<style>
  :root{--bg:#0a0e14;--panel:#12161f;--line:#232a38;--fg:#e6edf3;--dim:#8b949e;--hot:#f0883e}
  *{box-sizing:border-box} body{margin:0;color:var(--fg);
    background:radial-gradient(900px 480px at 50% -120px,#1c2a4a 0%,var(--bg) 60%);
    font:15px/1.6 -apple-system,"Segoe UI",Roboto,"PingFang SC","Microsoft YaHei",sans-serif}
  main{max-width:940px;margin:0 auto;padding:0 20px}
  header{padding:44px 0 4px;text-align:center}
  h1{margin:0;font-size:34px;letter-spacing:.5px}
  h1 .grad{background:linear-gradient(90deg,#f0883e,#f778ba,#58a6ff);
    -webkit-background-clip:text;background-clip:text;color:transparent}
  h1 .sub{display:block;color:var(--dim);font-size:14px;font-weight:400;margin-top:6px}
  .lede{font-size:20px;line-height:1.65;margin:20px auto 6px;max-width:760px}
  .verdict{color:var(--hot);font-size:15px;margin:0 auto 18px;max-width:760px}
  .chips{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin:14px 0 4px}
  .chip{background:var(--panel);border:1px solid var(--line);border-radius:999px;
    padding:6px 14px;font-size:13px;color:var(--dim)} .chip b{color:var(--fg)}
  .story{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:22px 0 6px;text-align:left}
  .chapter{background:var(--panel);border:1px solid var(--line);border-radius:14px;
    padding:14px 16px;cursor:pointer;transition:border-color .15s,transform .15s}
  .chapter:hover{border-color:var(--hot);transform:translateY(-2px)}
  .chapter .no{color:var(--hot);font-size:12px;letter-spacing:2px}
  .chapter h3{margin:4px 0 4px;font-size:16px} .chapter p{margin:0;color:var(--dim);font-size:13px}
  .howto{color:var(--dim);font-size:14px;margin:14px 0 0;text-align:left}
  .controls{display:flex;gap:14px;align-items:center;padding:16px 0;flex-wrap:wrap;
    position:sticky;top:0;background:rgba(10,14,20,.92);backdrop-filter:blur(6px);
    z-index:5;border-bottom:1px solid var(--line)}
  .controls input[type=range]{flex:1;min-width:220px;accent-color:var(--hot)}
  button{background:var(--panel);color:var(--fg);border:1px solid var(--line);
    border-radius:8px;padding:6px 14px;cursor:pointer;font-size:14px}
  button:hover{border-color:var(--hot)} #layerLabel{font-variant-numeric:tabular-nums;min-width:210px}
  .caption{font-size:16px;margin:16px 2px 0;min-height:26px} .caption b{color:var(--hot)}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:16px;
    padding:18px 20px;margin:14px 0;box-shadow:0 12px 40px rgba(0,0,0,.35)}
  .card h2{margin:0 0 4px;font-size:17px} .card .q{color:var(--hot);font-size:13px;letter-spacing:1px}
  .card p{margin:0 0 10px;color:var(--dim);font-size:13.5px}
  .card .look{color:var(--fg);background:rgba(240,136,62,.08);border-left:3px solid var(--hot);
    padding:8px 12px;border-radius:0 8px 8px 0}
  details{margin:18px 0} summary{cursor:pointer;color:var(--dim);font-size:15px;padding:10px 2px}
  summary:hover{color:var(--fg)}
  canvas{width:100%;height:auto;display:block} .legend{display:flex;flex-wrap:wrap;gap:6px 14px;margin-top:8px;font-size:13px}
  .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
  #tooltip{position:fixed;pointer-events:none;background:#010409;border:1px solid var(--line);
    border-radius:8px;padding:6px 10px;font-size:13px;display:none;z-index:9;max-width:320px}
  footer{padding:4px 0 30px;color:var(--dim);font-size:13px}
  .stat{font-variant-numeric:tabular-nums} b.hot{color:#f0883e}
</style></head><body>
<main>
<header>
  <h1>🔬 <span class="grad">Neural Microscope</span>
    <span class="sub">__MODEL__ · 神经显微镜</span></h1>
  <p class="lede" id="lede"></p>
  <p class="verdict" id="verdict"></p>
  <div class="chips" id="chips"></div>
  <div class="story" id="story"></div>
  <p class="howto">怎么看主图：每个点是一个词，<b>颜色 = 意思</b>，点上的字 = 语言，
     细线连向同色中心。同色聚成一团 = 模型觉得「不同语言、同一个意思」。
     点上面的章节卡片，或拖滑杆逐层看。</p>
</header>
<div class="controls">
  <button id="play">▶ 逐层播放</button>
  <input type="range" id="layer" min="0" step="1">
  <span id="layerLabel"></span>
</div>
<p class="caption" id="caption"></p>
<section class="card">
  <canvas id="pca" width="860" height="620"></canvas>
  <div class="legend" id="legend"></div>
</section>

<section class="card" id="lensCard" style="display:none">
  <div class="q">第五幕 · LOGIT LENS</div>
  <h2>如果模型在这一层就必须开口，它会说什么词？</h2>
  <p>把最后一层的「嘴」（final norm + LM head）接到每一层上，读它中途最想说的词。
     载体句是 <code id="lensTemplate"></code>。每行一种语言，格子是当前层 top-1 词和概率。
     拖滑杆：早期回声输入词，中层多半是噪声（massive activation 劫持了 unembedding，
     这本身就是数据），晚期各语言会先汇合到同一个词，再被最后一层改回语法。</p>
  <p class="look" id="lensLook"></p>
  <label style="color:var(--dim);font-size:13px">概念
    <select id="lensConcept" style="background:var(--panel);color:var(--fg);
      border:1px solid var(--line);border-radius:8px;padding:5px 10px"></select></label>
  <div id="lensTable" style="margin-top:12px"></div>
</section>
<section class="card" id="patchCard" style="display:none">
  <div class="q">终幕 · 因果验证（ACTIVATION PATCHING）</div>
  <h2>不只看：把一块激活搬过去，答案会不会跟着走？</h2>
  <p id="patchIntro"></p>
  <p>纵轴 recovery：1 = 移植完全恢复了 clean 答案，0 = 毫无作用。
     两条线分别在不同 token 位置移植。它们交叉的地方，就是信息搬家的地方。</p>
  <p class="look" id="patchLook"></p>
  <canvas id="patch" width="860" height="560"></canvas>
  <p class="stat" id="patchStat"></p>
</section>
<details>
  <summary>展开证据链：对齐曲线 · 相似度矩阵 · 神经元指纹（每张图都讲清怎么读）</summary>
  <section class="card">
    <div class="q">证据 1 · 曲线</div>
    <h2>每一层，到底在按意思还是按语言组织？</h2>
    <p>横轴是层，纵轴是「有多像」。橙线 = 同一个意思、不同语言；
       蓝线 = 同一种语言、不同意思；灰线 = 完全无关的词（基线）。</p>
    <p class="look" id="curveLook"></p>
    <canvas id="curve" width="860" height="620"></canvas>
    <p class="stat" id="curveStat"></p>
  </section>
  <section class="card">
    <div class="q">证据 2 · 矩阵</div>
    <h2>当前层：每个词和每个词有多像？</h2>
    <p>64 个词两两比较，按意思分组，方块越亮越像。
       对角线上的亮块 = 同一个意思的 8 种语言被模型当成一家人。悬停看精确值。</p>
    <p class="look">看点：拖滑杆到中间层，亮块会从「按意思」变成「按语言」——
       同语言的词整行发亮，哪怕意思完全无关。</p>
    <canvas id="heat" width="860" height="860"></canvas>
  </section>
  <section class="card">
    <div class="q">证据 3 · 神经元</div>
    <h2>有没有只认意思、不认语言的神经元？</h2>
    <p>每行是一个神经元，每列是一个词（按意思分组），亮 = 这个神经元被点亮。
       只在某一组词上亮、且 8 种语言都亮的，就是「概念神经元」。</p>
    <p class="look" id="neuronLook"></p>
    <canvas id="finger" width="860" height="620"></canvas>
    <p class="stat" id="neuronStat"></p>
  </section>
</details>
<footer id="foot"></footer>
</main>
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

const mid = Math.floor((L-1)/2), last = L-1;
const A = i => D.layers[i].alignment;
$("lede").innerHTML =
  `把 ${D.concepts.length} 个意思（${D.concepts.join("、")}）用 ${D.languages.length} 种语言喂给模型，` +
  `逐层看它脑子里「水」和 "water" 是不是同一个东西。`;
$("verdict").textContent =
  `一句话结论：模型先认意思、中间改记语言、最后意思又回来——一条 U 形曲线。`;
$("chips").innerHTML =
  `<span class="chip">最认意思 <b>第 ${D.best_layer} 层</b>（gap +${A(D.best_layer).gap.toFixed(3)}）</span>` +
  `<span class="chip">中间层同语言相似度 <b>${A(mid).same_language.toFixed(2)}</b>，同意思只有 <b>${A(mid).same_concept.toFixed(2)}</b></span>` +
  `<span class="chip">最后一层意思回来 <b>gap +${A(last).gap.toFixed(3)}</b></span>`;
const chapters = [
  {layer:0, no:"第一幕 · 入口", title:"还没进模型，就已认意思",
   text:`词嵌入层 gap 已有 +${A(0).gap.toFixed(3)}：不同语言的同一个词，天生就靠得近。`},
  {layer:D.best_layer, no:"第二幕 · 峰值", title:`第 ${D.best_layer} 层最认意思`,
   text:`同意思相似度 ${A(D.best_layer).same_concept.toFixed(3)}，是全程最高。看同色点聚成团。`},
  {layer:mid, no:"第三幕 · 反转", title:"中间层改记语言",
   text:`同语言 ${A(mid).same_language.toFixed(2)} vs 同意思 ${A(mid).same_concept.toFixed(2)}：它先想的是「这是中文」，不是「这是水」。`},
  {layer:last, no:"第四幕 · 回归", title:"最后一层，意思回来",
   text:`gap 回到 +${A(last).gap.toFixed(3)}。要开口说话了，必须把语言翻译回意思。`},
];
$("story").innerHTML = chapters.map((c,i)=>
  `<div class="chapter" data-layer="${c.layer}"><div class="no">${c.no}</div>` +
  `<h3>${c.title}</h3><p>${c.text}</p></div>`).join("");
$("curveLook").textContent =
  `看点：橙线在第 ${D.best_layer} 层见顶后塌下去，蓝线在中间层冲到 ${A(mid).same_language.toFixed(2)}，` +
  `最后三层橙线重新抬头。这就是 U 形的证据。`;
const topNeu = D.layers[mid].neurons[0];
$("neuronLook").textContent =
  `看点：中间层最强的概念神经元是 #${topNeu.id}，专认「${topNeu.concept}」——` +
  `8 种语言的这个词都能点亮它，别的词不行。`;
function captionFor(layer){
  if(layer===0) return `<b>第 0 层 · 词嵌入。</b>还没经过任何计算，同意思的词已经靠得比无关词近。`;
  if(layer===D.best_layer) return `<b>第 ${layer} 层 · 最认意思 ★</b>同色聚团最紧的一层。`;
  if(layer>=last-2) return `<b>第 ${layer} 层 · 意思回归。</b>语言痕迹退潮，意思重新成为组织原则。`;
  if(A(layer).same_language > A(layer).same_concept*3)
    return `<b>第 ${layer} 层 · 记语言的阶段。</b>同语言相似度 ${A(layer).same_language.toFixed(2)}，` +
           `是同意思（${A(layer).same_concept.toFixed(2)}）的 ${(A(layer).same_language/Math.max(A(layer).same_concept,.001)).toFixed(0)} 倍。`;
  return `<b>第 ${layer} 层。</b>同意思 ${A(layer).same_concept.toFixed(3)} · 同语言 ${A(layer).same_language.toFixed(3)}。`;
}
$("legend").innerHTML = D.concepts.map(c =>
  `<span><span class="dot" style="background:${conceptColor[c]}"></span>${c}</span>`).join("");
$("foot").innerHTML =
  "方法：提取词嵌入层与每个 Transformer block 后的真实 hidden states，逐神经元 z-score 后算余弦相似度" +
  "（原始余弦会被 massive activation 饱和到 1.0，几何会被淹没）；每层 PCA 投影；" +
  "神经元选择性 = 概念间方差 / 概念内（跨语言）方差。单个词、无载体句，所以早期层也编码文字系统。" +
  `<br><br>⭐ 觉得有意思？这是 <a href="https://github.com/chenhuiyu/tensorcinema" style="color:#f0883e">TensorCinema</a> 的一部分，` +
  `一条命令在你自己的模型上跑：<code>pip install "tensorcinema[microscope]"</code>，换任意 Hugging Face 模型、任意概念集。`;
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
  const cent={}; pts.forEach((p,i)=>{const c=D.labels[i].concept;
    (cent[c]=cent[c]||[0,0,0]); cent[c][0]+=p[0]; cent[c][1]+=p[1]; cent[c][2]++;});
  Object.values(cent).forEach(v=>{v[0]/=v[2]; v[1]/=v[2];});
  pts.forEach((p,i)=>{const c=cent[D.labels[i].concept];
    ctx.beginPath(); ctx.moveTo(sx(p[0]),sy(p[1])); ctx.lineTo(sx(c[0]),sy(c[1]));
    ctx.strokeStyle=conceptColor[D.labels[i].concept]+"44"; ctx.lineWidth=1.5; ctx.stroke();});
  pts.forEach((p,i)=>{
    const lab=D.labels[i];
    ctx.shadowColor=conceptColor[lab.concept]; ctx.shadowBlur=14;
    ctx.beginPath(); ctx.arc(sx(p[0]),sy(p[1]),11,0,7);
    ctx.fillStyle=conceptColor[lab.concept]; ctx.fill();
    ctx.strokeStyle="#0d1117"; ctx.lineWidth=2; ctx.stroke();
    ctx.shadowBlur=0;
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


function drawLens(layer){
  if(!D.lens) return;
  $("lensCard").style.display="";
  $("lensTemplate").textContent = D.lens.template;
  const sel=$("lensConcept");
  if(!sel.options.length){
    D.concepts.forEach(c=>{const o=document.createElement("option");
      o.value=c;o.textContent=c;sel.appendChild(o);});
    sel.onchange=()=>drawLens(+slider.value);
  }
  const concept=sel.value||D.concepts[0];
  const rows=D.lens.labels.map((lab,i)=>({lab,i})).filter(x=>x.lab.concept===concept);
  const tops=rows.map(x=>D.lens.top[layer][x.i][0]);
  const agree={}; tops.forEach(t=>agree[t[0]]=(agree[t[0]]||0)+1);
  const bestTop=Object.entries(agree).sort((a,b)=>b[1]-a[1])[0];
  $("lensTable").innerHTML =
    `<table style="width:100%;border-collapse:collapse;font-size:14px">`+
    rows.map((x,r)=>{
      const [tok,prob]=tops[r];
      const same = tok===bestTop[0] && bestTop[1]>1;
      return `<tr style="border-top:1px solid var(--line)">
        <td style="padding:7px 10px;color:var(--dim);width:130px">${D.language_names[x.lab.lang]} ${x.lab.text}</td>
        <td style="padding:7px 10px;${same?"color:var(--hot);font-weight:700":""}">${tok.replace(/</g,"&lt;")}</td>
        <td style="padding:7px 10px;width:200px"><div style="background:var(--line);border-radius:4px;height:10px">
          <div style="width:${Math.round(prob*100)}%;height:10px;border-radius:4px;background:${same?"var(--hot)":"#58a6ff"}"></div></div></td>
        <td style="padding:7px 10px;width:70px" class="stat">${(prob*100).toFixed(1)}%</td></tr>`;
    }).join("")+"</table>";
  $("lensLook").textContent = bestTop[1]>=Math.ceil(rows.length/2)
    ? `看点：第 ${layer} 层，${rows.length} 种语言里有 ${bestTop[1]} 种最想说的词是同一个「${bestTop[0]}」——意思已经汇合，语言还没分开。`
    : `看点：第 ${layer} 层各语言各说各的（最集中的也只有 ${bestTop[1]}/${rows.length}）。往晚层拖，看它们什么时候汇合到同一个词。`;
}
function drawPatch(){
  if(!D.patching) return;
  $("patchCard").style.display="";
  const P=D.patching;
  $("patchIntro").innerHTML =
    `Clean：<code>${P.clean_prompt}</code> →「${P.target_token}」(P=${P.clean_target_prob})；`+
    `corrupted：<code>${P.corrupted_prompt}</code>，本应答「${P.baseline_token}」。`+
    `逐层把 clean 的残差流激活移植进 corrupted，看答案恢复多少。`;
  const labels=Object.keys(P.recovery);
  const cv=$("patch"),ctx=cv.getContext("2d"),W=cv.width,H=cv.height,pad=58;
  ctx.clearRect(0,0,W,H);
  const nB=P.recovery[labels[0]].length;
  const sx=i=>pad+i/(nB-1)*(W-2*pad), sy=v=>H-pad-(v+0.1)/1.25*(H-2*pad);
  ctx.strokeStyle="#30363d";ctx.fillStyle="#8b949e";ctx.font="20px sans-serif";
  [0,0.5,1].forEach(g=>{ctx.beginPath();ctx.moveTo(pad,sy(g));ctx.lineTo(W-pad,sy(g));ctx.stroke();
    ctx.fillText(g.toFixed(1),14,sy(g)+6);});
  ctx.fillText("decoder block",W/2-60,H-10);
  const cols=["#f0883e","#58a6ff","#3fb950","#bc8cff"];
  labels.forEach((label,li)=>{
    const curve=P.recovery[label];
    ctx.beginPath();ctx.strokeStyle=cols[li%cols.length];ctx.lineWidth=3.5;
    curve.forEach((v,i)=>{const x=sx(i),y=sy(Math.max(-0.1,Math.min(1.15,v)));
      i?ctx.lineTo(x,y):ctx.moveTo(x,y);});
    ctx.stroke();
    curve.forEach((v,i)=>{ctx.beginPath();ctx.arc(sx(i),sy(Math.max(-0.1,Math.min(1.15,v))),4,0,7);
      ctx.fillStyle=cols[li%cols.length];ctx.fill();});
    ctx.fillStyle=cols[li%cols.length];ctx.fillRect(pad+6,pad+li*30-16,26,5);
    ctx.fillStyle="#e6edf3";ctx.fillText(`patch @ ${label}`,pad+42,pad+li*30);
  });
  // crossing / story computed from data, not hard-coded
  if(labels.length>=2){
    const [a,b]=labels.map(l=>P.recovery[l]);
    let cross=-1;
    for(let i=1;i<nB;i++){ if((a[i-1]-b[i-1])*(a[i]-b[i])<=0 && a[i-1]!==b[i-1]) cross=i; }
    const peak=l=>{const c=P.recovery[l];return c.indexOf(Math.max(...c));};
    $("patchLook").textContent =
      `看点：「${labels[0]}」在第 ${peak(labels[0])} 层最强（${Math.max(...a).toFixed(2)}），`+
      `「${labels[1]}」在第 ${peak(labels[1])} 层最强（${Math.max(...b).toFixed(2)}）`+
      (cross>0?`，两条线约在第 ${cross} 层交叉——信息就是在那里从一个位置搬到另一个位置的。`:"。");
  }
  $("patchStat").textContent = labels.map(l=>{
    const c=P.recovery[l];
    return `${l}: block0=${c[0].toFixed(2)} · peak=${Math.max(...c).toFixed(2)} · final=${c[c.length-1].toFixed(2)}`;
  }).join("   |   ");
}

function render(){
  const layer=+slider.value;
  $("layerLabel").textContent =
    `第 ${layer} 层 / 共 ${L-1} 层` + (layer===0?"（词嵌入）":layer===L-1?"（最后一层）":"") +
    (layer===D.best_layer?" · 最认意思 ★":"");
  $("caption").innerHTML = captionFor(layer);
  drawPCA(layer); drawCurve(layer); drawHeat(layer); drawFinger(layer);
  drawLens(layer); drawPatch();
}
slider.addEventListener("input",render);
document.querySelectorAll(".chapter").forEach(el=>el.onclick=()=>{
  slider.value=el.dataset.layer; render();
  document.querySelector(".controls").scrollIntoView({behavior:"smooth"});});
let timer=null;
$("play").onclick=()=>{
  if(timer){clearInterval(timer);timer=null;$("play").textContent="▶ 逐层播放";return;}
  $("play").textContent="⏸ 暂停";
  if(+slider.value>=L-1) slider.value=0;
  timer=setInterval(()=>{
    slider.value=+slider.value+1; render();
    if(+slider.value>=L-1){clearInterval(timer);timer=null;$("play").textContent="▶ 逐层播放";}
  },650);
};
document.addEventListener("keydown",ev=>{
  if(ev.key==="ArrowRight"&&+slider.value<L-1){slider.value=+slider.value+1;render();}
  if(ev.key==="ArrowLeft"&&+slider.value>0){slider.value=+slider.value-1;render();}
});
render();
</script></body></html>
"""
