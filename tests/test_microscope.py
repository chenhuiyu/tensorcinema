"""Neural Microscope analysis tests — synthetic activations, known geometry.

Layer 0 is built to cluster by language, layer 1 by concept.  The analysis
must find exactly that: negative alignment gap at layer 0, peak at layer 1,
and concept-selective neurons only where concepts actually separate.
No model download needed: analyze() is pure NumPy.
"""
import numpy as np
import pytest

from tensorcinema.microscope import DEFAULT_CONCEPTS, analyze


def _synthetic(seed=0):
    rng = np.random.default_rng(seed)
    labels = [(c, lang, w) for c, by_lang in DEFAULT_CONCEPTS.items()
              for lang, w in by_lang.items()]
    concepts = sorted({c for c, _, _ in labels})
    langs = sorted({lang for _, lang, _ in labels})
    cvec = {c: rng.normal(size=64) for c in concepts}
    lvec = {lang: rng.normal(size=64) for lang in langs}
    hidden = np.stack([
        np.stack([lvec[lang] + 0.1 * rng.normal(size=64)
                  for _, lang, _ in labels]),          # language layer
        np.stack([cvec[c] + 0.1 * rng.normal(size=64)
                  for c, _, _ in labels]),             # concept layer
    ]).astype(np.float32)
    return hidden, labels


def test_alignment_finds_concept_layer():
    hidden, labels = _synthetic()
    result = analyze(hidden, labels, model_name="synthetic")
    assert result.best_layer == 1
    assert result.alignment[0]["gap"] < 0          # script/language wins
    assert result.alignment[1]["gap"] > 0.9        # meaning wins
    assert result.alignment[0]["same_language"] > 0.9
    assert result.alignment[1]["same_concept"] > 0.9


def test_selective_neurons_only_at_concept_layer():
    hidden, labels = _synthetic()
    result = analyze(hidden, labels)
    top_concept = result.top_neurons(1, k=5)
    top_language = result.top_neurons(0, k=5)
    assert top_concept[0][1] > 10 * max(top_language[0][1], 1.0)
    assert all(c in result.concepts for _, _, c in top_concept)


def test_pca_and_cosine_shapes():
    hidden, labels = _synthetic()
    result = analyze(hidden, labels)
    n = len(labels)
    for layer in range(result.n_layers):
        assert result.pca_coords[layer].shape == (n, 2)
        assert result.cosine[layer].shape == (n, n)
        assert np.allclose(np.diag(result.cosine[layer]), 1.0, atol=1e-6)
        assert result.pca_var[layer].sum() <= 1.0 + 1e-9


def test_export_html_is_self_contained(tmp_path):
    hidden, labels = _synthetic()
    result = analyze(hidden, labels, model_name="synthetic")
    out = tmp_path / "microscope.html"
    result.export_html(str(out))
    page = out.read_text(encoding="utf-8")
    assert "Neural Microscope" in page
    assert "synthetic" in page
    # No external assets (scripts/styles/images); a plain GitHub anchor is fine.
    assert 'src="http' not in page and "href=\"http" not in page.replace(
        'href="https://github.com/chenhuiyu/tensorcinema"', "")
    assert "水" in page  # probe words embedded


def test_analyze_rejects_bad_shapes():
    with pytest.raises(ValueError):
        analyze(np.zeros((4, 8)), [("a", "en", "a")])       # not 3D
    with pytest.raises(ValueError):
        analyze(np.zeros((2, 3, 8)), [("a", "en", "a")])    # label mismatch


def test_default_concepts_are_balanced():
    langs = None
    for by_lang in DEFAULT_CONCEPTS.values():
        if langs is None:
            langs = set(by_lang)
        assert set(by_lang) == langs
    assert len(DEFAULT_CONCEPTS) >= 6 and len(langs) >= 6


def test_zscore_recovers_geometry_under_massive_activation():
    """A giant shared direction saturates raw cosine; z-scoring recovers it."""
    hidden, labels = _synthetic()
    concept_layer = hidden[1].copy()
    rng = np.random.default_rng(1)
    concept_layer[:, 0] += 1000.0 + 100.0 * rng.normal(size=len(labels))
    concept_layer[:, 1] += 500.0           # massive-activation neurons
    stacked = np.stack([hidden[0], concept_layer])
    raw = analyze(stacked, labels, normalize="none")
    zscored = analyze(stacked, labels, normalize="zscore")
    assert raw.alignment[1]["same_concept"] > 0.99   # saturated, meaningless
    assert zscored.alignment[1]["gap"] > 0.5         # geometry recovered
    neuron, share = zscored.massive[1]
    assert share > 0.9                               # diagnostic flags it
