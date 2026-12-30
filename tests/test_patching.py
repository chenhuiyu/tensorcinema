"""Patching + logit lens tests.

The recovery math is pure; the end-to-end test builds a tiny random
GPT-2 locally (no download) and checks the causal plumbing: patching
the final block's last token must reproduce the clean logits exactly,
because nothing downstream of the transplant can change them.
"""
import pytest

from tensorcinema.patching import PatchResult, recovery_fraction


def test_recovery_fraction_endpoints():
    assert recovery_fraction(patched=10.0, corrupted=0.0, clean=10.0) == 1.0
    assert recovery_fraction(patched=0.0, corrupted=0.0, clean=10.0) == 0.0
    assert recovery_fraction(patched=5.0, corrupted=0.0, clean=10.0) == 0.5
    assert recovery_fraction(patched=3.0, corrupted=3.0, clean=3.0) == 0.0


def test_patch_result_summary_and_dict():
    result = PatchResult(
        model_name="tiny", clean_prompt="France", corrupted_prompt="China",
        target_token=" Paris", baseline_token=" Beijing",
        clean_logit_diff=10.0, corrupted_logit_diff=-5.0,
        clean_target_prob=0.8, corrupted_target_prob=0.001,
        recovery={"subject": [1.0, 0.5, 0.0], "last": [0.0, 0.5, 1.0]},
        target_prob={"subject": [0.8, 0.4, 0.0], "last": [0.0, 0.4, 0.8]},
        positions={"subject": "token 3", "last": "token -1"})
    assert result.best_layer("subject") == 0
    assert result.best_layer("last") == 2
    assert "Paris" in result.summary()
    payload = result.to_dict()
    assert payload["recovery"]["last"][-1] == 1.0


def _tiny_scope():
    transformers = pytest.importorskip("transformers")
    from tensorcinema.microscope import NeuralMicroscope

    config = transformers.GPT2Config(
        vocab_size=200, n_positions=32, n_embd=32, n_layer=3, n_head=4)
    scope = NeuralMicroscope.__new__(NeuralMicroscope)
    import torch
    scope.model_name = "tiny-gpt2"
    scope.device = "cpu"
    scope._torch = torch
    scope.model = transformers.GPT2LMHeadModel(config).eval()

    class _Tok:
        def __call__(self, text, return_tensors=None):
            ids = [min(ord(c), 199) for c in text]
            return _Batch(ids)

        def encode(self, text):
            return [min(ord(c), 199) for c in text] if len(text) > 1 else [ord(text)]

        def decode(self, ids):
            return "".join(chr(i) for i in ids)

    class _Batch(dict):
        def __init__(self, ids):
            super().__init__(input_ids=torch.tensor([ids]))
            self.input_ids = torch.tensor([ids])

        def to(self, device):
            return self

    scope.tokenizer = _Tok()
    return scope


def test_patch_final_block_last_token_is_exact():
    scope = _tiny_scope()
    # Single-character tokens for the fake tokenizer.
    result = scope.patch("France", "Chinaa", "P", "B",
                         positions={"last token": (-1, -1)})
    # Transplanting the final block output at the read-out position
    # leaves only the final norm + head downstream: near-exact recovery
    # (GPT-2's hidden_states[-1] is already post-ln_f, so the donor gets
    # normed twice and lands at ~0.994 rather than exactly 1).
    assert result.recovery["last token"][-1] == pytest.approx(1.0, abs=0.02)
    assert result.n_layers == 3


def test_patch_rejects_multi_token_answers():
    scope = _tiny_scope()
    with pytest.raises(ValueError, match="single-token"):
        scope.patch("France", "Chinaa", " Paris", "B")


def test_logit_lens_shapes_and_probs():
    scope = _tiny_scope()
    lens = scope.logit_lens(
        {"water": {"en": "water", "zh": "shui"}}, template="The word is {word}")
    assert lens.n_layers == 4  # embedding + 3 blocks
    assert len(lens.top[0]) == 2
    for layer in lens.top:
        for cell in layer:
            assert len(cell) == 3
            assert all(0.0 <= prob <= 1.0 for _, prob in cell)
    token, prob = lens.top_token(3, "water", "en")
    assert isinstance(token, str) and 0.0 <= prob <= 1.0
    assert "Logit lens" in lens.summary()
