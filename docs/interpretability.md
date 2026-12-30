# From watching to intervening: the interpretability ladder

TensorCinema's microscope features sit on a ladder. Each rung answers a
stronger question than the one below it — and each rung's failure mode
is exactly what the next rung exists to fix.

## 1. Probing — *where does information live?*

Extract hidden states, compare geometry. The Neural Microscope feeds
one concept in eight languages through a model and measures, per layer,
whether same-meaning words cluster tighter than same-language words.

**What it proves:** the information is *present* and *organised*.
**What it does not prove:** that the model uses it. A probe can read
things the model itself ignores.

## 2. Logit lens — *what would the model say if forced to speak early?*

Apply the final norm + LM head to every layer's hidden state
(nostalgebraist, 2020). With a carrier sentence — "The word is {word}
and it means" — you can watch different languages converge: on
Qwen2.5-0.5B, layer 21 answers " water" whether the input was *water*,
水 or *eau*, before the final layers convert meaning back into grammar.
Wendler et al. (ACL 2024, "Do Llamas Work in English?") found the same
three-stage pattern — input space → concept space (English-leaning) →
output space — in Llama-2.

**Failure mode, shown honestly in the demo:** middle layers are mostly
noise. Massive activations (a single neuron holding 96–97% of variance
on Qwen2.5-0.5B) hijack the unembedding, so the "top word" mid-network
is often junk. The tuned lens (Belrose et al., 2023) fixes this with a
learned per-layer translator; the raw lens's noise is itself evidence
about the residual stream's geometry.

## 3. Activation patching — *does the model actually use it?*

Transplant one activation from a clean run into a corrupted run and
measure how much of the clean answer returns (Meng et al., NeurIPS
2022, causal tracing). This is the rung where correlation becomes a
causal claim:

- Patch the **subject token** (" France" → " China"): recovery ≈ 1.0
  in early blocks, decaying to 0 by the end. The fact's identity is
  carried at the subject position, then stops mattering there.
- Patch the **last token**: recovery ≈ 0 until blocks 17–21, then
  ≈ 1.0. The answer is delivered to the read-out position late.

The two curves cross where information physically moves house. No
amount of probing shows you that crossing; you have to intervene.

**Caveats we keep on the page:** single-token answers only; one prompt
pair is an anecdote, not a circuit; patching a late layer can trivially
copy the answer representation, which is why the *shape* of the curve —
not its maximum — carries the insight. Anthropic's circuit-tracing work
(2025) scales this idea to feature-level attribution graphs and is
explicit that the resulting graphs are hypotheses, not proofs. Same
spirit here, smaller microscope.

## Where to go next

- TransformerLens — hooks, caching, patching as a daily driver.
- SAELens + Neuronpedia — sparse autoencoders, splitting polysemantic
  neurons into features (Gemma Scope ships pretrained dictionaries).
- circuit-tracer — Anthropic's open attribution-graph tooling.
- Wendler et al., ACL 2024 — multilingual concept space via logit lens.
- Meng et al., NeurIPS 2022 (ROME) — causal tracing of factual recall.
