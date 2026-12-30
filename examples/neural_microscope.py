"""Neural Microscope demo: one concept, eight languages, every layer.

    pip install tensorcinema[microscope]
    python examples/neural_microscope.py [model] [output.html]

Defaults to Qwen/Qwen2.5-0.5B (multilingual, runs on CPU) and writes
docs/microscope.html.  Try a bigger model for sharper concept geometry:
    python examples/neural_microscope.py Qwen/Qwen2.5-3B
"""
import sys
from pathlib import Path

from tensorcinema.microscope import DEFAULT_CONCEPTS, NeuralMicroscope


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B"
    output = sys.argv[2] if len(sys.argv) > 2 else str(
        Path(__file__).resolve().parent.parent / "docs" / "microscope.html")

    scope = NeuralMicroscope(model)
    result = scope.probe(DEFAULT_CONCEPTS, pooling="mean")
    # Act V: logit lens with a carrier sentence — which language's word
    # surfaces first when the model is forced to speak mid-network?
    result.lens = scope.logit_lens(DEFAULT_CONCEPTS)
    # Final act: causal verification.  Transplant activations from a
    # France prompt into a China prompt, at the subject token and at
    # the last token, and watch the answer move house.
    result.patching = scope.patch(
        clean_prompt="The capital of France is the city of",
        corrupted_prompt="The capital of China is the city of",
        target_token=" Paris", baseline_token=" Beijing",
        positions={"subject token": (3, 3), "last token": (-1, -1)})
    print(result.summary())
    print("\nLayer-by-layer alignment (same-concept cosine / gap):")
    for layer, stats in enumerate(result.alignment):
        marker = "  <- peak" if layer == result.best_layer else ""
        print(f"  layer {layer:>2}: {stats['same_concept']:.3f}  "
              f"gap {stats['gap']:+.3f}{marker}")
    print()
    print(result.lens.summary())
    print()
    print(result.patching.summary())
    result.export_html(output)
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
