"""Activation patching: move one activation, watch the answer move.

    pip install tensorcinema[microscope]
    python examples/patching.py [model]

Clean prompt says France, corrupted prompt says China.  We transplant
the residual stream from the clean run into the corrupted run, one
decoder block at a time, at two positions: the subject token
(" France" -> " China") and the last token (where the answer is read
out).  Recovery 1.0 means the transplant restored " Paris".

On Qwen2.5-0.5B the two curves cross around blocks 17-21: patching the
subject works early and stops working late, patching the last token
does the exact opposite.  The fact starts life at the subject position
and is delivered to the output position in the final blocks.  Probing
alone cannot show you that; intervening can.
"""
import sys

from tensorcinema.microscope import NeuralMicroscope


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B"
    scope = NeuralMicroscope(model)
    result = scope.patch(
        clean_prompt="The capital of France is the city of",
        corrupted_prompt="The capital of China is the city of",
        target_token=" Paris",
        baseline_token=" Beijing",
        positions={"subject token": (3, 3), "last token": (-1, -1)},
    )
    print(result.summary())
    labels = list(result.recovery)
    print("\nblock  " + "  ".join(f"{label:>14}" for label in labels))
    for block in range(result.n_layers):
        print(f"{block:>5}  " + "  ".join(
            f"{result.recovery[label][block]:>14.3f}" for label in labels))


if __name__ == "__main__":
    main()
