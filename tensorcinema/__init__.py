"""TensorCinema — make tensors visible.

Trace a real PyTorch forward pass and turn it into an interactive movie:
every heatmap cell is a number your model actually computed.

>>> from tensorcinema import visualize
>>> @visualize(output="attention.html", gif="attention.gif")
... def attention(q, k, v):
...     scores = q @ k.transpose(-2, -1)
...     weights = torch.softmax(scores / q.shape[-1] ** 0.5, dim=-1)
...     return weights @ v
"""
from .ir import OpNode, TensorSnapshot, Trace
from .tracer import trace, visualize

__version__ = "0.1.0"
__all__ = ["trace", "visualize", "Trace", "OpNode", "TensorSnapshot", "__version__"]
