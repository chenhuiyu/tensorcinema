import json

import pytest

torch = pytest.importorskip("torch")

from tensorcinema import trace, visualize  # noqa: E402


def test_attention_trace_records_real_values():
    torch.manual_seed(0)
    q, k, v = (torch.randn(4, 8) for _ in range(3))
    with trace("attn") as t:
        scores = q @ k.transpose(-2, -1)
        w = torch.softmax(scores / 8 ** 0.5, dim=-1)
        out = w @ v
    kinds = [n.kind for n in t.nodes]
    assert "transpose" in kinds and "matmul" in kinds and "softmax" in kinds
    # softmax output rows must really sum to 1 (data from real computation)
    sm = next(n for n in t.nodes if n.kind == "softmax")
    for row in sm.outputs[0].values:
        assert abs(sum(row) - 1.0) < 1e-3
    # final output snapshot equals the real result
    last = t.nodes[-1].outputs[0].values
    assert last[0][0] == pytest.approx(float(out[0, 0]), abs=1e-4)


def test_html_and_json_export(tmp_path):
    with trace("mlp") as t:
        y = torch.relu(torch.randn(3, 4) @ torch.randn(4, 2))
    html_path = tmp_path / "out.html"
    t.export_html(str(html_path))
    page = html_path.read_text()
    assert "TensorCinema" in page and "Matrix multiply" in page
    data = json.loads(t.to_json())
    assert data["nodes"] and data["nodes"][0]["outputs"][0]["shape"]


def test_visualize_decorator(tmp_path):
    out_html = tmp_path / "a.html"

    @visualize(output=str(out_html))
    def f(x):
        return torch.softmax(x, dim=-1)

    y = f(torch.randn(2, 3))
    assert y.shape == (2, 3)
    assert f.last_trace is not None and len(f.last_trace) >= 1
    assert out_html.exists()
