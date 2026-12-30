"""Render a Trace as an animated GIF (for READMEs and social posts).

Pure Pillow + the real traced values; no browser needed.
"""
from __future__ import annotations

from typing import Any

from .ir import TensorSnapshot, Trace

W, H = 960, 540
BG = (11, 14, 20)
PANEL = (20, 25, 38)
INK = (232, 236, 244)
MUT = (139, 148, 167)
ACC = (255, 180, 84)


def _font(size: int, bold: bool = False):
    from PIL import ImageFont

    names = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _color(v: float, mx: float) -> tuple[int, int, int]:
    if mx == 0:
        return (35, 44, 69)
    t = max(-1.0, min(1.0, v / mx))
    a = abs(t) ** 0.65
    c = (255, 150, 60) if t >= 0 else (70, 140, 255)
    return tuple(int(b + (cc - b) * a) for b, cc in zip(PANEL, c))  # type: ignore[return-value]


def _to2d(values: Any) -> list[list[float]]:
    if isinstance(values, (int, float)):
        return [[float(values)]]
    if not values:
        return [[]]
    if isinstance(values[0], (int, float)):
        return [[float(v) for v in values]]
    if isinstance(values[0][0], (int, float)):
        return [[float(v) for v in row] for row in values]
    return _to2d(values[0])  # first slice of a batched tensor


def _draw_tensor(draw, snap: TensorSnapshot, x: int, y: int, label: str) -> int:
    """Draw one heatmap; return its pixel width."""
    m = _to2d(snap.values)
    rows = len(m)
    cols = max((len(r) for r in m), default=0)
    if rows == 0 or cols == 0:
        return 0
    cell = max(10, min(44, 300 // max(cols, rows)))
    shape = "(" + "×".join(str(d) for d in snap.shape) + ")" if snap.shape else "scalar"
    draw.text((x, y), f"{label}  {shape}", font=_font(15, bold=True), fill=INK)
    top = y + 26
    mx = max(abs(snap.vmin or 0), abs(snap.vmax or 0))
    show = cols <= 10 and rows <= 10
    for r in range(rows):
        for c in range(cols):
            v = m[r][c]
            x0, y0 = x + c * cell, top + r * cell
            draw.rounded_rectangle(
                [x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1],
                radius=3, fill=_color(v, mx),
            )
            if show:
                txt = f"{v:.2f}"
                tw = draw.textlength(txt, font=_font(10))
                draw.text((x0 + (cell - tw) / 2, y0 + cell / 2 - 6),
                          txt, font=_font(10), fill=(255, 255, 255))
    return cols * cell


def export_gif(trace: Trace, path: str, duration_ms: int = 1100) -> str:
    from PIL import Image, ImageDraw

    frames = []
    total = len(trace.nodes)
    for node in trace.nodes:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.text((36, 28), f"{trace.title}", font=_font(24, bold=True), fill=INK)
        d.text((36, 66), f"Step {node.index + 1}/{total} · {node.title}",
               font=_font(20, bold=True), fill=ACC)
        if node.note:
            d.text((36, 96), node.note[:108], font=_font(13), fill=MUT)
        x = 36
        for k, snap in enumerate(node.inputs[:2]):
            x += _draw_tensor(d, snap, x, 140, f"input {k + 1}") + 28
        d.text((x, 250), "→", font=_font(40, bold=True), fill=ACC)
        x += 56
        for k, snap in enumerate(node.outputs[:1]):
            _draw_tensor(d, snap, x, 140, "output")
        # progress bar
        d.rounded_rectangle([36, H - 34, W - 36, H - 26], radius=4, fill=PANEL)
        frac = (node.index + 1) / max(total, 1)
        d.rounded_rectangle([36, H - 34, 36 + (W - 72) * frac, H - 26],
                            radius=4, fill=ACC)
        frames.append(img)
    if not frames:
        raise ValueError("empty trace: nothing to render")
    frames[0].save(
        path, save_all=True, append_images=frames[1:],
        duration=duration_ms, loop=0,
    )
    return path
