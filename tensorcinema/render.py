"""Export a Trace as a single self-contained interactive HTML file."""
from __future__ import annotations

import html
import json

from .ir import Trace

_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — TensorCinema</title>
<style>
:root{{--bg:#0b0e14;--panel:#141926;--ink:#e8ecf4;--mut:#8b94a7;--acc:#ffb454;--acc2:#59c2ff}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.55 -apple-system,'Segoe UI',Roboto,'Helvetica Neue',sans-serif}}
header{{padding:28px 32px 8px}}h1{{margin:0;font-size:26px}}h1 span{{color:var(--acc)}}
.sub{{color:var(--mut);margin-top:4px}}
.bar{{display:flex;gap:10px;align-items:center;padding:16px 32px;flex-wrap:wrap}}
button{{background:var(--panel);color:var(--ink);border:1px solid #2a3350;border-radius:8px;
padding:8px 16px;cursor:pointer;font-size:14px}}button:hover{{border-color:var(--acc)}}
input[type=range]{{flex:1;min-width:160px;accent-color:var(--acc)}}
#stepLabel{{color:var(--mut);min-width:110px}}
main{{padding:0 32px 40px}}
.card{{background:var(--panel);border:1px solid #232c45;border-radius:14px;padding:22px}}
.op{{font-size:21px;font-weight:650}}.op code{{color:var(--acc2);font-size:14px;margin-left:10px}}
.note{{color:var(--mut);margin:6px 0 18px;max-width:760px}}
.flow{{display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap}}
.arrow{{font-size:30px;color:var(--acc);align-self:center}}
.tensor{{background:#0e1320;border:1px solid #232c45;border-radius:10px;padding:12px}}
.tensor h4{{margin:0 0 8px;font-size:13px;color:var(--mut);font-weight:600}}
.tensor h4 b{{color:var(--ink)}}.shape{{color:var(--acc);font-family:ui-monospace,monospace}}
.grid{{display:grid;gap:2px}}
.cell{{border-radius:3px;display:flex;align-items:center;justify-content:center;
font:10px ui-monospace,monospace;color:rgba(255,255,255,.92);min-width:14px;min-height:14px}}
.stats{{color:var(--mut);font-size:12px;margin-top:8px;font-family:ui-monospace,monospace}}
.slices{{display:flex;gap:12px;flex-wrap:wrap}}.sliceLabel{{color:var(--mut);font-size:12px;margin-bottom:4px}}
.graph{{margin-top:22px;color:var(--mut);font-size:13px}}
.graph div{{padding:3px 0;cursor:pointer}}.graph div.on{{color:var(--acc)}}
pre{{background:#0e1320;border-radius:10px;padding:14px;overflow:auto;color:#c8d3ea;font-size:13px}}
footer{{padding:0 32px 28px;color:var(--mut);font-size:13px}}
</style></head><body>
<header><h1>🎬 {title} <span>· TensorCinema</span></h1>
<div class="sub">Every number below came from a real forward pass — traced, not illustrated.
{n} ops. Use ← → keys or press play.</div></header>
<div class="bar">
<button id="prev">← Prev</button><button id="play">▶ Play</button><button id="next">Next →</button>
<input type="range" id="slider" min="0" max="{max}" value="0">
<span id="stepLabel"></span></div>
<main><div class="card" id="card"></div>
<div class="graph" id="graph"></div>
{source_block}
</main>
<footer>Made with <b>TensorCinema</b> — make tensors visible.</footer>
<script>
const TRACE = {data};
let i = 0, timer = null;
const $ = id => document.getElementById(id);
// diverging scale: blue (neg) -> dark (0) -> orange (pos)
function color(v, mx) {{
  if (mx === 0) return '#232c45';
  const t = Math.max(-1, Math.min(1, v / mx));
  const a = Math.abs(t);
  const c = t >= 0 ? [255,150,60] : [70,140,255];
  const base = [20,25,38];
  const rgb = base.map((b,k)=>Math.round(b + (c[k]-b)*Math.pow(a,0.65)));
  return `rgb(${{rgb.join(',')}})`;
}}
function to2D(values) {{
  // returns list of [label, matrix]
  if (typeof values === 'number') return [['scalar', [[values]]]];
  if (!Array.isArray(values) || !values.length) return [['empty', [[]]]];
  if (typeof values[0] === 'number') return [['', [values]]];
  if (typeof values[0][0] === 'number') return [['', values]];
  return values.map((m,k)=>['['+k+']', (typeof m[0]==='number') ? [m] : m]);
}}
function tensorHTML(s, role) {{
  const mx = Math.max(Math.abs(s.vmin||0), Math.abs(s.vmax||0));
  const slices = to2D(s.values).slice(0, 4).map(([label, m]) => {{
    const cols = Math.max(...m.map(r=>r.length), 1);
    const cell = Math.max(14, Math.min(46, Math.floor(300/Math.max(cols, m.length))));
    const showVal = cols <= 12 && m.length <= 12;
    const cells = m.flatMap(row => row.map(v =>
      `<div class="cell" title="${{v}}" style="background:${{color(v,mx)}};width:${{cell}}px;height:${{cell}}px">${{showVal ? v.toFixed(2) : ''}}</div>`)).join('');
    return `<div><div class="sliceLabel">${{label}}</div>
      <div class="grid" style="grid-template-columns:repeat(${{cols}}, ${{cell}}px)">${{cells}}</div></div>`;
  }}).join('');
  const shape = s.shape.length ? '(' + s.shape.join('×') + ')' : 'scalar';
  const stats = s.vmin === null ? '' :
    `min ${{s.vmin.toFixed(3)}} · max ${{s.vmax.toFixed(3)}} · mean ${{s.mean.toFixed(3)}}`;
  return `<div class="tensor"><h4><b>${{role}}</b> <span class="shape">${{shape}}</span> ${{s.dtype}}${{s.truncated?' · truncated':''}}</h4>
    <div class="slices">${{slices}}</div><div class="stats">${{stats}}</div></div>`;
}}
function render() {{
  const n = TRACE.nodes[i];
  $('slider').value = i;
  $('stepLabel').textContent = `Step ${{i+1}} / ${{TRACE.nodes.length}}`;
  const ins = n.inputs.map((s,k)=>tensorHTML(s, 'input '+(k+1))).join('');
  const outs = n.outputs.map((s,k)=>tensorHTML(s, 'output'+(n.outputs.length>1?' '+(k+1):''))).join('');
  $('card').innerHTML = `<div class="op">${{n.title}}<code>${{n.op}}</code></div>
    <div class="note">${{n.note||''}}</div>
    <div class="flow">${{ins}}<div class="arrow">→</div>${{outs}}</div>`;
  $('graph').innerHTML = TRACE.nodes.map((m,k)=>
    `<div class="${{k===i?'on':''}}" onclick="go(${{k}})">${{k+1}}. ${{m.title}} — ${{m.inputs.map(s=>'('+s.shape.join('×')+')').join(' × ')}} → ${{m.outputs.map(s=>'('+s.shape.join('×')+')').join(', ')}}</div>`).join('');
}}
function go(k) {{ i = Math.max(0, Math.min(TRACE.nodes.length-1, k)); render(); }}
$('prev').onclick = () => go(i-1);
$('next').onclick = () => go(i+1);
$('slider').oninput = e => go(+e.target.value);
$('play').onclick = () => {{
  if (timer) {{ clearInterval(timer); timer = null; $('play').textContent = '▶ Play'; return; }}
  $('play').textContent = '⏸ Pause';
  timer = setInterval(() => {{
    if (i >= TRACE.nodes.length-1) {{ $('play').click(); return; }}
    go(i+1);
  }}, 1400);
}};
document.addEventListener('keydown', e => {{
  if (e.key === 'ArrowRight') go(i+1);
  if (e.key === 'ArrowLeft') go(i-1);
}});
render();
</script></body></html>
"""


def export_html(trace: Trace, path: str) -> str:
    source_block = ""
    if trace.source:
        source_block = (
            '<h3 style="margin-top:26px">Source</h3><pre>'
            + html.escape(trace.source)
            + "</pre>"
        )
    page = _TEMPLATE.format(
        title=html.escape(trace.title),
        n=len(trace.nodes),
        max=max(len(trace.nodes) - 1, 0),
        data=json.dumps(trace.to_dict(), ensure_ascii=False),
        source_block=source_block,
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return path
