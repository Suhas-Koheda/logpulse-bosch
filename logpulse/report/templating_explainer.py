"""Visual explainer for step 3 (template mining), built from the real data on disk.

  .venv/bin/python -m logpulse.report.templating_explainer  ->  reports/dashboard/how-templating-works.html
"""
from __future__ import annotations

import html
import json
from collections import defaultdict
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
E = html.escape


def segments(body, c):
    """Split a message into [(text, placeholder_or_None)] using the real mask regex."""
    out, pos = [], 0
    for m in c["mask"].finditer(body):
        if m.start() > pos:
            out.append((body[pos:m.start()], None))
        out.append((m.group(0), c["mask_names"][int(m.lastgroup[1:])]))
        pos = m.end()
    if pos < len(body):
        out.append((body[pos:], None))
    return out


def collect():
    from logpulse.core import ingest, profile as P
    from logpulse.core.templating import Templater
    con = duckdb.connect()
    data = {}
    for ds in ["hdfs_v1", "bgl"]:
        prof = P.load(ROOT / f"profiles/{ds}.json")
        c = ingest._compile(prof)
        d = ROOT / "data/canonical" / ds
        tp = Templater.load(d / "templater.pkl")
        q = json.loads((d / "build_quality.json").read_text())
        tps = {t["template_id"]: t["text"] for t in json.loads((d / "templates.json").read_text())}
        cut, vcut = prof["split_epoch"]["train_end"], prof["split_epoch"]["valid_end"]
        ev = f"read_parquet('{d / 'events.parquet'}')"
        # lines per template in the training period
        tc = dict(con.execute(f"SELECT template_id, count(*) FROM {ev} WHERE ts < {cut} GROUP BY 1").fetchall())
        n_train = sum(tc.values())
        # timeline: matched vs unseen per bin
        span = con.execute(f"SELECT min(ts), max(ts) FROM {ev}").fetchall()[0]
        nb = 30
        w = max(1, (span[1] - span[0]) // nb + 1)
        tl = con.execute(f"""SELECT (ts - {span[0]}) // {w} AS b, count(*) AS n, count(*) FILTER (WHERE template_id = '__unseen__') AS u
                             FROM {ev} GROUP BY 1 ORDER BY 1""").fetchall()
        bins = [{"from": int(span[0] + b * w), "n": int(n), "u": int(u)} for b, n, u in tl]
        later = con.execute(f"SELECT count(*), count(*) FILTER (WHERE template_id = '__unseen__') FROM {ev} WHERE ts >= {cut}").fetchall()[0]
        unseen_ex = con.execute(f"SELECT any_value(body), count(*) n FROM {ev} WHERE template_id = '__unseen__' GROUP BY template_id, left(body, 40) ORDER BY n DESC LIMIT 5").fetchall()
        # merges done by Drain3 (several training keys -> one template)
        groups = defaultdict(list)
        for k, t in tp.key_to_tid.items():
            groups[t].append(k)
        merges = [{"template_id": t, "template": tps.get(t, ""), "keys": ks[:3]} for t, ks in groups.items() if len(ks) > 1]
        merges.sort(key=lambda m: len(m["template"]))
        data[ds] = {"prof_name": ds, "lines": q["events"], "parsed": q["parsed"], "train_keys": q["unique_mask_keys_train"],
                    "templates": q["templates"], "n_train_lines": n_train, "later": {"n": int(later[0]), "unseen": int(later[1])},
                    "train_end": cut, "valid_end": vcut, "bins": bins, "bin_seconds": int(w),
                    "unseen_examples": [{"body": b[:160], "n": int(n)} for b, n in unseen_ex], "merges": merges[:4],
                    "key_to_tid": tp.key_to_tid, "tpl_text": tps, "tpl_train_lines": {k: int(v) for k, v in tc.items()},
                    "masks": [{"name": n, "regex": rx} for n, rx in zip(c["mask_names"], [p.pattern for p in [None]] if False else _mask_regexes(prof))]}
        # many lines -> one key: real lines for a few frequent templates
        if ds == "hdfs_v1":
            rows = []
            for tid in ["T0001", "T0002", "T0003", "T0007"]:
                bodies = [r[0] for r in con.execute(f"SELECT body FROM (SELECT body, seq FROM {ev} WHERE template_id = '{tid}' AND ts < {cut}) USING SAMPLE reservoir(3 ROWS) REPEATABLE (7) ORDER BY seq").fetchall()]
                rows.append({"template_id": tid, "template": tps[tid], "train_lines": int(tc.get(tid, 0)),
                             "lines": [{"segs": segments(b, c), "key": ingest.mask_message(b, c)[0]} for b in bodies]})
            data[ds]["examples"] = rows
            pr = [k for k in tp.key_to_tid if k.startswith("PacketResponder <NUM> for block <NUM>")]
            data[ds]["no_merge_pair"] = pr[:2]
    return data


def _mask_regexes(prof):
    from logpulse.core import ingest
    return [m["regex"] for m in prof.get("masks", [])] + [rx for _, rx in ingest.GENERIC_MASKS]


CSS = """
:root{color-scheme:light dark;--bg:light-dark(#fff,#16191c);--panel:light-dark(#d5dbe0,#22272b);--soft:light-dark(#eef1f3,#1c2023);
--ink:light-dark(#0b0c0d,#eef1f3);--mut:light-dark(#4a535b,#a9b2ba);--rule:light-dark(#c3cad0,#343a40);--red:light-dark(#d81e12,#ff5c4d);
--green:light-dark(#0f7a55,#5fd3a5);--amber:light-dark(#a86a00,#f0b44a);--code:light-dark(#f5f7f8,#0f1214)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
h1,h2,h3{font-family:"Inter Tight",Inter,sans-serif;font-weight:600;letter-spacing:-.02em;line-height:1.1;margin:0}
h1{font-size:clamp(28px,3.6vw,40px)}h2{font-size:clamp(22px,2.4vw,28px);margin-bottom:8px}h3{font-size:17px;margin:0 0 6px}
p{margin:0 0 10px;max-width:80ch}.band{padding:clamp(22px,3vw,40px) max(4vw,16px)}.wrap{max-width:1240px;margin:0 auto}
.top{background:var(--panel)}.alt{background:var(--soft)}.note{color:var(--mut);font-size:14px}
code,.mono{font-family:"JetBrains Mono",ui-monospace,monospace;font-size:13px}
.step{display:inline-block;background:var(--ink);color:var(--bg);font:600 13px Inter;padding:2px 10px;border-radius:99px;margin-right:8px}
.funnel{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin:14px 0}
.funnel div{border:1px solid var(--rule);background:var(--bg);padding:14px}.funnel b{display:block;font:600 clamp(24px,3vw,34px) "Inter Tight";white-space:nowrap}
@media(max-width:640px){.funnel{grid-template-columns:1fr}}
.group{border:1px solid var(--rule);background:var(--bg);margin:12px 0}
.group .lines{padding:10px 12px;display:grid;gap:6px}
.raw{font:13px/1.6 "JetBrains Mono",monospace;overflow-wrap:anywhere}
.var{background:color-mix(in srgb,var(--amber) 22%,transparent);border-bottom:2px solid var(--amber);border-radius:3px;padding:0 2px}
.arrow{font:600 13px Inter;color:var(--mut);padding:2px 12px}
.key{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;padding:10px 12px;border-top:1px solid var(--rule);background:color-mix(in srgb,var(--green) 9%,var(--bg))}
.key .mono{font-weight:500}.ph{color:var(--green);font-weight:700}
.badge{font:600 12.5px Inter;padding:3px 10px;border-radius:99px;border:1px solid var(--rule);background:var(--bg);white-space:nowrap}
.cmp{display:grid;grid-auto-flow:column;grid-auto-columns:max-content;gap:3px;overflow-x:auto;padding:6px 0}
.tok{font:12.5px "JetBrains Mono",monospace;padding:4px 7px;border-radius:5px;text-align:center;border:1px solid var(--rule)}
.tok.same{background:color-mix(in srgb,var(--green) 16%,transparent);border-color:color-mix(in srgb,var(--green) 50%,transparent)}
.tok.diff{background:color-mix(in srgb,var(--red) 18%,transparent);border-color:var(--red)}
.tok.wild{background:var(--soft);font-weight:700}
.pair{border:1px solid var(--rule);background:var(--bg);padding:12px;margin:12px 0}
.verdict{font:600 14px Inter;margin-top:6px}.verdict.yes{color:var(--green)}.verdict.no{color:var(--red)}
.slider{display:flex;flex-wrap:wrap;align-items:center;gap:12px;padding:12px;border:1px solid var(--rule);background:var(--bg);margin:10px 0;position:sticky;top:0;z-index:4}
input[type=range]{width:min(340px,70vw);accent-color:var(--ink)}
.tl{display:flex;align-items:flex-end;gap:2px;height:150px;border-bottom:1px solid var(--rule);margin-top:38px;position:relative}
.tl .b{flex:1;display:flex;flex-direction:column-reverse;height:100%}
.tl .m{background:color-mix(in srgb,var(--green) 70%,transparent)}.tl .u{background:var(--red)}
.tl .cut{position:absolute;top:-4px;bottom:0;border-left:2px dashed var(--ink)}
.tl .cut span{position:absolute;top:-24px;left:-1px;font:600 12px Inter;white-space:nowrap;background:var(--bg);padding:1px 6px;border:1px solid var(--rule);border-radius:4px}
.legend{display:flex;gap:16px;font-size:13.5px;margin-top:8px}.legend i{display:inline-block;width:12px;height:12px;margin-right:5px;vertical-align:-1px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,32em),1fr));gap:20px 34px;align-items:start}
ul.ex{margin:6px 0;padding-left:18px;font:12.5px/1.6 "JetBrains Mono",monospace}
textarea{width:100%;min-height:74px;font:14px "JetBrains Mono",monospace;padding:10px;border:1px solid var(--rule);border-radius:6px;background:var(--bg);color:var(--ink)}
.try{border:1px solid var(--rule);background:var(--bg);padding:14px}.try button{font:500 14px Inter;min-height:40px;padding:0 14px;border:1px solid var(--ink);background:var(--bg);color:var(--ink);border-radius:6px;cursor:pointer;margin:6px 6px 0 0}
.out{margin-top:12px;display:grid;gap:8px}.out .row{display:grid;grid-template-columns:9em minmax(0,1fr);gap:10px;align-items:start}
.out .row>span:first-child{color:var(--mut);font-size:14px}
.select{display:inline-flex;gap:6px}.select button[aria-pressed=true]{background:var(--ink);color:var(--bg)}
"""

JS = r"""
{
const D = JSON.parse(document.getElementById('data').textContent);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = n => n.toLocaleString('en-US');
const phHtml = s => esc(s).replace(/&lt;(PATH|IP|HEX|UUID|NUM|EMPTY|\*)&gt;/g, '<span class="ph">&lt;$1&gt;</span>');

// ---------- 2: similarity slider
function sim(a, b){ if (a.length !== b.length) return null; let s = 0; for (let i = 0; i < a.length; i++) if (a[i] === b[i]) s++; return s / a.length; }
const pairs = D.pairs;
function drawPairs(th){
  document.getElementById('thv').textContent = th.toFixed(2);
  document.getElementById('pairs').innerHTML = pairs.map(p => {
    const a = p.a.split(/\s+/), b = p.b.split(/\s+/), s = sim(a, b);
    const n = Math.max(a.length, b.length);
    const cols = [...Array(n).keys()].map(i => {
      const same = a[i] === b[i];
      return `<div style="display:grid;gap:3px"><div class="tok ${same ? 'same' : 'diff'}">${esc(a[i] ?? '—')}</div><div class="tok ${same ? 'same' : 'diff'}">${esc(b[i] ?? '—')}</div>` +
             (s !== null && s >= th ? `<div class="tok ${same ? '' : 'wild'}">${same ? esc(a[i]) : '&lt;*&gt;'}</div>` : '') + `</div>`;
    }).join('');
    const verdict = s === null ? `<div class="verdict no">Different number of words (${a.length} vs ${b.length}): Drain3 never merges these.</div>`
      : s >= th ? `<div class="verdict yes">${Math.round(s * a.length)} of ${a.length} words identical = ${s.toFixed(2)} ≥ ${th.toFixed(2)} → MERGED into one template (bottom row; the differing word becomes &lt;*&gt;)</div>`
      : `<div class="verdict no">${Math.round(s * a.length)} of ${a.length} words identical = ${s.toFixed(2)} &lt; ${th.toFixed(2)} → kept as TWO separate templates</div>`;
    return `<div class="pair"><h3>${esc(p.title)}</h3><p class="note">${esc(p.why)}</p><div class="cmp">${cols}</div>${verdict}</div>`;
  }).join('');
}
const sl = document.getElementById('th');
sl.addEventListener('input', () => drawPairs(+sl.value));
drawPairs(+sl.value);

// ---------- 3: timelines
function timeline(id, ds){
  const d = D.ds[ds], max = Math.max(...d.bins.map(b => b.n));
  const t0 = d.bins[0].from, t1 = d.bins[d.bins.length - 1].from + d.bin_seconds;
  const pos = t => (100 * (t - t0) / (t1 - t0)).toFixed(2) + '%';
  document.getElementById(id).innerHTML = d.bins.map(b => {
    const h = 100 * b.n / max, hu = b.n ? h * b.u / b.n : 0;
    return `<div class="b" title="${new Date(b.from * 1000).toISOString().slice(0, 16).replace('T', ' ')}: ${fmt(b.n)} lines, ${fmt(b.u)} unseen"><div class="m" style="height:${(h - hu).toFixed(2)}%"></div><div class="u" style="height:${hu.toFixed(2)}%"></div></div>`;
  }).join('') + `<div class="cut" style="left:${pos(d.train_end)}"><span>training cut-off: vocabulary frozen</span></div>`;
}
timeline('tl_hdfs', 'hdfs_v1'); timeline('tl_bgl', 'bgl');

// ---------- 4: try it yourself (same masks, same lookup, same strict match)
let cur = 'hdfs_v1';
const MASKS = ds => new RegExp(D.ds[ds].masks.map((m, i) => `(?<m${i}>${m.regex})`).join('|'), 'g');
function maskMsg(msg, ds){
  const names = D.ds[ds].masks.map(m => m.name), params = [];
  const key = msg.replace(MASKS(ds), (...args) => { const g = args[args.length - 1]; const k = Object.keys(g).find(x => g[x] !== undefined); params.push(args[0]); return `<${names[+k.slice(1)]}>`; });
  return { key: key.trim().split(/\s+/).join(' ') || '<EMPTY>', params };
}
function assign(key, ds){
  const d = D.ds[ds];
  if (d.key_to_tid[key]) return { tid: d.key_to_tid[key], how: 'exact match with a key seen in training' };
  const kt = key.split(' ');
  for (const [tid, text] of Object.entries(d.tpl_text)) {
    const tt = text.split(/\s+/);
    if (tt.length === kt.length && tt.every((w, i) => w === '<*>' || w === kt[i])) return { tid, how: 'fits a template whose <*> slots accept anything (every other word identical)' };
  }
  return { tid: '__unseen__', how: 'no training key and no template fits word-for-word → a new kind of message' };
}
function run(){
  const msg = document.getElementById('msg').value;
  const { key, params } = maskMsg(msg, cur), a = assign(key, cur), d = D.ds[cur];
  const tline = a.tid === '__unseen__' ? '<span class="badge" style="border-color:var(--red);color:var(--red)">__unseen__</span>'
     : `<span class="badge">${esc(a.tid)}</span> <span class="mono">${phHtml(d.tpl_text[a.tid])}</span> <span class="note">(${fmt(d.tpl_train_lines[a.tid] || 0)} training lines)</span>`;
  document.getElementById('out').innerHTML = `
   <div class="row"><span>1 · masked key</span><span class="mono">${phHtml(key)}</span></div>
   <div class="row"><span>params kept</span><span class="mono">${esc(JSON.stringify(params))}</span></div>
   <div class="row"><span>2 · template</span><span>${tline}</span></div>
   <div class="row"><span>why</span><span>${esc(a.how)}</span></div>`;
}
document.getElementById('go').addEventListener('click', run);
document.querySelectorAll('[data-ex]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.ds; document.getElementById('msg').value = b.dataset.ex; setDs(); run(); }));
function setDs(){ document.querySelectorAll('.select button').forEach(b => b.setAttribute('aria-pressed', b.dataset.set === cur ? 'true' : 'false')); }
document.querySelectorAll('.select button').forEach(b => b.addEventListener('click', () => { cur = b.dataset.set; setDs(); run(); }));
setDs(); run();
}
"""


def build():
    data = collect()
    h, b = data["hdfs_v1"], data["bgl"]
    pairs = []
    if h.get("no_merge_pair") and len(h["no_merge_pair"]) == 2:
        pairs.append({"title": "HDFS: 'terminating' vs 'Interrupted.'", "a": h["no_merge_pair"][0], "b": h["no_merge_pair"][1],
                      "why": "A normal end of a write (1.7 million lines) vs a rare interruption (49 lines). They must stay apart: move the slider below 0.83 to see what goes wrong."})
    for m in b["merges"][:2]:
        if len(m["keys"]) >= 2:
            ta, tb = m["keys"][0].split(), m["keys"][1].split()
            diff = [(x, y) for x, y in zip(ta, tb) if x != y]
            dtxt = "; ".join(f"'{x}' vs '{y}'" for x, y in diff[:2])
            pairs.append({"title": f"BGL → {m['template_id']}", "a": m["keys"][0], "b": m["keys"][1],
                          "why": f"Two real BGL training keys that differ only in {dtxt}: the same message whose variable part was masked differently. These should merge."})
    pairs.append({"title": "Different lengths", "a": "Starting thread to transfer block <NUM> to <IP>", "b": "Starting thread to transfer block <NUM> to <IP>, <IP>",
                  "why": "One target vs two targets. Different word counts are never compared, so these stay separate templates."})
    payload = {"pairs": pairs, "ds": {k: {kk: vv for kk, vv in v.items() if kk not in ("examples", "merges", "no_merge_pair")} for k, v in data.items()}}

    def seg_html(segs):
        return "".join(f'<span class="var" title="{E(n)}">{E(t)}</span>' if n else E(t) for t, n in segs)

    ex_html = ""
    for g in h["examples"]:
        lines = "".join(f'<div class="raw">{seg_html(l["segs"])}</div>' for l in g["lines"])
        key = E(g["lines"][0]["key"]).replace("&lt;", '<span class="ph">&lt;').replace("&gt;", "&gt;</span>")
        ex_html += (f'<div class="group"><div class="lines">{lines}<div class="note">… and {g["train_lines"] - 3:,} more lines like these in the training period</div></div>'
                    f'<div class="key"><span><span class="arrow">↓ masked key</span><span class="mono">{key}</span></span>'
                    f'<span class="badge">template {E(g["template_id"])} · {g["train_lines"]:,} lines</span></div></div>')

    def unseen_list(d):
        return "".join(f"<li>{E(x['body'])} <span class='note'>×{x['n']:,}</span></li>" for x in d["unseen_examples"])

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>How templating works</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@600&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<header class="band top"><div class="wrap">
<p class="note"><a href="index.html" style="color:inherit">← back to the dashboard</a></p>
<h1>How templating works: millions of lines → a short list of event types</h1>
<p style="margin-top:10px">A computer can't learn from 11 million unique strings. It needs to know that two lines are <b>the same kind of event</b>. This page shows, with the real data, how each line is turned into a <b>template</b> (an event type), in four pictures.</p>
<div class="funnel">
 <div><b>{h['lines']:,}</b><span class="note">HDFS log lines, every one a slightly different string</span></div>
 <div><b>{h['train_keys']:,}</b><span class="note">distinct masked keys in the training period (variables removed)</span></div>
 <div><b>{h['templates']:,}</b><span class="note">templates (event types) after Drain3. BGL: {b['lines']:,} lines → {b['train_keys']:,} keys → {b['templates']:,} templates</span></div>
</div></div></header>

<section class="band"><div class="wrap">
<h2><span class="step">1</span>Lines that differ only in their values become one key</h2>
<p>Each line below is a real HDFS line. The <span class="var">highlighted</span> parts are values that change every time: block ids, IP addresses, sizes. Masking replaces each with a placeholder (<span class="ph mono">&lt;NUM&gt;</span>, <span class="ph mono">&lt;PATH&gt;</span>, <span class="ph mono">&lt;IP&gt;</span>…), so every line in a group produces <b>exactly the same key</b> (green row).</p>
{ex_html}
<p class="note">This happens before any template mining. For HDFS it already shrinks {h['n_train_lines']:,} training lines to {h['train_keys']} distinct keys.</p>
</div></section>

<section class="band alt"><div class="wrap">
<h2><span class="step">2</span>Drain3 merges keys that are <i>almost</i> the same</h2>
<p>Masking doesn't catch every variable. Drain3 lines up two keys word by word and counts how many positions are identical. If that share reaches the threshold (we use <b>0.90</b>), the two keys become one template and the differing word turns into <span class="ph mono">&lt;*&gt;</span>. <b>Move the slider</b> to see what a lower or higher threshold would do.</p>
<div class="slider"><label for="th"><b>Similarity threshold</b></label><input type="range" id="th" min="0.3" max="1" step="0.01" value="0.9"><span class="badge">threshold = <span id="thv"></span></span><span class="note">green = same word · red = different word</span></div>
<div id="pairs"></div>
<p class="note">HDFS needed no merges at all ({h['train_keys']} keys → {h['templates']} templates); masking was enough. BGL has messier text: {b['train_keys']:,} keys → {b['templates']} templates.</p>
</div></section>

<section class="band"><div class="wrap">
<h2><span class="step">3</span>Templates are learned from the training period only, then frozen</h2>
<p>Templates are mined only from lines <b>before the training cut-off</b>, because on that date we couldn't know what messages would appear later. Every later line is then matched against the frozen list. A line that fits no template becomes <code>__unseen__</code>: <b>a kind of message the system had never printed before</b>.</p>
<div class="grid2">
<div><h3>HDFS: {h['later']['unseen']:,} unseen of {h['later']['n']:,} later lines ({100 * h['later']['unseen'] / max(h['later']['n'], 1):.3f}%)</h3>
<div class="tl" id="tl_hdfs"></div><div class="legend"><span><i style="background:color-mix(in srgb,var(--green) 70%,transparent)"></i>matched a known template</span><span><i style="background:var(--red)"></i>__unseen__</span></div>
<p class="note" style="margin-top:8px">Almost nothing new: HDFS kept printing the same 44 kinds of message. The few unseen lines are rare failures:</p><ul class="ex">{unseen_list(h)}</ul></div>
<div><h3>BGL: {b['later']['unseen']:,} unseen of {b['later']['n']:,} later lines ({100 * b['later']['unseen'] / max(b['later']['n'], 1):.0f}%)</h3>
<div class="tl" id="tl_bgl"></div><div class="legend"><span><i style="background:color-mix(in srgb,var(--green) 70%,transparent)"></i>matched a known template</span><span><i style="background:var(--red)"></i>__unseen__</span></div>
<p class="note" style="margin-top:8px">After the summer the machine started printing new kinds of message (red). This is real drift:</p><ul class="ex">{unseen_list(b)}</ul></div>
</div>
<div class="grid2" style="margin-top:16px">
<div><h3>What <code>__unseen__</code> is used for</h3><p><b>As a feature:</b> the model counts unseen lines per entity like any other template, and each dataset's labels decide whether new messages mean trouble.</p>
<p><b>As a drift alarm:</b> when more than 5% of a query batch is unseen, the answer says <b>"re-onboarding recommended"</b>, so someone can re-mine the templates. A BGL batch from November would trigger it, correctly.</p></div>
<div><h3>Matching rule for later lines</h3><p>Exact lookup of the key first. Otherwise, a template fits only if <b>every word is identical</b> except positions marked <span class="ph mono">&lt;*&gt;</span>, which accept anything. Matching never creates a new template.</p></div>
</div></div></section>

<section class="band alt"><div class="wrap">
<h2><span class="step">4</span>Try it yourself</h2>
<p>Paste any log message, or click an example. This runs the same masks and the same lookup as the pipeline, against the real frozen template list.</p>
<div class="try">
<div class="select" style="margin-bottom:8px"><button data-set="hdfs_v1">HDFS templates</button><button data-set="bgl">BGL templates</button></div>
<textarea id="msg">Receiving block blk_123456789 src: /10.0.0.1:50010 dest: /10.0.0.2:50010</textarea>
<div><button id="go">Template it</button>
<button data-ds="hdfs_v1" data-ex="PacketResponder 2 for block blk_-42 terminating">HDFS: normal write end</button>
<button data-ds="hdfs_v1" data-ex="Adding an already existing block blk_-7052911997539087826">HDFS: never seen in training</button>
<button data-ds="bgl" data-ex="CE sym 9, at 0x1234abcd, mask 0x08">BGL: memory correction</button>
<button data-ds="bgl" data-ex="0 microseconds spent in the rbs signal handler during 0 calls. 0 microseconds was the maximum time for a single instance of a correctable ddr.">BGL: the December dump</button>
<button data-ds="bgl" data-ex="ciod: Error loading /p/gb2/user/app: invalid or missing program image, Exec format error">BGL: merged template</button></div>
<div class="out" id="out"></div></div>
<p class="note" style="margin-top:10px">Code: <code>logpulse/core/ingest.py</code> (masking) and <code>logpulse/core/templating.py</code> (Drain3 fit on training keys, then strict matching). The similarity threshold is <code>drain_sim_th</code> in the profile.</p>
</div></section>
<script type="application/json" id="data">{json.dumps(payload).replace("</", "<\\/")}</script>
<script>{JS}</script></body></html>"""
    out = ROOT / "reports/dashboard/how-templating-works.html"
    out.write_text(page)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
    return out


if __name__ == "__main__":
    build()
