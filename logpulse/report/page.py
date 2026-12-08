"""Checkpoint page (Day 1): static HTML built from the pipeline's own outputs.

Reads: data/contract/<src>/quality_report.json, artifacts/<src>/anomaly/{evaluation,evidence_examples}.json,
       artifacts/<src>/signals/signals.json (+ charts), and draws three overview charts itself.
Writes: reports/<src>/checkpoint.html (self-contained: charts embedded as PNG data URIs).
Run: logpulse page
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as cfgmod
from ..evaluation.labels import load_labels
from ..store import Store
from . import style as S

E = html.escape


def img(path: Path, alt: str) -> str:
    if not path or not Path(path).exists():
        return f'<div class="missing">Chart not generated yet: {E(str(path))}</div>'
    b = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b}" alt="{E(alt)}">'


def fmt_ts(ts) -> str:
    return pd.to_datetime(int(ts), unit="s").strftime("%Y-%m-%d %H:%M:%S")


def overview_charts(store: Store, cfg, outdir: Path) -> dict:
    """Charts the page owns: anomalies over time, anomaly rate per DataNode, detection F1 by detector (drawn later)."""
    outdir.mkdir(parents=True, exist_ok=True)
    lab = load_labels(store.source, cfg)
    s = store.sessions("block_id, alloc_ts, replica_nodes, split").set_index("block_id")
    s["y"] = lab["label"].reindex(s.index).values
    res = {}
    # 1. anomaly onsets per 10 min (clustering in time) with split boundaries
    b = (s.alloc_ts // 600) * 600
    g = s.groupby(b).y.agg(["sum", "size"])
    t = pd.to_datetime(g.index, unit="s")
    f, ax = S.fig(9, 3.2)
    ax.bar(t, g["sum"], width=pd.Timedelta(minutes=9), color=S.ACCENT, label="anomalous blocks")
    ax2 = ax.twinx()
    ax2.plot(t, g["size"], color=S.NEUTRAL, lw=1, label="all blocks allocated")
    ax2.set_ylabel("blocks allocated / 10 min", color=S.MUTED); ax2.grid(False); ax2.spines["right"].set_visible(True)
    for c, lbl in [(cfg.train_end, "train | validation"), (cfg.valid_end, "validation | test")]:
        ax.axvline(pd.to_datetime(c, unit="s"), color=S.INK, ls="--", lw=1)
        ax.text(pd.to_datetime(c, unit="s"), ax.get_ylim()[1] * 0.95, " " + lbl, fontsize=9, va="top")
    ax.set_ylabel("anomalous blocks / 10 min")
    import matplotlib.dates as mdates
    loc = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.set_title("Anomalies arrive in bursts, not evenly")
    S.save(f, outdir / "anomalies_over_time.png")
    disp = g["sum"].var() / max(g["sum"].mean(), 1e-9)
    res["time"] = {"bins": int(len(g)), "max_per_bin": int(g["sum"].max()), "median_per_bin": float(g["sum"].median()),
                   "variance_to_mean": round(float(disp), 1)}
    # 2. anomaly rate per DataNode (replica nodes from NameNode confirmations)
    ex = s[["replica_nodes", "y"]].explode("replica_nodes").dropna()
    nr = ex.groupby("replica_nodes").y.agg(["mean", "size"]).sort_values("mean", ascending=False)
    top = nr.head(15)[::-1]
    out4 = ["10.251.106.10", "10.251.39.160", "10.251.123.33", "10.251.107.50"]
    f, ax = S.fig(7.5, 4.2)
    ax.barh(top.index, top["mean"] * 100, color=[S.ACCENT if n in out4 else S.NEUTRAL for n in top.index])
    med = nr["mean"].median() * 100
    ax.axvline(med, color=S.INK, ls="--", lw=1)
    ax.text(med, -0.9, f" median node {med:.1f}%", fontsize=9)
    ax.set_xlabel("share of the node's blocks that are anomalous (%)")
    ax.set_title("Four DataNodes stand far above the rest")
    ax.grid(axis="y", visible=False)
    S.save(f, outdir / "node_anomaly_rate.png")
    res["nodes"] = {"n_nodes": int(len(nr)), "median_rate": round(float(nr["mean"].median()), 4),
                    "outliers": {n: round(float(nr.loc[n, "mean"]), 4) for n in out4 if n in nr.index}}
    share4 = s[s.y == 1].replica_nodes.apply(lambda r: any(n in out4 for n in r)).mean()
    res["nodes"]["share_of_anomalies_touching_4"] = round(float(share4), 4)
    return res


def detection_chart(ev: dict, path: Path):
    rows = [d for d in ev["detectors"] if d["id"] in ("r1", "r2", "r3", "lifecycle", "novelty", "agent", "random_forest", "warn_reference")]
    names = [d["name"].replace(" (supervised upper bound)", "\n(supervised upper bound)") for d in rows][::-1]
    f, ax = S.fig(8, 4.6)
    y = np.arange(len(rows))
    for k, (sp, col, off) in enumerate([("validation", S.NEUTRAL, 0.2), ("test", S.INK, -0.2)]):
        v = [d["per_split"][sp]["f1"] for d in rows][::-1]
        ax.barh(y + off, v, height=0.38, color=col, label=sp)
        for yi, vi in zip(y + off, v):
            ax.text(vi + 0.01, yi, f"{vi:.2f}", va="center", fontsize=8.5)
    for i, d in enumerate(rows[::-1]):
        if d["id"] == "agent":
            ax.get_yticklabels()
    ax.set_yticks(y, names, fontsize=8.5)
    ax.set_xlim(0, 1.12); ax.set_xlabel("F1")
    ax.legend(loc="lower right"); ax.grid(axis="y", visible=False)
    ax.set_title("Detection F1 by detector (chronological split)")
    S.save(f, path)


CSS = """
:root{color-scheme:light dark;--bg:light-dark(#fff,#16191c);--panel:light-dark(#d5dbe0,#22272b);--soft:light-dark(#eef1f3,#1c2023);
--ink:light-dark(#0b0c0d,#eef1f3);--mut:light-dark(#4a535b,#a9b2ba);--rule:light-dark(#c3cad0,#343a40);--red:light-dark(#d81e12,#ff5c4d);--code:light-dark(#f5f7f8,#0f1214)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
h1,h2,h3{font-family:"Inter Tight",Inter,sans-serif;font-weight:600;letter-spacing:-.02em;line-height:1.1;margin:0}
h1{font-size:clamp(28px,4vw,44px);max-width:24ch}h2{font-size:clamp(22px,2.6vw,30px);margin-bottom:12px}h3{font-size:18px;margin:0 0 6px}
p{margin:0 0 12px;max-width:75ch}code,.mono{font-family:"JetBrains Mono",ui-monospace,monospace;font-size:.86em;overflow-wrap:anywhere}
.band{padding:clamp(24px,3.5vw,48px) max(5vw,16px)}.wrap{max-width:1240px;margin:0 auto}.top{background:var(--panel)}.alt{background:var(--soft)}
.lede{font-size:17px;max-width:70ch;margin-top:12px}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,22em),1fr));gap:16px;margin-top:22px}
.fact{background:var(--bg);border:1px solid var(--rule);padding:14px}.fact .num{font:600 clamp(24px,2.6vw,32px) "Inter Tight",sans-serif;color:var(--red)}
.fact h3{font-size:16px}
img{max-width:100%;height:auto;display:block;background:#fff;border:1px solid var(--rule)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,30em),1fr));gap:24px 36px;align-items:start}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--rule);vertical-align:top}
th{color:var(--mut);font-weight:600}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr.hl td{background:color-mix(in srgb,var(--red) 10%,transparent);font-weight:600}
.line{font:500 14px/2 "JetBrains Mono",monospace;background:var(--code);border:1px solid var(--rule);padding:12px 14px;white-space:pre-wrap;overflow-wrap:anywhere}
.f{border-bottom:3px solid var(--c);background:color-mix(in srgb,var(--c) 16%,transparent);padding:1px}
.legend{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,16em),1fr));gap:6px 18px;margin:10px 0 0;padding:0;list-style:none;font-size:14px}
.legend li{border-left:4px solid var(--c);padding-left:8px}
.flow{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0;list-style:none;padding:0}
.flow li{border:1px solid var(--rule);background:var(--bg);padding:8px 10px;font-size:14px;flex:1 1 9em}.flow b{display:block;font-family:"JetBrains Mono",monospace}
.card{border-top:3px solid var(--ink);padding-top:12px;margin-bottom:26px}
.kv{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:2px 14px;font-size:14px;margin:8px 0}.kv dt{color:var(--mut)}.kv dd{margin:0;text-align:right;font-variant-numeric:tabular-nums}
.logs{font:12.5px/1.6 "JetBrains Mono",monospace;background:var(--code);border:1px solid var(--rule);padding:10px 12px;overflow-x:auto;white-space:pre;margin:8px 0}
.note{color:var(--mut);font-size:14px}.missing{padding:20px;border:1px dashed var(--red);color:var(--red)}
ul.lim li{margin-bottom:8px}.tag{display:inline-block;font-size:12px;padding:1px 8px;border:1px solid var(--rule);border-radius:99px;margin-left:6px;color:var(--mut)}
nav.scroll{display:flex;gap:6px;padding:10px max(5vw,16px);border-bottom:1px solid var(--rule)}nav.scroll a{flex:none;font-size:14px;text-decoration:none;color:inherit;padding:6px 12px;border:1px solid var(--rule);border-radius:99px}
@media(max-width:600px){table{font-size:12.5px}th,td{padding:5px 4px}}
"""


def kv(d: dict, keys=None) -> str:
    items = [(k, v) for k, v in d.items() if (keys is None or k in keys) and not isinstance(v, (dict, list))]
    return '<dl class="kv">' + "".join(f"<dt>{E(str(k).replace('_', ' '))}</dt><dd>{E(f'{v:,}' if isinstance(v, int) else (f'{v:.4g}' if isinstance(v, float) else str(v)))}</dd>" for k, v in items) + "</dl>"


def log_block(lines) -> str:
    out = []
    for l in lines:
        tid = l.get("template_id", "")
        out.append(f"{l.get('time', fmt_ts(l['ts']))}  {E(tid):4s} {E(l['body'][:150])}   [{E(l['event_id'])}]")
    return '<div class="logs">' + "\n".join(out) + "</div>"


def render(source: str = "hdfs_v1") -> Path:
    cfg = cfgmod.load()
    store = Store(source, cfg)
    q = json.loads((store.dir / "quality_report.json").read_text())
    art = cfg.artifacts_dir(source)
    ev = json.loads((art / "anomaly" / "evaluation.json").read_text())
    exs = json.loads((art / "anomaly" / "evidence_examples.json").read_text())
    sig_path = art / "signals" / "signals.json"
    sig = json.loads(sig_path.read_text()) if sig_path.exists() else {"signals": [], "facts": [], "non_signal": None, "caveats": []}
    sdir = art / "signals"
    pdir = art / "page"
    ov = overview_charts(store, cfg, pdir / "charts")
    detection_chart(ev, pdir / "charts" / "detection_f1.png")
    det = {d["id"]: d for d in ev["detectors"]}
    p = q["parse"]
    n_nodes = q["node_windows"]["nodes"]
    warn = det["warn_reference"]["per_split"]

    facts_html = "".join(
        f'<div class="fact"><div class="num">{E(fc["number"])}</div><h3>{E(fc["headline"])}</h3>{img(sdir / fc["chart"], fc["headline"])}</div>'
        for fc in sig.get("facts", [])) or '<div class="missing">Run <code>logpulse signals</code> to produce the three fact charts.</div>'

    # detection table
    order = ["agent", "lifecycle", "r1", "r2", "r3", "novelty", "random_forest", "warn_reference"]
    trs = []
    for k in order:
        d = det[k]
        v, t = d["per_split"]["validation"], d["per_split"]["test"]
        cls = ' class="hl"' if k == "agent" else ""
        tag = {"random_forest": '<span class="tag">upper bound</span>', "warn_reference": '<span class="tag">reference, not a detector</span>',
               "agent": '<span class="tag">agent verdict</span>'}.get(k, "")
        trs.append(f"<tr{cls}><td>{E(d['name'])}{tag}</td>" + "".join(
            f'<td class="n">{x["precision"]:.3f}</td><td class="n">{x["recall"]:.3f}</td><td class="n">{x["f1"]:.3f}</td>' for x in (v, t)) + "</tr>")
    det_table = ('<div class="scroll"><table><thead><tr><th>Detector</th><th class="n">Val P</th><th class="n">Val R</th><th class="n">Val F1</th>'
                 '<th class="n">Test P</th><th class="n">Test R</th><th class="n">Test F1</th></tr></thead><tbody>' + "".join(trs) + "</tbody></table></div>")
    # recall by type for agent verdict
    rbt_v, rbt_t = det["agent"]["recall_by_type"]["validation"], det["agent"]["recall_by_type"]["test"]
    types = sorted(set(rbt_v) | set(rbt_t), key=lambda t: -(rbt_v.get(t, {}).get("n", 0) + rbt_t.get(t, {}).get("n", 0)))
    def cell(rb, t):
        return (f'<td class="n">{rb[t]["n"]:,}</td><td class="n">{rb[t]["recall"]:.2f}</td>' if t in rb
                else '<td class="n">–</td><td class="n">–</td>')

    type_rows = "".join(f"<tr><td>type {E(t)}</td>{cell(rbt_v, t)}{cell(rbt_t, t)}</tr>" for t in types)
    sz = ev["split_sizes"]

    ex31 = next((x for x in exs if x["label_note"] == "type 31"), exs[0])
    rules = "".join(f"<li><b>{E(r['rule'])}</b> {E(r['text'])}: {E(r['detail'])}</li>" for r in ex31["detectors"]["lifecycle"]["rules_fired"])
    miss = ", ".join(f"{m['template_id']} (expected {m['expected']}, got {m['got']})" for m in ex31["missing_vs_nearest_normal"])
    extra = ", ".join(f"{m['template_id']} (expected {m['expected']}, got {m['got']})" for m in ex31["extra_vs_nearest_normal"])
    st = ev["spike_triage"]

    sig_html = []
    for sgl in sig.get("signals", []):
        exm = sgl.get("example", {})
        sig_html.append(
            f'<div class="card"><h3>{E(sgl["title"])}</h3><p><b>{E(sgl.get("headline", ""))}</b></p>'
            f'<p class="note">{E(sgl.get("definition", ""))}</p>'
            f'<div class="grid2"><div>{img(sdir / sgl["chart"], sgl["title"])}</div><div>{kv(sgl.get("result", {}))}</div></div>'
            f'<h3 style="margin-top:12px;font-size:15px">Worked example</h3><p>{E(exm.get("text", ""))}</p>{log_block(exm.get("lines", []))}</div>')
    ns = sig.get("non_signal")
    ns_html = (f'<div class="card"><h3>The non-signal: WARN volume</h3><p><b>{E(ns["headline"])}</b></p>'
               f'<div class="grid2"><div>{img(sdir / ns["chart"], "WARN volume vs anomalies")}</div><div>{kv(ns.get("result", {}))}</div></div></div>') if ns else ""
    caveats = "".join(f"<li>{E(c)}</li>" for c in sig.get("caveats", []))

    tc = q["template_counts"]
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LogPulse Day 1 checkpoint</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@600&family=Inter:wght@400;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<header class="band top"><div class="wrap">
<h1>HDFS logs: where the risk shows up, and where it doesn't</h1>
<p class="lede">We parsed all {p['events']:,} lines of HDFS_v1 ({q['time_span']['hours']} h, {q['sessions']['blocks']:,} blocks, {n_nodes} DataNodes) into queryable tables with zero rejected lines.
Our Anomaly Agent flags blocks and shows its evidence, reaching F1 {det['agent']['per_split']['validation']['f1']:.2f} on validation and {det['agent']['per_split']['test']['f1']:.2f} on test without a supervised model.
Three findings shape everything else:</p>
<div class="facts">{facts_html}</div>
</div></header>
<nav class="scroll" aria-label="Sections"><a href="#data">1. The data</a><a href="#patterns">2. Key patterns</a><a href="#detection">3. Detection</a><a href="#signals">4. Early signals</a><a href="#limits">5. Limits</a></nav>

<section class="band" id="data"><div class="wrap">
<h2>1. The data</h2>
<div class="grid2"><div>
<p>HDFS (Hadoop Distributed File System) splits files into 64 MB <b>blocks</b> and stores 3 copies (replicas) of each on different <b>DataNodes</b>. The <b>NameNode</b> is the master that tracks where every replica lives.
This log covers {q['time_span']['hours']} hours of benchmark jobs in November 2008, merged from 1 NameNode and {n_nodes} DataNodes.</p>
{kv({"log lines": p["events"], "rejected lines": p["rejects"], "parse rate": "100%" if p["rejects"] == 0 else f"{100 * p['parse_rate']:.4f}%",
     "blocks (labelled unit)": q["sessions"]["blocks"], "anomalous blocks": q["labels"]["anomalous"], "templates (event types)": len(tc),
     "DataNodes": n_nodes, "levels": "INFO / WARN only, no ERROR"})}
</div><div>
<h3>One line, field by field</h3>
<div class="line"><span class="f" style="--c:#2a7de1">081109 203518</span> <span class="f" style="--c:#0f9d8a">143</span> <span class="f" style="--c:#c98a00">INFO</span> <span class="f" style="--c:#0f9d8a">dfs.DataNode$DataXceiver:</span> <span class="f" style="--c:#7b8794">Receiving block</span> <span class="f" style="--c:#8a4fd8">blk_-1608999687919862906</span> <span class="f" style="--c:#7b8794">src: /10.250.19.102:54106 dest: /10.250.19.102:50010</span></div>
<ul class="legend"><li style="--c:#2a7de1">Date and time, 1-second resolution</li><li style="--c:#0f9d8a">Thread id and component (Java class)</li>
<li style="--c:#c98a00">Level: INFO or WARN, never used as a symptom</li><li style="--c:#8a4fd8">Block id: the session key that labels attach to</li>
<li style="--c:#7b8794">Template E5 "Receiving block [*] src: [*] dest: [*]"; the IP is the upstream sender</li></ul>
</div></div>
<h3 style="margin-top:22px">A healthy block's life: 19 lines, the most common shape (54% of blocks)</h3>
<ol class="flow"><li><b>E22 ×1</b>NameNode allocates the block</li><li><b>E5 ×3</b>3 DataNodes start receiving</li><li><b>E9 ×3</b>each replica fully received</li>
<li><b>E11 ×3</b>pipeline threads finish</li><li><b>E26 ×3</b>NameNode confirms each replica (~38 s)</li><li><b>E3/E4</b>optional reads</li>
<li><b>E23 ×3</b>NameNode schedules deletion</li><li><b>E21 ×3</b>DataNodes delete the files</li></ol>
<p class="note">The pipeline writes these contract tables: events (one row per line), block_sessions, node_windows (DataNode × 10 min), cluster_windows (minute), and a separate labels file that only evaluation code reads. One command rebuilds them in about a minute, and two runs give byte-identical files.</p>
</div></section>

<section class="band alt" id="patterns"><div class="wrap">
<h2>2. Key patterns</h2>
<div class="grid2">
<div class="card"><h3>Severity is misleading</h3><p>Flagging every block that has a WARN line gives precision {warn['validation']['precision']:.2f} on validation: almost all of those warnings come from harmless read noise (E4). Meanwhile many real failures, such as write IOExceptions (E7), are logged at INFO. The agent never uses log level as a symptom.</p></div>
<div class="card"><h3>Anomalies are wrong sequence shapes</h3><p>A failed write isn't announced by an error line; the events that should follow simply never appear. Example from the test period: {E(ex31['block_id'])} received {E(ex31['block_vector'])}. Missing compared with the nearest normal shape: {E(miss)}. Extra: {E(extra)}.</p></div>
</div>
<div class="grid2">
<div>{img(pdir / "charts" / "anomalies_over_time.png", "anomalies over time")}<p class="note">Anomalous blocks per 10 min: variance is {ov['time']['variance_to_mean']}× the mean, so anomalies come in bursts. Dashed lines mark the split cut-offs.</p></div>
<div>{img(pdir / "charts" / "node_anomaly_rate.png", "anomaly rate per node")}<p class="note">Four DataNodes have anomaly rates of {", ".join(f"{n} {100 * r:.1f}%" for n, r in ov['nodes']['outliers'].items())}, against a {100 * ov['nodes']['median_rate']:.1f}% median. Blocks touching them make up {100 * ov['nodes']['share_of_anomalies_touching_4']:.0f}% of anomalies. Write failures, though, are spread across the cluster.</p></div>
</div>
<div class="card"><h3>Deletion storms are normal</h3><p>Spike triage rule: {E(st['rule'])}. Of {st['high_volume_minutes']:,} high-volume minutes, {st['verdict_counts'].get('normal deletion storm', 0)} are deletion storms and {st['verdict_counts'].get('write-phase volume (workload, not a symptom)', 0)} are write-phase workload. None is an anomaly on its own; anomalous blocks inside them are still caught by the block-level detectors.</p></div>
</div></section>

<section class="band" id="detection"><div class="wrap">
<h2>3. Detection results</h2>
<p>The split is chronological, by block allocation time. Train: {E(ev['split']['train_end'])} and earlier ({sz['train']['blocks']:,} blocks). Validation: up to {E(ev['split']['valid_end'])} ({sz['validation']['blocks']:,} blocks, {sz['validation']['anomalous']:,} anomalous). Test: the rest ({sz['test']['blocks']:,} blocks, {sz['test']['anomalous']:,} anomalous). The <b>agent verdict</b> is lifecycle rules OR lifecycle-shape novelty. RandomForest is shown only as the supervised upper bound.</p>
<div class="grid2"><div>{det_table}</div><div>{img(pdir / "charts" / "detection_f1.png", "detection F1")}</div></div>
<div class="grid2" style="margin-top:18px"><div>
<h3>Agent recall per anomaly type</h3>
<div class="scroll"><table><thead><tr><th>Type</th><th class="n">Val n</th><th class="n">Val recall</th><th class="n">Test n</th><th class="n">Test recall</th></tr></thead><tbody>{type_rows}</tbody></table></div>
<p class="note">Type codes come from loghub's Event_traces.csv. Their meanings are inferred from each type's events, not documented, and they are used for evaluation only.</p>
</div><div class="card">
<h3>Evidence for one flagged block</h3>
<p>{E(ex31['block_id'])}, {E(ex31['time_window']['first'])} to {E(ex31['time_window']['last'])}. Rules fired:</p><ul>{rules}</ul>
<p>Novelty: {ex31['detectors']['novelty']['distance_to_nearest_normal']} events away from the nearest normal shape ({E(ex31['detectors']['novelty']['nearest_normal_vector'])}).</p>
{log_block(ex31['lines'][:8])}
</div></div>
<p class="note"><b>Read these scores with care.</b> {" ".join(E(n) for n in ev['notes'][:2])} On test, most false positives (about 1,560 of 1,686) are normal blocks that were re-replicated (an extra replica copied via E25/E18/E16/E6). The labels call these normal in the test period, while similar blocks in the training period were labelled type-0 anomalies.</p>
</div></section>

<section class="band alt" id="signals"><div class="wrap">
<h2>4. Early signals</h2>
<p>Which signs, if any, show up before an anomaly? We tested four, plus the most obvious candidate, which turns out not to be a signal.</p>
{"".join(sig_html) or '<div class="missing">Run <code>logpulse signals</code> to produce the early-signal section.</div>'}
{ns_html}
</div></section>

<section class="band" id="limits"><div class="wrap">
<h2>5. Limits</h2>
<ul class="lim">
<li><b>No CPU or memory data.</b> HDFS_v1 has no resource metrics at all, and we did not invent any. Replica confirmation lag (E22 to E26, per DataNode) is our performance signal.</li>
<li><b>The labels come from rules.</b> The dataset's labels were made by hand-written rules over these same events, so high detection scores are partly circular.</li>
<li><b>Prediction is local and short-range.</b> Write failures show within seconds, and slow nodes give minutes of warning. Delete-time anomalies (types 5, 4 and 21) appear hours after allocation, and nothing in the log predicts them earlier.</li>
<li><b>Timestamps have 1-second resolution, and there is no hostname field.</b> Node identity comes only from NameNode lines.</li>
<li><b>The training window is small.</b> Train is the first {100 * sz['train']['blocks'] / q['sessions']['blocks']:.0f}% of blocks. Behaviour drifts afterwards: re-replication becomes normal, and reads stop after about 06:00 on 11 Nov.</li>
{caveats}
</ul>
<p class="note">Built by <code>logpulse page</code> from data/contract/{source}/ and artifacts/{source}/. Split: {E(json.dumps(ev['split']))}.</p>
</div></section>
</body></html>"""
    out = cfg.path("paths", "reports_dir") / source
    out.mkdir(parents=True, exist_ok=True)
    path = out / "checkpoint.html"
    path.write_text(page)
    return path


def main(source: str = "hdfs_v1"):
    p = render(source)
    print(f"wrote {p} ({p.stat().st_size / 1e6:.1f} MB)")
