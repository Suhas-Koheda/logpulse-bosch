"""Demo dashboard: one self-contained HTML page built from the outputs on disk.

  .venv/bin/python -m logpulse.report.dashboard   ->  reports/dashboard/index.html
Sections: overview, incident explorer (Day 1 agent evidence), how ingestion works (step 1, with live examples and
code), how the feature builder works (step 2), results and early signals, cross-dataset patterns, generic detector.
"""
from __future__ import annotations

import ast
import base64
import html
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
E = html.escape


def img(p, alt=""):
    p = Path(p)
    if not p.exists():
        return f'<div class="missing">missing chart {E(p.name)}</div>'
    return f'<img alt="{E(alt)}" src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}">'


def code_of(path, *names):
    """Exact source of top-level functions / classes / methods (Class.method) from a file."""
    src = (ROOT / path).read_text()
    tree = ast.parse(src)
    out = []
    for name in names:
        cls, _, meth = name.partition(".")
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == cls:
                if meth:
                    for sub in node.body:
                        if isinstance(sub, ast.FunctionDef) and sub.name == meth:
                            out.append(ast.get_source_segment(src, sub, padded=True))
                else:
                    out.append(ast.get_source_segment(src, node))
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == name for t in node.targets):
                out.append(ast.get_source_segment(src, node))
    return "\n\n".join(out)


def pre(code, lang="python"):
    return f'<pre class="code" data-lang="{lang}">{E(code)}</pre>'


# ------------------------------------------------------------------ data
def live_ingestion_example(profile_path, line_pick=0, alert=False):
    from logpulse.core import ingest, profile as P
    from logpulse.core.templating import Templater
    prof = P.load(ROOT / profile_path)
    c = ingest._compile(prof)
    raw = ROOT / prof["default_raw_path"]
    line = None
    with open(raw, "rb") as f:
        for i, b in enumerate(f):
            s = b.decode("utf-8", "replace").rstrip("\n")
            if alert and not s.startswith("- ") and i > 0:
                line = s
                break
            if not alert and i == line_pick:
                line = s
                break
    m = c["line"].match(line)
    gd = m.groupdict(default="")
    ts = ingest._ts(gd, c["ts"], {})
    body = gd.get(c["body"], "")
    key, params = ingest.mask_message(body, c)
    tp = Templater.load(ROOT / "data" / "canonical" / prof["dataset"] / "templater.pkl")
    tid = tp.assign(key)
    ttext = next((t["text"] for t in json.loads((ROOT / "data" / "canonical" / prof["dataset"] / "templates.json").read_text()) if t["template_id"] == tid), "")
    keys = list(dict.fromkeys(c["key_rx"].findall(body))) if c["key_rx"] is not None else [gd.get(c["key_field"], "")]
    g = prof["grouping"]
    if g["mode"] == "window":
        w = int(g["window_s"])
        entity = f"{keys[0]}@{(ts // w) * w}"
    else:
        entity = keys[0]
    return {"dataset": prof["dataset"], "line": line, "fields": {k: v for k, v in gd.items()}, "ts": ts,
            "ts_text": pd.to_datetime(ts, unit="s").strftime("%Y-%m-%d %H:%M:%S"), "body": body, "mask_key": key,
            "params": params, "template_id": tid, "template_text": ttext, "entity_keys": keys, "entity_id": entity,
            "mode": g["mode"], "label_field": c["label"], "label_value": gd.get(c["label"] or "", None)}


def incidents(n_per_type=12):
    from logpulse.agents.anomaly import AnomalyAgent
    from logpulse.evaluation.labels import load_labels
    agent = AnomalyAgent("hdfs_v1").fit()
    sc = agent.score()
    lab = load_labels("hdfs_v1").reindex(sc.index)
    rng = np.random.default_rng(7)
    te = sc.split.isin(["validation", "test"])
    picks = []
    for t in [31, 3, 5, 0, 4, 1, 21, 7, 12, 8]:
        ids = sc.index[te & sc.agent_flag & (lab.label == 1) & (lab.type == t)]
        for b in rng.choice(ids, min(n_per_type, len(ids)), replace=False) if len(ids) else []:
            picks.append((b, "caught", f"type {t}"))
    for b in rng.choice(sc.index[te & sc.agent_flag & (lab.label == 0)], 12, replace=False):
        picks.append((b, "false alarm", "normal"))
    for b in rng.choice(sc.index[te & ~sc.agent_flag & (lab.label == 1)], 8, replace=False):
        picks.append((b, "missed", f"type {int(lab.loc[b, 'type'])}"))
    out = []
    for b, kind, note in picks:
        e = agent.explain(b, max_lines=25)
        e["kind"], e["truth"] = kind, note
        out.append(e)
    return out, agent.evaluate()


def feature_example():
    """Feature values for one normal and one failed write, from the generic bundle's feature statistics."""
    import joblib
    from logpulse.core import profile as P
    from logpulse.core.onboard import find_bundle
    prof = P.load(ROOT / "profiles/hdfs_v1.json")
    b, fp, _ = find_bundle("hdfs_v1", ROOT / prof["default_raw_path"], prof)
    if b is None:
        return None
    ents = pd.read_parquet(ROOT / "data/canonical/hdfs_v1/entities.parquet")
    lab = pd.read_parquet(ROOT / "data/canonical_labels/hdfs_v1/labels.parquet").set_index("entity_id")
    pick = {"normal block": "blk_-1608999687919862906", "failed write (anomaly)": "blk_-1000723577943457888"}
    rows = {}
    for spec_name in ["off60", "full"]:
        spec = joblib.load(b / "features" / f"{spec_name}.pkl")
        e = ents[ents.entity_id.isin(pick.values())].set_index("entity_id").loc[list(pick.values())].reset_index()
        X, names, info = spec.build("hdfs_v1", e)
        d = pd.DataFrame(X.toarray(), columns=names, index=list(pick))
        rows[spec_name] = d
    return {"bundle": str(b.relative_to(ROOT)), "frames": rows, "labels": {k: int(lab.loc[v, "label"]) for k, v in pick.items()}}


# ------------------------------------------------------------------ html
CSS = """
:root{color-scheme:light dark;--bg:light-dark(#fff,#16191c);--panel:light-dark(#d5dbe0,#22272b);--soft:light-dark(#eef1f3,#1c2023);
--ink:light-dark(#0b0c0d,#eef1f3);--mut:light-dark(#4a535b,#a9b2ba);--rule:light-dark(#c3cad0,#343a40);--red:light-dark(#d81e12,#ff5c4d);
--code:light-dark(#f5f7f8,#0f1214);--blue:light-dark(#1f5fbf,#7fb0ff);--green:light-dark(#0f7a55,#5fd3a5)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}html{scroll-padding-top:64px}
body{margin:0;background:var(--bg);color:var(--ink);font:15.5px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
h1,h2,h3{font-family:"Inter Tight",Inter,sans-serif;font-weight:600;letter-spacing:-.02em;line-height:1.1;margin:0}
h1{font-size:clamp(28px,3.8vw,42px)}h2{font-size:clamp(22px,2.4vw,28px);margin-bottom:10px}h3{font-size:17px;margin:0 0 6px}
p{margin:0 0 10px;max-width:78ch}code{font-family:"JetBrains Mono",monospace;font-size:.88em;overflow-wrap:anywhere}
.band{padding:clamp(22px,3vw,40px) max(4vw,16px)}.wrap{max-width:1280px;margin:0 auto}.top{background:var(--panel)}.alt{background:var(--soft)}
nav.bar{position:sticky;top:0;z-index:9;display:flex;gap:6px;overflow-x:auto;padding:8px max(4vw,16px);background:var(--bg);border-bottom:1px solid var(--rule)}
nav.bar a{flex:none;font-size:14px;text-decoration:none;color:inherit;padding:6px 12px;border:1px solid var(--rule);border-radius:99px}
nav.bar a:hover{background:var(--soft)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(11em,1fr));gap:10px;margin-top:18px}
.kpi{background:var(--bg);border:1px solid var(--rule);padding:12px 14px}.kpi b{display:block;font:600 clamp(22px,2.4vw,30px) "Inter Tight",sans-serif;white-space:nowrap}
.kpi span{color:var(--mut);font-size:13.5px}.kpi.red b{color:var(--red)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,30em),1fr));gap:20px 32px;align-items:start}
img{max-width:100%;height:auto;display:block;background:#fff;border:1px solid var(--rule)}
table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--rule);vertical-align:top}
th{color:var(--mut);font-weight:600}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}.scroll{overflow-x:auto}
tr.hl td{background:color-mix(in srgb,var(--red) 10%,transparent);font-weight:600}
.explorer{display:grid;grid-template-columns:minmax(0,22em) minmax(0,1fr);gap:16px;border:1px solid var(--rule);background:var(--bg)}
@media(max-width:820px){.explorer{grid-template-columns:1fr}}
.filters{display:flex;flex-wrap:wrap;gap:6px;padding:10px;border-bottom:1px solid var(--rule)}
.filters button{font:500 13px Inter,sans-serif;min-height:34px;padding:0 10px;border:1px solid var(--rule);background:var(--bg);color:var(--ink);cursor:pointer;border-radius:6px}
.filters button[aria-pressed=true]{background:var(--ink);color:var(--bg)}
#list{max-height:620px;overflow:auto}
.item{display:block;width:100%;text-align:left;border:0;border-bottom:1px solid var(--rule);background:none;color:inherit;padding:9px 12px;cursor:pointer;font:13px Inter,sans-serif}
.item:hover,.item.on{background:var(--soft)}.item .id{font-family:"JetBrains Mono",monospace;font-size:12px}
.tag{display:inline-block;font-size:11.5px;padding:0 7px;border-radius:99px;border:1px solid var(--rule);margin-right:4px}
.tag.caught{border-color:var(--green);color:var(--green)}.tag.false{border-color:var(--red);color:var(--red)}.tag.missed{border-color:var(--blue);color:var(--blue)}
#detail{padding:12px 16px 16px;max-height:680px;overflow:auto}
.logs{font:12px/1.6 "JetBrains Mono",monospace;background:var(--code);border:1px solid var(--rule);padding:8px 10px;overflow-x:auto;white-space:pre}
pre.code{font:12.5px/1.5 "JetBrains Mono",monospace;background:var(--code);border:1px solid var(--rule);padding:12px 14px;overflow-x:auto;margin:8px 0;max-height:520px}
details{margin:10px 0}summary{cursor:pointer;font-weight:600}
.flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,13em),1fr));gap:8px;margin:12px 0;padding:0;list-style:none;counter-reset:s}
.flow li{border:1px solid var(--rule);background:var(--bg);padding:10px 12px;font-size:13.5px;position:relative}
.flow li b{display:block;font-size:14px;margin-bottom:2px}
.trace{display:grid;grid-template-columns:minmax(9em,13em) minmax(0,1fr);gap:4px 12px;font-size:13.5px;margin:8px 0}
.trace dt{color:var(--mut)}.trace dd{margin:0;font-family:"JetBrains Mono",monospace;font-size:12.5px;overflow-wrap:anywhere}
.note{color:var(--mut);font-size:13.5px}.missing{padding:16px;border:1px dashed var(--red);color:var(--red)}
.pill{display:inline-block;padding:2px 9px;border-radius:99px;background:var(--soft);font-size:12.5px;margin:2px 4px 2px 0}
"""

JS = r"""
{
const D = JSON.parse(document.getElementById('incidents').textContent);
const list = document.getElementById('list'), det = document.getElementById('detail');
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let filt = 'all';
function render(){
  const rows = D.filter(d => filt === 'all' || d.kind === filt || d.truth === filt);
  list.innerHTML = rows.map((d,i) => `<button class="item" data-i="${D.indexOf(d)}"><span class="tag ${d.kind.split(' ')[0]}">${esc(d.kind)}</span><span class="tag">${esc(d.truth)}</span><div class="id">${esc(d.block_id)}</div><div class="note">${esc(d.time_window.first)} · ${d.detectors.lifecycle.rules_fired.map(r=>r.rule).join('+') || (d.detectors.novelty.flag ? 'novelty' : 'no rule')}</div></button>`).join('') || '<p class="note" style="padding:12px">No incidents for this filter.</p>';
  document.getElementById('count').textContent = rows.length + ' shown';
}
function show(i){
  const d = D[i];
  list.querySelectorAll('.item').forEach(b => b.classList.toggle('on', +b.dataset.i === i));
  const rules = d.detectors.lifecycle.rules_fired.map(r => `<li><b>${esc(r.rule)}</b> ${esc(r.text)} <span class="note">${esc(r.detail)}</span></li>`).join('') || '<li class="note">no lifecycle rule fired</li>';
  const mx = (a) => a.map(x => `<span class="pill">${esc(x.template_id)}: expected ${x.expected}, got ${x.got}</span>`).join('') || '<span class="note">none</span>';
  const lines = d.lines.map(l => `${esc(l.time)}  ${esc(l.template_id.padEnd(4))} ${esc(l.body.slice(0,140))}   [${esc(l.event_id)}]`).join('\n');
  det.innerHTML = `<h3 style="font-family:JetBrains Mono,monospace;font-size:15px">${esc(d.block_id)}</h3>
   <p><span class="tag ${d.kind.split(' ')[0]}">${esc(d.kind)}</span><span class="tag">truth: ${esc(d.truth)}</span><span class="tag">${esc(d.split)}</span>
   <span class="note">${esc(d.time_window.first)} → ${esc(d.time_window.last)}</span></p>
   <h3>Lifecycle rules</h3><ul>${rules}</ul>
   <h3>Shape vs nearest normal block</h3><p class="note">nearest normal: <code>${esc(d.detectors.novelty.nearest_normal_vector)}</code> (distance ${d.detectors.novelty.distance_to_nearest_normal})</p>
   <p><b>missing</b> ${mx(d.missing_vs_nearest_normal)}<br><b>extra</b> ${mx(d.extra_vs_nearest_normal)}</p>
   <p class="note">RandomForest p(anomaly) = ${d.detectors.random_forest.p_anomaly} (upper bound only)</p>
   <h3>Evidence: the block's log lines</h3><div class="logs">${lines}</div>`;
}
document.querySelector('.filters').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  filt = b.dataset.f; document.querySelectorAll('.filters button').forEach(x => x.setAttribute('aria-pressed', x === b ? 'true' : 'false'));
  render();
});
list.addEventListener('click', e => { const b = e.target.closest('.item'); if (b) show(+b.dataset.i); });
render(); show(0);
}
"""


def build(out_dir=ROOT / "reports" / "dashboard"):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    q1 = json.loads((ROOT / "data/contract/hdfs_v1/quality_report.json").read_text())
    sig = json.loads((ROOT / "artifacts/hdfs_v1/signals/signals.json").read_text())
    print("incidents ...", flush=True)
    inc, ev = incidents()
    det = {d["id"]: d for d in ev["detectors"]}
    print("live ingestion examples ...", flush=True)
    ex_h = live_ingestion_example("profiles/hdfs_v1.json", 0)
    ex_b = live_ingestion_example("profiles/bgl.json", alert=True)
    gq = {ds: json.loads((ROOT / f"data/canonical/{ds}/build_quality.json").read_text()) for ds in ["hdfs_v1", "bgl"]}
    print("feature example ...", flush=True)
    try:
        fx = feature_example()
    except Exception as e:  # the bundle may be rebuilding
        fx = {"error": f"{type(e).__name__}: {e}"}
    pat = pd.read_csv(ROOT / "reports/cross_dataset/pattern_tests.csv", index_col=0)
    abl = pd.read_csv(ROOT / "reports/cross_dataset/supervised_recipe_ablation.csv")

    # ---------- sections
    kpis = [(f"{q1['parse']['events']:,}", "log lines parsed, 0 rejected"), (f"{q1['sessions']['blocks']:,}", "blocks (sessions)"),
            (f"{q1['labels']['anomalous']:,}", "labelled anomalous blocks"),
            (f"{det['agent']['per_split']['validation']['f1']:.2f} / {det['agent']['per_split']['test']['f1']:.2f}", "Day 1 agent F1 (val / test), no supervised model"),
            ("0.06", "precision of 'any WARN = anomaly'"), ("100% · 87%", "type 3 / type 31 failures visible 5 s after start")]
    kpi_html = "".join(f'<div class="kpi{" red" if i == 4 else ""}"><b>{E(a)}</b><span>{E(b)}</span></div>' for i, (a, b) in enumerate(kpis))

    def trace(ex):
        rows = [("raw line", ex["line"]), ("regex fields", ", ".join(f"{k}={v!r}" for k, v in ex["fields"].items() if k != "body")),
                ("timestamp", f"{ex['ts']}  ({ex['ts_text']} UTC)"), ("message body", ex["body"]),
                ("masked key", ex["mask_key"]), ("params (masked values)", json.dumps(ex["params"])),
                ("Drain3 template", f"{ex['template_id']}: {ex['template_text']}"),
                ("entity", f"{ex['entity_id']}  (grouping mode: {ex['mode']})")]
        if ex["label_field"]:
            rows.append(("label field", f"{ex['label_field']}={ex['label_value']!r}: goes ONLY to the labels folder, never into events"))
        return '<dl class="trace">' + "".join(f"<dt>{E(a)}</dt><dd>{E(str(b))}</dd>" for a, b in rows) + "</dl>"

    prof_h = (ROOT / "profiles/hdfs_v1.json").read_text()
    prof_b = (ROOT / "profiles/bgl.json").read_text()

    # feature example table
    if fx and "frames" in fx:
        parts = []
        for spec_name, d in fx["frames"].items():
            keep = [c for c in d.columns if (d[c] != 0).any() and not c.startswith("first_s:")]
            t = d[keep].T.round(2)
            parts.append(f'<h3>{"first 60 seconds of the session (horizon model h60)" if spec_name == "off60" else "whole session (full-trace model)"}</h3>'
                         f'<div class="scroll"><table><thead><tr><th>feature</th>' + "".join(f"<th class='n'>{E(c)}</th>" for c in t.columns) +
                         "</tr></thead><tbody>" + "".join(f"<tr><td><code>{E(i)}</code></td>" + "".join(f"<td class='n'>{v:g}</td>" for v in r) + "</tr>"
                                                          for i, r in t.iterrows()) + "</tbody></table></div>")
        fx_html = f'<p class="note">Computed live from bundle <code>{E(fx["bundle"])}</code> with the stored feature statistics.</p>' + "".join(parts)
    else:
        fx_html = f'<div class="missing">Feature example unavailable right now ({E(str((fx or {}).get("error", "no bundle")))}); the bundle is being rebuilt.</div>'

    # results table
    order = ["agent", "lifecycle", "novelty", "random_forest", "warn_reference"]
    res_rows = "".join(
        f'<tr{" class=hl" if k == "agent" else ""}><td>{E(det[k]["name"])}</td>' +
        "".join(f'<td class="n">{det[k]["per_split"][s][m]:.3f}</td>' for s in ("validation", "test") for m in ("precision", "recall", "f1")) + "</tr>"
        for k in order)
    sig_cards = "".join(f'<div><h3>{E(s["title"])}</h3><p class="note">{E(s["headline"])}</p>{img(ROOT / "artifacts/hdfs_v1/signals" / s["chart"], s["title"])}</div>'
                        for s in sig["signals"])
    pat_rows = [r for r in pat.index if r.startswith(("T1 unit has warn", "T2", "T3 anom", "T5", "T6 disp", "T8", "T9 AUC next-window anomaly from warn", "T9 AUC next-window anomaly from anomaly", "T10 hot entity-window persistence: P(hot next | hot", "T11"))]
    pat_html = '<div class="scroll"><table><thead><tr><th>test</th>' + "".join(f"<th class='n'>{E(c)}</th>" for c in pat.columns) + "</tr></thead><tbody>" + \
        "".join(f"<tr><td>{E(r)}</td>" + "".join(f"<td class='n'>{E(str(pat.loc[r, c]))}</td>" for c in pat.columns) + "</tr>" for r in pat_rows) + "</tbody></table></div>"
    abl_p = abl.pivot_table(index="features", columns="dataset", values="pr_auc", aggfunc="first")
    abl_html = '<div class="scroll"><table><thead><tr><th>inputs</th>' + "".join(f"<th class='n'>{E(c)} PR-AUC</th>" for c in abl_p.columns) + "</tr></thead><tbody>" + \
        "".join(f"<tr><td>{E(i)}</td>" + "".join(f"<td class='n'>{'' if pd.isna(v) else f'{v:.3f}'}</td>" for v in r) + "</tr>" for i, r in abl_p.iterrows()) + "</tbody></table></div>"

    # generic detector status
    from logpulse.core import profile as P
    from logpulse.core.onboard import find_bundle
    gen_rows = []
    for ds in ["hdfs_v1", "bgl", "bgl_nonalert"]:
        try:
            prof = P.load(ROOT / f"profiles/{ds}.json")
            b, fp, _ = find_bundle(ds, ROOT / prof["default_raw_path"], prof)
        except Exception:
            b = None
        if b is None or not (b / "metrics_test.json").exists():
            gen_rows.append(f"<tr><td>{E(ds)}</td><td colspan='5' class='note'>onboarding in progress</td></tr>")
            continue
        mv = json.loads((b / "metrics.json").read_text())["models"]
        mt = json.loads((b / "metrics_test.json").read_text())["models"]
        for name in mv:
            v, t = mv[name]["validation"], mt[name]
            gen_rows.append(f"<tr><td>{E(ds)}</td><td><code>{E(name)}</code></td><td class='note'>{E(mv[name]['meaning'])}</td>"
                            f"<td class='n'>{v['f1']:.3f}</td><td class='n'>{t['f1']:.3f}</td><td class='n'>{t['pr_auc']:.3f}</td></tr>")

    code_ingest = code_of("logpulse/core/ingest.py", "GENERIC_MASKS", "mask_message", "parse_chunk")
    code_tpl = code_of("logpulse/core/templating.py", "Templater.fit", "Templater.assign")
    code_contract = code_of("logpulse/core/contract.py", "build")
    code_query = code_of("logpulse/core/features.py", "_query")
    code_guard = code_of("logpulse/core/labels.py", "feature_context", "_guard")
    code_fit = code_of("logpulse/core/features.py", "FeatureSpec.fit")
    code_build = code_of("logpulse/core/features.py", "FeatureSpec.build")

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LogPulse demo dashboard</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@600&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<header class="band top"><div class="wrap">
<h1>LogPulse: from raw logs to explained anomalies</h1>
<p style="margin-top:10px;font-size:16.5px">HDFS_v1 end to end: 11 million raw lines become clean tables, a detector that explains every flag, and early signals. The new generic detector learns each dataset from a profile, so it handles BGL with the same code.</p>
<div class="kpis">{kpi_html}</div></div></header>
<nav class="bar"><a href="#explorer">Incident explorer</a><a href="#ingestion">How ingestion works</a><a href="#features">How features work</a><a href="#results">Results</a><a href="#signals">Early signals</a><a href="#patterns">Across datasets</a><a href="#generic">Generic detector</a></nav>

<section class="band" id="explorer"><div class="wrap">
<h2>Incident explorer</h2>
<p>Real HDFS blocks from the validation and test periods, flagged (or missed) by the Day 1 Anomaly Agent. Click one to see why it was flagged: which lifecycle rules fired, which events are missing or extra compared with the nearest normal block, and the actual log lines with their event ids.</p>
<div class="explorer"><div><div class="filters">
<button data-f="all" aria-pressed="true">All</button><button data-f="caught" aria-pressed="false">Caught</button><button data-f="false alarm" aria-pressed="false">False alarms</button><button data-f="missed" aria-pressed="false">Missed</button>
<button data-f="type 31" aria-pressed="false">Type 31</button><button data-f="type 3" aria-pressed="false">Type 3</button><button data-f="type 5" aria-pressed="false">Type 5</button><button data-f="type 0" aria-pressed="false">Type 0</button>
<span class="note" id="count" style="align-self:center"></span></div><div id="list"></div></div><div id="detail"></div></div>
<p class="note">Type codes are loghub's undocumented anomaly categories (31 = write exception, 3 = abandoned write, 5 = delete error, 0 = re-replication). They're used only to label this demo.</p>
</div></section>

<section class="band alt" id="ingestion"><div class="wrap">
<h2>How ingestion works (step 1)</h2>
<p>All dataset knowledge lives in a <b>profile</b> (JSON). The core code only reads profiles, so it names no dataset, template or source-specific field. One command turns a raw file into the canonical contract tables:</p>
<ol class="flow">
<li><b>1 · Parse</b>The profile's regex splits each line into fields. The timestamp uses the profile's format. 12 parallel workers read byte ranges of the file, and bad lines go to <code>rejects.tsv</code> with a reason.</li>
<li><b>2 · Mask</b>Generic masks replace variables (paths, IPs, hex, UUIDs, any token with a digit) with placeholders, giving a <i>template key</i>. The masked values are kept as <code>params</code>.</li>
<li><b>3 · Template</b>Drain3 clusters the unique keys from the <b>training period only</b>. Every line is then matched to a template; lines that match nothing become <code>__unseen__</code>, which drives drift detection. <a href="how-templating-works.html">See it step by step →</a></li>
<li><b>4 · Group</b><i>Session</i> mode: an entity is every line sharing an id found by the profile's regex (an HDFS block). <i>Window</i> mode: an entity is one key in a fixed time window (a BGL node-hour).</li>
<li><b>5 · Label (kept apart)</b>Labels come from a file or from a line field, and are written to a separate folder that the feature builder cannot read.</li>
<li><b>6 · Write</b><code>events</code>, <code>entities</code>, <code>event_entity</code> (many to many) and <code>templates.json</code>, as Parquet, queried with DuckDB.</li></ol>
<div class="grid2">
<div><h3>A real HDFS line through the pipeline</h3>{trace(ex_h)}</div>
<div><h3>A real BGL alert line, same code, different profile</h3>{trace(ex_b)}</div></div>
<div class="scroll"><table style="margin-top:14px"><thead><tr><th>dataset</th><th class="n">lines</th><th class="n">rejects</th><th class="n">unique train keys</th><th class="n">templates</th><th class="n">unseen events (later periods)</th><th class="n">entities</th></tr></thead><tbody>
{"".join(f"<tr><td>{ds}</td><td class='n'>{g['parsed']:,}</td><td class='n'>{g['rejects']:,}</td><td class='n'>{g['unique_mask_keys_train']:,}</td><td class='n'>{g['templates']}</td><td class='n'>{g['unseen_events']:,}</td><td class='n'>{g['entities']:,}</td></tr>" for ds, g in gq.items())}
</tbody></table></div>
<div class="grid2" style="margin-top:12px">
<details><summary>The HDFS profile</summary>{pre(prof_h, "json")}</details>
<details><summary>The BGL profile</summary>{pre(prof_b, "json")}</details></div>
<details><summary>Code: masking and parsing (logpulse/core/ingest.py)</summary>{pre(code_ingest)}</details>
<details><summary>Code: Drain3 template mining on the training period (logpulse/core/templating.py)</summary>{pre(code_tpl)}</details>
<details><summary>Code: building the contract tables (logpulse/core/contract.py)</summary>{pre(code_contract)}</details>
</div></section>

<section class="band" id="features"><div class="wrap">
<h2>How the feature builder works (step 2)</h2>
<p>For every entity it computes generic features from the events, with no template names hard-coded. Two guards are enforced in code, not by convention:</p>
<div class="grid2">
<div><h3>Point-in-time guard</h3><p>The builder computes each entity's cut-off itself (<code>as_of = start + horizon</code>, capped by "now"), and drops later events in SQL before anything else. A model for "5 seconds after start" can never see second 6.</p>{pre(code_query)}</div>
<div><h3>Label guard</h3><p>The builder runs inside <code>feature_context()</code>. Any label read during a build raises <code>LabelAccessError</code>, and the builder never imports the label reader.</p>{pre(code_guard)}</div></div>
<h3 style="margin-top:12px">Feature families</h3>
<div class="scroll"><table><thead><tr><th>family</th><th>what it measures</th><th>fitted from</th></tr></thead><tbody>
<tr><td><code>count:&lt;template&gt;</code></td><td>How often each template occurs. Templates whose counts swing with the workload (detected from the variance in normal data, never by name) are clipped.</td><td>vocabulary from train entities</td></tr>
<tr><td><code>first_s:&lt;template&gt;</code></td><td>Seconds from entity start to each template's first occurrence</td><td>top templates in train</td></tr>
<tr><td><code>n_events, duration_s, max_gap_s, mean_gap_s</code></td><td>Size and timing, including gaps between consecutive events</td><td>none</td></tr>
<tr><td><code>oor_*</code></td><td>Out-of-range flags: a count, a gap or a size beyond the 99.9th percentile of normal train entities</td><td>normal train entities</td></tr>
<tr><td><code>markov_*</code></td><td>Transition surprise: how unlikely the event order is under a first-order Markov chain with start and end states</td><td>normal train sequences</td></tr>
<tr><td><code>nn_*</code></td><td>Events missing or extra against the nearest normal count vector, computed once per unique vector</td><td>normal train vectors</td></tr>
</tbody></table></div>
<h3 style="margin-top:14px">Real values: a normal block vs a failed write</h3>{fx_html}
<details><summary>Code: fitting the statistics (FeatureSpec.fit)</summary>{pre(code_fit)}</details>
<details><summary>Code: building the features (FeatureSpec.build)</summary>{pre(code_build)}</details>
</div></section>

<section class="band alt" id="results"><div class="wrap">
<h2>Day 1 detection results (HDFS_v1, chronological split)</h2>
<div class="grid2"><div class="scroll"><table><thead><tr><th>detector</th><th class="n">val P</th><th class="n">val R</th><th class="n">val F1</th><th class="n">test P</th><th class="n">test R</th><th class="n">test F1</th></tr></thead><tbody>{res_rows}</tbody></table>
<p class="note" style="margin-top:8px">The agent's verdict is lifecycle rules OR novelty, with no supervised model. RandomForest is an upper bound. The WARN row is a reference, showing why log level is never used as a symptom. Labels were made by rules over these same events, so the scores are partly circular.</p></div>
<div>{img(ROOT / "artifacts/hdfs_v1/page/charts/detection_f1.png", "detection F1")}</div></div>
</div></section>

<section class="band" id="signals"><div class="wrap"><h2>Early signals</h2><div class="grid2">{sig_cards}</div></div></section>

<section class="band alt" id="patterns"><div class="wrap">
<h2>What holds across datasets</h2>
<p>The same tests on HDFS, BGL and OpenStack. Consistent everywhere: severity is not a rule, anomalies come in bursts, recent anomalies predict the next ones (warnings don't), and bad machines stay bad. Dataset-specific: <b>which</b> input carries the signal.</p>
<div class="grid2"><div>{pat_html}</div><div><h3>One supervised recipe, trained on each dataset's own past</h3>{abl_html}<p class="note">HDFS lives in template counts, BGL in severity × template, OpenStack in timing (too few labels to train).</p></div></div>
</div></section>

<section class="band" id="generic"><div class="wrap">
<h2>The generic detector (in progress)</h2>
<ol class="flow">
<li><b>Onboard (once)</b><code>logpulse onboard &lt;raw&gt; --profile &lt;p&gt;</code>: contract tables, templates, label check (at least 50 positives per split), features, a LightGBM model per horizon plus one for the full trace, calibration, depth-3 tree, frozen bundle, test scored once.</li>
<li><b>Bundle</b><code>bundles/&lt;dataset&gt;/&lt;fingerprint&gt;/</code>. The fingerprint is path + size + modified time + parser version + profile. Same fingerprint: reuse. Changed: onboard again.</li>
<li><b>Query</b>Load the bundle, never train, build features from the events seen so far, return probability → High/Medium/Low, top features and the tree branch. The LLM explains only Medium and High entities, citing event ids.</li>
<li><b>Drift</b>On each query batch: the share of unseen templates and the shift in template frequencies. Flags "re-onboarding recommended".</li></ol>
<div class="scroll"><table><thead><tr><th>dataset</th><th>model</th><th>meaning</th><th class="n">val F1</th><th class="n">test F1</th><th class="n">test PR-AUC</th></tr></thead><tbody>{"".join(gen_rows)}</tbody></table></div>
<p class="note">Snapshot built {time.strftime('%Y-%m-%d %H:%M')} UTC. Numbers for the generic detector are preliminary while onboarding is being finalised.</p>
</div></section>
<script type="application/json" id="incidents">{json.dumps(inc, default=str).replace("</", "<\\/")}</script>
<script>{JS}</script>
</body></html>"""
    path = out_dir / "index.html"
    path.write_text(page)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s; incidents: {len(inc)}")
    return path


if __name__ == "__main__":
    build()
