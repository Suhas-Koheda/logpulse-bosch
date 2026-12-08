"""EDA for the OpenStack (nova) loghub dataset.

Usage (run from eda/openstack_hadoop/):
    python3 -P scripts/eda_openstack.py <OpenStack.parquet> <figures_dir>
Prints all numbers used in FINDINGS.md and writes os_*.png figures.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plotstyle import apply_style, C_NORMAL, C_ANOM, C_THIRD, C_GRID, C_INK2

pq, figdir = Path(sys.argv[1]), Path(sys.argv[2])
figdir.mkdir(parents=True, exist_ok=True)
apply_style()
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 140)
pd.set_option("display.max_rows", 200)

df = pd.read_parquet(pq)
SPLITS = ["normal1", "normal2", "abnormal"]
LAB = set(df.loc[df.is_anomalous_instance, "instance_id"])


def h(title):
    print("\n" + "=" * 100 + "\n## " + title + "\n" + "=" * 100)


# ---------------------------------------------------------------- 1. scale, span, services, levels
h("1. Scale & time span per split")
span = df.groupby("split").agg(lines=("ts", "size"), start=("ts", "min"), end=("ts", "max"))
span["hours"] = (span.end - span.start).dt.total_seconds() / 3600
span["lines_per_min"] = span.lines / (span.hours * 60)
print(span.loc[SPLITS])
print("\nlines by split x service")
print(pd.crosstab(df.split, df.service, margins=True).loc[SPLITS + ["All"]])
print("\nlines by split x level")
print(pd.crosstab(df.split, df.level, margins=True).loc[SPLITS + ["All"]])
print("\nlevel x service (all splits)")
print(pd.crosstab(df.service, df.level))
print("\ncomponents (top 20)")
print(df.groupby(["service", "component"]).size().sort_values(ascending=False).head(20))
print("\nctx kinds:", df.ctx_kind.value_counts().to_dict())
print("distinct pids per service:", df.groupby("service").pid.nunique().to_dict())

# per-hour warn/error rates per service & split
h("1b. WARNING/ERROR/CRITICAL per hour, by split and service")
wr = df[df.level.isin(["WARNING", "ERROR", "CRITICAL"])]
r = wr.groupby(["split", "service", "level"]).size().unstack("level").fillna(0)
r = r.div(span.hours, level="split", axis=0)
print(r.round(2))
print("\nWARNING/ERROR/CRITICAL templates by split:")
print(wr.groupby(["split", "level", "template"]).size().sort_index().to_string())

# ---------------------------------------------------------------- 2. templates
h("2. Templates (regex-masked) - head vs tail")
vc = df.template.value_counts()
cum = vc.cumsum() / vc.sum()
print("distinct masked templates:", len(vc))
for k in [1, 5, 10, 20, 30]:
    print(f"top {k:>2} templates cover {100*cum.iloc[k-1]:.2f}% of lines")
print("templates with <=10 lines:", (vc <= 10).sum(), " singletons:", (vc == 1).sum())
print("loghub 2k-sample templates (43) match %.2f%% of all lines; distinct loghub ids seen: %d"
      % (100 * df.loghub_event_id.notna().mean(), df.loghub_event_id.nunique()))
tpl_by_split = df.groupby("split").template.agg(set)
norm_t = tpl_by_split["normal1"] | tpl_by_split["normal2"]
print("templates per split:", {s: len(tpl_by_split[s]) for s in SPLITS})
print("templates present in abnormal but never in normal:", sorted(tpl_by_split["abnormal"] - norm_t))
print("templates in normal but not in abnormal (count):", len(norm_t - tpl_by_split["abnormal"]))

# HTTP status codes
h("2b. HTTP status by endpoint")
api = df[df.http_status.notna()].copy()
print(pd.crosstab([api.http_method, api.http_path], api.http_status).sort_values(200.0, ascending=False).head(25))

# ---------------------------------------------------------------- 3. labels and per-instance lifecycle
h("3. Labels: anomalous instances")
inst = df.dropna(subset=["instance_id"])
ninst = inst.groupby("split").instance_id.nunique()
print("distinct instances per split:", ninst.to_dict(), " total distinct:", inst.instance_id.nunique())
print("labeled instances:", sorted(LAB))
ab = df[df.split == "abnormal"]
print("abnormal split: anomalous-instance lines %d / %d = %.3f%%; instances %d / %d = %.2f%%" % (
    ab.is_anomalous_instance.sum(), len(ab), 100 * ab.is_anomalous_instance.mean(),
    len(LAB), ninst["abnormal"], 100 * len(LAB) / ninst["abnormal"]))
print("lines per labeled instance:", inst[inst.is_anomalous_instance].groupby("instance_id").size().to_dict())
print("levels in labeled-instance lines:", inst[inst.is_anomalous_instance].level.value_counts().to_dict())

# Lifecycle events -> per-instance phase timings
EV = {
    "claim": "Attempting claim",
    "create_image": "Creating image",
    "vm_started": "VM Started",
    "vm_paused": "VM Paused",
    "vif_plugged": "Creating event network-vif-plugged",
    "spawned": "Instance spawned successfully",
    "build_done": "seconds to build instance",
    "delete_api": '"DELETE ',
    "terminate": "Terminating instance",
    "destroyed": "Instance destroyed successfully",
    "dealloc_done": "seconds to deallocate network",
    "vm_stopped": "VM Stopped",
}
rows = []
for key, pat in EV.items():
    sub = inst[inst.content.str.contains(pat, regex=False)]
    g = sub.groupby(["split", "instance_id"]).ts.min().rename(key)
    rows.append(g)
life = pd.concat(rows, axis=1)
took = inst.dropna(subset=["took_s"]).pivot_table(index=["split", "instance_id"], columns="took_what",
                                                    values="took_s", aggfunc="first")
took.columns = [f"took_{c}_s" for c in took.columns]
life = life.join(took)
life["n_lines"] = inst.groupby(["split", "instance_id"]).size()
life["label"] = life.index.get_level_values(1).isin(LAB)


def sec(a, b):
    return (life[b] - life[a]).dt.total_seconds()


life["ph_claim_to_image"] = sec("claim", "create_image")
life["ph_image_to_started"] = sec("create_image", "vm_started")
life["ph_started_to_vif"] = sec("vm_started", "vif_plugged")
life["ph_vif_to_spawned"] = sec("vif_plugged", "spawned")
life["ph_build_to_delete"] = sec("build_done", "delete_api")
life["ph_delete_to_stopped"] = sec("delete_api", "vm_stopped")
life["lifetime_s"] = sec("claim", "vm_stopped")
# per-instance API latencies (GET servers/<uuid>, DELETE)
g_inst = api[api.instance_id.notna()].groupby(["split", "instance_id", "http_method"]).resp_time_s.max().unstack()
g_inst.columns = [f"api_{c.lower()}_rt_s" for c in g_inst.columns]
life = life.join(g_inst)
# POST /servers response time via req-id link to compute claim line
post = api[(api.http_method == "POST") & (api.http_path == "/v2/<tenant>/servers")][["req_id", "resp_time_s"]]
claim_req = inst[inst.content.str.contains("Attempting claim", regex=False)][["split", "instance_id", "req_id"]]
pr = claim_req.merge(post, on="req_id", how="left").set_index(["split", "instance_id"]).resp_time_s
life["api_post_rt_s"] = pr[~pr.index.duplicated()]
complete = life.dropna(subset=["claim", "build_done", "vm_stopped"])
print("complete lifecycles per split:", complete.groupby(level=0).size().to_dict())

feat = ["took_spawn_s", "took_build_s", "took_destroy_s", "took_deallocate_s", "ph_claim_to_image",
        "ph_image_to_started", "ph_started_to_vif", "ph_vif_to_spawned", "ph_build_to_delete",
        "ph_delete_to_stopped", "lifetime_s", "n_lines", "api_get_rt_s", "api_delete_rt_s",
        "api_post_rt_s"]
grp = np.where(life.label, "abnormal-LABELED",
               np.where(life.index.get_level_values(0) == "abnormal", "abnormal-unlabeled", "normal(1+2)"))
summ = life[feat].groupby(grp).describe(percentiles=[.5, .99]).T
print("\nPer-instance lifecycle features (seconds):")
print(summ.round(3).to_string())
print("\nLabeled instances in detail:")
print(life[life.label][feat].round(2).T)

# sequence check (DeepLog-style)
h("3b. Event-sequence view (template-id order per instance)")
seq = inst.sort_values(["ts", "line_no"]).groupby(["split", "instance_id"]).template_id.agg(tuple)
normal_seqs = seq.loc[["normal1", "normal2"]]
nseq_counts = normal_seqs.value_counts()
print("distinct per-instance sequences: normal %d (over %d instances), abnormal %d (over %d)" % (
    normal_seqs.nunique(), len(normal_seqs), seq.loc["abnormal"].nunique(), len(seq.loc["abnormal"])))
print("top-3 normal sequences cover %.1f%% of normal instances" % (100 * nseq_counts.head(3).sum() / len(normal_seqs)))
for iid in sorted(LAB):
    s = seq.loc[("abnormal", iid)]
    print(iid, "len", len(s), "identical sequence count in normal:", int(nseq_counts.get(s, 0)))
bigr_norm = set()
for s in normal_seqs:
    bigr_norm |= set(zip(s, s[1:]))
unseen = seq.loc["abnormal"].map(lambda s: sum((a, b) not in bigr_norm for a, b in zip(s, s[1:])))
print("abnormal instances with >=1 unseen bigram: %d / %d; among labeled: %s" % (
    (unseen > 0).sum(), len(unseen), unseen[unseen.index.isin(LAB)].to_dict()))
ab_lab = unseen.index.isin(LAB)
print("AUC of 'unseen-bigram count' for labeled vs unlabeled (abnormal split): %.3f" %
      roc_auc_score(ab_lab, unseen.values))

# ---------------------------------------------------------------- 4. response times
h("4. API response time (nova-api 'time:' field, seconds)")
api["endpoint"] = api.http_method + " " + api.http_path.str.replace(r"^/(openstack|latest)/.*", r"/\1/<metadata>", regex=True)
rt = api.groupby(["endpoint", "split"]).resp_time_s.describe(percentiles=[.5, .95, .99])
print(rt[rt["count"] > 20].round(4).to_string())
print("\nslowest 15 API calls overall:")
print(api.nlargest(15, "resp_time_s")[["split", "ts", "endpoint", "http_status", "resp_time_s"]].to_string())
det = api[api.endpoint == "GET /v2/<tenant>/servers/detail"].set_index("ts").sort_index()
# per-minute p95 of the steady polling endpoint
p = det.groupby("split").resp_time_s.resample("1min").quantile(0.95).dropna()
print("\nGET servers/detail per-minute p95: per split describe")
print(p.groupby(level=0).describe(percentiles=[.5, .99]).round(4))
# response-time during labeled-anomaly lifecycles vs other lifecycles (abnormal split)
lab_win = life.loc["abnormal"].dropna(subset=["claim", "vm_stopped"])
dab = det[det.split == "abnormal"]
inside = np.zeros(len(dab), bool)
for iid, r_ in lab_win[lab_win.label].iterrows():
    inside |= (dab.index >= r_.claim) & (dab.index <= r_.vm_stopped)
print("servers/detail during labeled-instance lifecycles: n=%d median=%.4f p95=%.4f | elsewhere in abnormal: n=%d median=%.4f p95=%.4f" % (
    inside.sum(), dab.resp_time_s[inside].median(), dab.resp_time_s[inside].quantile(.95),
    (~inside).sum(), dab.resp_time_s[~inside].median(), dab.resp_time_s[~inside].quantile(.95)))
print("servers/detail resp_len by split:", det.groupby("split").resp_len.describe().round(1).to_string())
print("corr(resp_len, resp_time) for servers/detail: %.3f" % det[["resp_len", "resp_time_s"]].corr().iloc[0, 1])

# ---------------------------------------------------------------- 5. numeric 'resource' signals
h("5. Resource-like numeric fields")
fr = df.dropna(subset=["host_used_ram_mb"])
print("Final resource view samples:", len(fr))
print(fr.groupby("split")[["host_used_ram_mb", "host_used_vcpus", "host_used_disk_gb"]].describe().T.round(1))
cl = df.dropna(subset=["claim_mem_mb"])
print("claim sizes:", cl.groupby(["claim_mem_mb", "claim_disk_gb", "claim_vcpus"]).size().to_dict())
sy = df.dropna(subset=["sync_db_instances"])
print("power-state sync mismatches (db vs hypervisor):",
      sy.groupby(["split", "sync_db_instances", "sync_hv_instances"]).size().to_dict())

# ---------------------------------------------------------------- 6. precursors / early detection
h("6. Precursors and early (in-flight) detection")
nrm = life[~life.label & (life.index.get_level_values(0) != "abnormal")]
thr_img = nrm.ph_image_to_started.quantile(0.999)
thr_img_max = nrm.ph_image_to_started.max()
print("normal 'Creating image -> VM Started' p50=%.2f p99.9=%.2f max=%.2f s" % (
    nrm.ph_image_to_started.median(), thr_img, thr_img_max))
for iid, r_ in life[life.label].iterrows():
    alarm = r_.create_image + pd.Timedelta(seconds=thr_img_max)
    lead_build = (r_.build_done - alarm).total_seconds()
    print(f"{iid[1]}: create_image {r_.create_image.time()}  VM Started after {r_.ph_image_to_started:.2f}s; "
          f"alarm possible at {alarm.time()} (no 'VM Started' within normal max {thr_img_max:.2f}s), "
          f"which is {lead_build:.1f}s before 'Took .. to build' at {r_.build_done.time()}")
# Did warnings/errors rise before labeled anomalies?
for iid, r_ in life[life.label].iterrows():
    w = df[(df.split == "abnormal") & (df.ts >= r_.claim - pd.Timedelta(minutes=30)) & (df.ts < r_.claim)]
    print(f"{iid[1]}: 30 min before claim -> WARNING={int((w.level=='WARNING').sum())}, "
          f"ERROR={int((w.level=='ERROR').sum())}, lines={len(w)}")
wa = df[(df.split == "abnormal") & (df.level == "WARNING")].set_index("ts").resample("30min").size()
print("abnormal-split WARNING count per 30 min:", wa.to_dict())
# spawn-time sequence in abnormal split around the anomalies
sp = life.loc["abnormal"].sort_values("claim")[["claim", "took_spawn_s", "label"]].dropna()
sp["prev3_mean"] = sp.took_spawn_s.shift(1).rolling(3).mean()
print("\nspawn times of the 3 instances BEFORE each labeled instance (trend check):")
for iid in sp[sp.label].index:
    i = sp.index.get_loc(iid)
    print(iid, "prev:", sp.took_spawn_s.iloc[max(0, i - 3):i].round(2).tolist(), "-> this:", round(sp.took_spawn_s.iloc[i], 2),
          "next:", sp.took_spawn_s.iloc[i + 1:i + 3].round(2).tolist())
print("\nall abnormal-split instances with spawn > normal max (%.2f):" % nrm.took_spawn_s.max())
print(sp[sp.took_spawn_s > nrm.took_spawn_s.max()])

# ---------------------------------------------------------------- 7. cross-service timeline
h("7. Cross-service timeline for one labeled instance (instance id + req-id expansion)")


def trace(split, iid):
    base = df[(df.split == split) & (df.instance_id == iid)]
    reqs = set(base.loc[base.ctx_kind == "user_request", "req_id"].dropna())
    ext = df[(df.split == split) & df.req_id.isin(reqs)]
    t = pd.concat([base, ext]).drop_duplicates(subset=["split", "line_no"]).sort_values(["ts", "line_no"])
    return t


ex = sorted(LAB)[0]
t = trace("abnormal", ex)
t0 = t.ts.min()
t["t_plus_s"] = (t.ts - t0).dt.total_seconds().round(3)
print(t[["ts", "t_plus_s", "service", "component", "req_id", "content"]].assign(
    req_id=lambda x: x.req_id.str[:12], content=lambda x: x.content.str.slice(0, 110)).to_string(index=False))
print("services in trace:", t.service.value_counts().to_dict(), " distinct req ids:", t.req_id.nunique())
# a matching normal instance with typical spawn time for comparison
nn = nrm.loc["normal1"]
ref = (nn.took_spawn_s - nn.took_spawn_s.median()).abs().idxmin()
print("reference normal instance:", ref, "spawn", nn.loc[ref, "took_spawn_s"])

# ---------------------------------------------------------------- 8. normal spikes vs anomalies
h("8. Normal spikes vs real anomalies")
err = df[df.level.isin(["ERROR", "CRITICAL"])]
bursts = err.groupby(["split", err.ts.dt.floor("1min"), "component"]).size()
print("ERROR/CRITICAL bursts (per minute) - all in NORMAL splits:")
print(bursts.to_string())
print("labeled instances overlapping any ERROR minute:", 0 if err[err.split == "abnormal"].empty else "check")
print("404 responses by endpoint and split:")
print(api[api.http_status == 404].groupby(["split", "endpoint"]).size())
print("503 responses:")
print(api[api.http_status == 503][["split", "ts", "endpoint", "resp_time_s"]].to_string())
# The 06:25 identity-service incident in normal2: what happened to the workload afterwards?
inc = pd.Timestamp("2017-05-17 06:25:03")
n2 = df[df.split == "normal2"]
n2det = n2[n2.http_path == "/v2/<tenant>/servers/detail"]
pre_h = n2det[(n2det.ts >= inc - pd.Timedelta(hours=6)) & (n2det.ts < inc)]
post_h = n2det[n2det.ts >= inc]
hrs_after = (n2.ts.max() - inc).total_seconds() / 3600
print(f"normal2 incident at {inc}: servers/detail calls 6h before = {len(pre_h)} ({len(pre_h)/6:.0f}/h); "
      f"after = {len(post_h)} over {hrs_after:.2f}h")
print("last POST /servers (VM create) in normal2:",
      n2[(n2.http_method == "POST") & (n2.http_path == "/v2/<tenant>/servers")].ts.max())
print("lines after incident by service:", n2[n2.ts >= inc].service.value_counts().to_dict())
print("log-file name switches (rotation) in normal2:")
print(n2.groupby("logrecord").ts.agg(["min", "max", "size"]).to_string())
post_rt = api[(api.split == "normal2") & (api.ts >= inc) & (api.ts < inc + pd.Timedelta(seconds=20))]
print("API calls in the 20 s after the 503:")
print(post_rt[["ts", "endpoint", "http_status", "resp_time_s"]].to_string())
print("last line of normal1:", df[df.split == "normal1"].sort_values("ts").iloc[-1][["ts", "level", "content"]].to_dict())
fr_after = n2[(n2.ts >= inc) & n2.host_used_ram_mb.notna()]
print("Final resource view after incident: used_ram values", fr_after.host_used_ram_mb.value_counts().to_dict())
# ERROR tracebacks: race with instance deletion?
h("8b. Image-cache ERROR bursts vs instance deletion (race check)")
tb = df[df.content.fillna("").str.startswith("InvalidDiskInfo")]
for _, r_ in tb.iterrows():
    dl = df[(df.split == r_.split) & (df.instance_id == r_.instance_id) &
            df.content.str.contains("Deletion of", regex=False)]
    gap = (r_.ts - dl.ts.iloc[0]).total_seconds() if len(dl) else np.nan
    print(f"{r_.split} {r_.ts} instance {r_.instance_id[:8]}: error {gap*1000:.0f} ms after 'Deletion of ... complete'")

# ---------------------------------------------------------------- 9. baseline detector
h("9. Baseline: per-instance features, train on normal, score abnormal split")
F = ["took_spawn_s", "took_build_s", "took_destroy_s", "took_deallocate_s", "ph_image_to_started",
     "ph_started_to_vif", "ph_vif_to_spawned", "api_get_rt_s", "api_delete_rt_s", "api_post_rt_s"]
# only complete lifecycles (VMs cut off at file boundaries have missing phases)
L = life.dropna(subset=["claim", "build_done", "vm_stopped"]).copy()
L[F] = L[F].fillna(L[F].median())
tr = L[L.index.get_level_values(0) != "abnormal"]
te = L.loc[["abnormal"]]
print("instances: train(normal) %d, test(abnormal) %d of which labeled %d" % (len(tr), len(te), te.label.sum()))
med = tr[F].median()
scale = np.maximum(1.4826 * (tr[F] - med).abs().median(), 0.1 * tr[F].std())
z = ((te[F] - med) / scale).abs()
te_score = z.max(axis=1)
y = te.label.values
print("robust-z (max over features) AUC: %.3f" % roc_auc_score(y, te_score))
train_z = ((tr[F] - med) / scale).abs().max(axis=1)
thr = train_z.quantile(0.995)
pred = te_score > thr
print("threshold = 99.5th pct of normal max|z| = %.2f -> flagged %d of %d abnormal-split instances; TP=%d FP=%d FN=%d" % (
    thr, pred.sum(), len(pred), (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()))
print("which feature drives max|z| for labeled:", z[y].idxmax(axis=1).to_dict())
# single-feature rule
for f in ["took_spawn_s", "ph_image_to_started"]:
    thr1 = tr[f].max()
    pr1 = te[f] > thr1
    print(f"rule {f} > normal max ({thr1:.2f}): TP={int((pr1 & y).sum())} FP={int((pr1 & ~y).sum())} FN={int((~pr1 & y).sum())}; AUC={roc_auc_score(y, te[f]):.3f}")
iso = IsolationForest(n_estimators=300, random_state=0, contamination="auto").fit(tr[F])
s_iso = -iso.score_samples(te[F])
print("IsolationForest AUC: %.3f; labeled ranks (1=most anomalous): %s" % (
    roc_auc_score(y, s_iso), sorted((pd.Series(s_iso).rank(ascending=False)[y]).astype(int).tolist())))
# 'naive' log-level baseline
lvl = df[df.split == "abnormal"].groupby("instance_id")["level"].agg(lambda s: (s != "INFO").sum())
print("instances with any non-INFO line in abnormal split:", int((lvl > 0).sum()), "(labeled among them:",
      int(lvl[lvl.index.isin(LAB)].gt(0).sum()), ")")

# ---------------------------------------------------------------- 10. deeper cross-service analysis
h("10. Where is nova-scheduler in the request flow?")
sch = df[df.service == "nova-scheduler"]
print("scheduler templates by split:")
print(sch.groupby(["split", "template"]).size().to_string())
print("scheduler lines with an instance id: %d; scheduler req-ids shared with api/compute: %d; ctx kinds: %s" % (
    sch.instance_id.notna().sum(), sch.req_id.isin(df[df.service != "nova-scheduler"].req_id).sum(),
    sch.ctx_kind.value_counts().to_dict()))
print("scheduler line interval (s):", sch.groupby("split").ts.apply(
    lambda s: s.diff().dt.total_seconds().median()).round(1).to_dict())
rq = df.dropna(subset=["req_id"]).groupby("req_id").service.agg(lambda s: "+".join(sorted(set(s))))
print("request ids by set of services they appear in:", rq.value_counts().to_dict())
print("which user-request templates carry a req id seen in BOTH api and compute:")
both = rq[rq == "nova-api+nova-compute"].index
print(df[df.req_id.isin(both)].groupby(["service", "template"]).size().sort_values(ascending=False).head(6).to_string())

h("10b. API -> compute hop: POST /servers (api) -> 'Attempting claim' (compute), same req id")
post_ts =api[(api.http_method == "POST") & (api.http_path == "/v2/<tenant>/servers")][["req_id", "ts", "resp_time_s"]]
hop = claim_req.merge(post_ts, on="req_id").merge(
    inst[inst.content.str.contains("Attempting claim", regex=False)][["split", "instance_id", "ts"]].rename(columns={"ts": "claim_ts"}),
    on=["split", "instance_id"])
hop["api_log_to_claim_s"] = (hop.claim_ts - hop.ts).dt.total_seconds()
hop["req_start_to_claim_s"] = hop.api_log_to_claim_s + hop.resp_time_s
hop["grp"] = np.where(hop.instance_id.isin(LAB), "abnormal-LABELED",
                      np.where(hop.split == "abnormal", "abnormal-unlabeled", "normal(1+2)"))
print(hop.groupby("grp")[["api_log_to_claim_s", "req_start_to_claim_s"]].describe(percentiles=[.5, .99]).T.round(3).to_string())
nh = hop[hop.grp == "normal(1+2)"].api_log_to_claim_s
for _, r_ in hop[hop.grp == "abnormal-LABELED"].iterrows():
    print(f"  {r_.instance_id[:8]} api->claim {r_.api_log_to_claim_s:.3f}s = normal percentile {100*(nh < r_.api_log_to_claim_s).mean():.1f}")

h("10c. Symptom in nova-api of a nova-compute problem: client polling per VM")
det_ts = api[api.http_path == "/v2/<tenant>/servers/detail"][["split", "ts"]].sort_values("ts")
pl = life.dropna(subset=["claim", "build_done", "delete_api"]).reset_index()
pl = pl.merge(hop[["instance_id", "ts"]].rename(columns={"ts": "post_ts"}), on="instance_id", how="inner")
cnt = []
for s_, g in pl.groupby("split"):
    t_ = det_ts[det_ts.split == s_].ts.values
    a_ = np.searchsorted(t_, g.post_ts.values)
    b_ = np.searchsorted(t_, g.build_done.values)
    c_ = np.searchsorted(t_, g.delete_api.values)
    cnt.append(pd.DataFrame({"split": s_, "instance_id": g.instance_id.values, "label": g.label.values,
                             "polls_post_to_build": b_ - a_, "polls_post_to_delete": c_ - a_,
                             "post_to_delete_s": (g.delete_api - g.post_ts).dt.total_seconds().values,
                             "took_spawn_s": g.took_spawn_s.values, "claim": g.claim.values}))
polls = pd.concat(cnt)
polls["grp"] = np.where(polls.label, "abnormal-LABELED",
                        np.where(polls.split == "abnormal", "abnormal-unlabeled", "normal(1+2)"))
print(polls.groupby("grp")[["polls_post_to_build", "post_to_delete_s"]].describe(percentiles=[.5, .99]).T.round(2).to_string())
print("labeled:", polls[polls.label][["instance_id", "polls_post_to_build", "post_to_delete_s"]].to_string(index=False))
print("corr(polls_post_to_build, took_spawn_s) over all VMs: %.3f" % polls[["polls_post_to_build", "took_spawn_s"]].corr().iloc[0, 1])
npoll = polls[polls.grp == "normal(1+2)"].polls_post_to_build
print("polls rule (> normal max %d): flagged in abnormal split: %s" % (
    npoll.max(), polls[(polls.split == "abnormal") & (polls.polls_post_to_build > npoll.max())][["instance_id", "label", "polls_post_to_build"]].to_dict("records")))

h("10d. nova-compute 'log silence' (time between consecutive compute lines)")
gaps = []
for s_, g in df[df.service == "nova-compute"].sort_values(["ts", "line_no"]).groupby("split"):
    gg = g[["ts"]].copy()
    gg["gap_s"] = gg.ts.diff().dt.total_seconds()
    gg["gap_start"] = gg.ts - pd.to_timedelta(gg.gap_s, unit="s")
    gg["split"] = s_
    gaps.append(gg.dropna())
gaps = pd.concat(gaps)
normal_gap_max = gaps[gaps.split != "abnormal"].gap_s.max()
print("compute inter-line gap: normal p50 %.2f p99 %.2f p99.99 %.2f max %.2f s" % tuple(
    [gaps[gaps.split != "abnormal"].gap_s.quantile(q) for q in [.5, .99, .9999]] + [normal_gap_max]))
big = gaps[(gaps.split == "abnormal") & (gaps.gap_s > normal_gap_max)].copy()


def in_life(t):
    for (s_, iid), r_ in life.loc[["abnormal"]].iterrows():
        if pd.notna(r_.create_image) and pd.notna(r_.vm_started) and r_.create_image <= t <= r_.vm_started:
            return iid[:8] + (" (LABELED)" if r_.label else " (unlabeled)")
    return "none"


big["inside_image_phase_of"] = big.gap_start.map(in_life)
print("abnormal-split compute silences longer than the normal max (%.2f s):" % normal_gap_max)
print(big[["gap_start", "ts", "gap_s", "inside_image_phase_of"]].to_string(index=False))
print("nova-api lines logged during those silences:", [int(((df.split == "abnormal") & (df.service == "nova-api") &
      (df.ts > r_.gap_start) & (df.ts < r_.ts)).sum()) for _, r_ in big.iterrows()])

h("10e. Per-minute log-count vectors + IsolationForest (count-based detector)")
df["minute"] = df.ts.dt.floor("1min")
top_t = df.template_id.value_counts().index[:40]
cv = df[df.template_id.isin(top_t)].pivot_table(index=["split", "minute"], columns="template_id", values="line_no",
                                                 aggfunc="size", fill_value=0)
# keep only minutes with active VM workload (exclude normal2 post-incident idle period & partial edge minutes)
cv = cv[cv.sum(axis=1) > 100]
lab_minutes = set()
for (s_, iid), r_ in life[life.label].iterrows():
    lab_minutes |= set(pd.date_range(r_.claim.floor("1min"), r_.vm_stopped.floor("1min"), freq="1min"))
cv_tr = cv.loc[["normal1", "normal2"]]
cv_te = cv.loc[["abnormal"]]
y_m = np.array([m_ in lab_minutes for m_ in cv_te.index.get_level_values(1)])
iso_m = IsolationForest(n_estimators=300, random_state=0).fit(cv_tr)
s_m = -iso_m.score_samples(cv_te)
print("minutes: train %d, test %d (labeled-overlap minutes %d); IsolationForest AUC = %.3f" % (
    len(cv_tr), len(cv_te), y_m.sum(), roc_auc_score(y_m, s_m)))
tot = cv_te.sum(axis=1)
print("lines/min in labeled-overlap minutes: median %.0f vs others %.0f" % (tot[y_m].median(), tot[~y_m].median()))

h("10f. False-alarm check: thresholds learned on normal1, applied to normal2 (unseen normal data)")
for f_ in ["took_spawn_s", "ph_image_to_started"]:
    th = life.loc["normal1"][f_].max()
    n2v = life.loc["normal2"][f_].dropna()
    abv = life.loc["abnormal"][f_].dropna()
    labv = life[life.label][f_]
    print(f"{f_}: normal1 max {th:.2f}s -> normal2 false alarms {(n2v > th).sum()}/{len(n2v)}; "
          f"abnormal split flagged {(abv > th).sum()}/{len(abv)} (labeled caught {(labv > th).sum()}/4)")
g1 = gaps[gaps.split == "normal1"].gap_s.max()
print("compute-silence rule: normal1 max gap %.2f s -> normal2 gaps above: %d; abnormal gaps above: %d" % (
    g1, (gaps[gaps.split == "normal2"].gap_s > g1).sum(), (gaps[gaps.split == "abnormal"].gap_s > g1).sum()))

h("10g. API latency: normal vs abnormal tests and normal spikes")
from scipy.stats import ks_2samp
for e_ in ["GET /v2/<tenant>/servers/detail", "POST /v2/<tenant>/servers", "DELETE /v2/<tenant>/servers/<uuid>",
           "GET /v2/<tenant>/servers/<uuid>"]:
    a_ = api[(api.endpoint == e_) & (api.split == "abnormal")].resp_time_s
    n_ = api[(api.endpoint == e_) & (api.split != "abnormal")].resp_time_s
    ks = ks_2samp(a_, n_)
    print(f"{e_}: KS D={ks.statistic:.3f} p={ks.pvalue:.2g}; median abnormal {a_.median()*1000:.1f} ms vs normal {n_.median()*1000:.1f} ms")
dd = api[api.endpoint == "GET /v2/<tenant>/servers/detail"]
spk_thr = dd[dd.split != "abnormal"].resp_time_s.quantile(0.999)
spk = dd[dd.resp_time_s > spk_thr]
active_h = {"normal1": span.loc["normal1", "hours"], "normal2": (inc - span.loc["normal2", "start"]).total_seconds() / 3600,
            "abnormal": span.loc["abnormal", "hours"]}
print("servers/detail spikes (> normal p99.9 = %.3f s): %s" % (spk_thr, {s_: f"{(spk.split == s_).sum()} ({(spk.split == s_).sum()/active_h[s_]:.2f}/active h)" for s_ in SPLITS}))
pre = spk[(spk.split == "normal2") & (spk.ts >= inc - pd.Timedelta(minutes=30)) & (spk.ts < inc)]
rate = (spk.split == "normal2").sum() / active_h["normal2"]
print("normal2: spikes in the 30 min before the 06:25 incident = %d (expected at base rate %.2f)" % (len(pre), rate / 2))
spk_by_hour = spk[spk.split == "normal2"].groupby(spk.ts.dt.hour).size()
print("normal2 spikes by hour of day:", spk_by_hour.to_dict())
# Do spikes coincide with a VM being deleted / booting (metadata traffic)?
md = api[api.endpoint.str.contains("<metadata>")][["split", "ts"]]
dl_ = api[api.http_method == "DELETE"][["split", "ts"]]


def near(ts_, s_, other, sec=3):
    o = other[other.split == s_].ts
    return ((o > ts_ - pd.Timedelta(seconds=sec)) & (o < ts_ + pd.Timedelta(seconds=sec))).any()


spk_n = spk[spk.split != "abnormal"]
print("normal spikes with a metadata request within +-3 s: %d/%d; with a DELETE within +-3 s: %d/%d" % (
    sum(near(t_, s_, md) for t_, s_ in zip(spk_n.ts, spk_n.split)), len(spk_n),
    sum(near(t_, s_, dl_) for t_, s_ in zip(spk_n.ts, spk_n.split)), len(spk_n)))
rnd = dd[dd.split != "abnormal"].sample(500, random_state=0)
print("random servers/detail calls with a metadata request within +-3 s: %d/500; with a DELETE: %d/500" % (
    sum(near(t_, s_, md) for t_, s_ in zip(rnd.ts, rnd.split)), sum(near(t_, s_, dl_) for t_, s_ in zip(rnd.ts, rnd.split))))
print("servers/detail median latency by response size: len<=500 (no VM listed) %.1f ms, len>1500 (1 VM listed) %.1f ms" % (
    1000 * dd[dd.resp_len <= 500].resp_time_s.median(), 1000 * dd[dd.resp_len > 1500].resp_time_s.median()))

h("10h. WARNING/ERROR as EVENTS (multi-line tracebacks collapsed)")
ev = df[df.level.isin(["ERROR", "CRITICAL"])].copy()
ev["event_key"] = ev.split + "|" + ev.ts.astype(str) + "|" + ev.component
print("ERROR/CRITICAL lines: %d -> distinct (timestamp, component) events: %d" % (len(ev), ev.event_key.nunique()))
print(ev.groupby(["split", "component"]).event_key.nunique().to_string())
w_ = df[df.level == "WARNING"].set_index("ts")
print("WARNING lines per hour by split (median over hours with workload):",
      {s_: float(w_[w_.split == s_].resample("1h").size().median()) for s_ in SPLITS})

# ---------------------------------------------------------------- FIGURES
h("Figures")
# F1: volume per 5 min by service, per split
fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharey=False)
for ax, s in zip(axes, SPLITS):
    d = df[df.split == s].set_index("ts")
    for svc, col in [("nova-api", C_NORMAL), ("nova-compute", C_THIRD), ("nova-scheduler", C_INK2)]:
        v = d[d.service == svc].resample("5min").size()
        ax.plot(v.index, v.values, color=col, lw=1.6, label=svc)
    e = d[d.level.isin(["ERROR", "CRITICAL"])]
    for tt in e.index.floor("1min").unique():
        ax.axvline(tt, color=C_ANOM, lw=1, ls="--", alpha=.8)
    if s == "abnormal":
        for iid, r_ in life[life.label].iterrows():
            ax.axvspan(r_.claim, r_.vm_stopped, color=C_ANOM, alpha=.25)
    if s == "normal2":
        ax.annotate("06:25 identity 503 (CRITICAL)\n-> VM workload stops, API goes quiet", (inc, 120),
                    xytext=(-230, -20), textcoords="offset points", fontsize=8, color="#191919",
                    arrowprops=dict(arrowstyle="->", color=C_INK2))
    ax.set_title(f"{s}: log lines per 5 min" + (" (dashed orange = minute with ERROR/CRITICAL lines)" if len(e) else
                                                  " (orange bands = 4 labeled anomalous VM lifecycles; no ERRORs)"), loc="left")
    ax.set_ylabel("lines / 5 min")
axes[0].legend(loc="upper right", ncol=3, frameon=False)
fig.tight_layout()
fig.savefig(figdir / "os_volume_by_service.png", dpi=130)
plt.close(fig)

# F2: spawn time per instance over (relative) time, all splits + histogram
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
L2 = life.dropna(subset=["took_spawn_s"]).reset_index()
offset = 0
ticks = []
for s in SPLITS:
    d = L2[L2.split == s].sort_values("claim")
    x = offset + (d.claim - d.claim.min()).dt.total_seconds() / 3600
    a1.scatter(x[~d.label], d.took_spawn_s[~d.label], s=9, color=C_NORMAL, alpha=.55, lw=0,
               label="unlabeled VM" if s == "normal1" else None)
    a1.scatter(x[d.label], d.took_spawn_s[d.label], s=60, color=C_ANOM, edgecolor="white", lw=1.2,
               label="labeled anomalous VM" if s == "abnormal" else None, zorder=3)
    ticks.append((offset + (x.max() - offset) / 2, s))
    offset = x.max() + 1.0
    a1.axvline(offset - 0.5, color=C_GRID, lw=1)
a1.set_xticks([t_[0] for t_ in ticks], [t_[1] for t_ in ticks])
a1.set_ylabel("'Took X seconds to spawn' (s)")
a1.set_title("VM spawn time per instance, in creation order per split", loc="left")
a1.legend(frameon=False, loc="upper left")
bins = np.arange(8, 54, 1)
a2.hist(L2[~L2.label].took_spawn_s, bins=bins, color=C_NORMAL, alpha=.8, label="unlabeled (n=%d)" % (~L2.label).sum())
a2.hist(L2[L2.label].took_spawn_s, bins=bins, color=C_ANOM, label="labeled (n=%d)" % L2.label.sum())
a2.set_yscale("log")
a2.set_xlabel("spawn time (s)")
a2.set_ylabel("instances (log)")
a2.set_title("Distribution", loc="left")
a2.legend(frameon=False)
fig.tight_layout()
fig.savefig(figdir / "os_spawn_time_anomalies.png", dpi=130)
plt.close(fig)

# F3: API latency - per-endpoint box + per-minute p95 over time (abnormal + part of normal)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.2, 1.6]})
eps = ["GET /v2/<tenant>/servers/detail", "GET /v2/<tenant>/servers/<uuid>", "POST /v2/<tenant>/servers",
       "DELETE /v2/<tenant>/servers/<uuid>", "POST /v2/<tenant>/os-server-external-events",
       "GET /openstack/<metadata>"]
data, labels_, cols = [], [], []
for e_ in eps:
    for s, col in [("normal", C_NORMAL), ("abnormal", C_ANOM)]:
        m = (api.endpoint == e_) & ((api.split == "abnormal") if s == "abnormal" else (api.split != "abnormal"))
        data.append(api.loc[m, "resp_time_s"].values)
        labels_.append(e_.replace("/v2/<tenant>", "").replace("os-server-external-events", "ext-events") + f"\n[{s}]")
        cols.append(col)
bp = a1.boxplot(data, vert=False, showfliers=True, widths=.6, patch_artist=True,
                flierprops=dict(marker=".", markersize=3, alpha=.4))
for patch, col in zip(bp["boxes"], cols):
    patch.set_facecolor(col)
    patch.set_alpha(.6)
a1.set_yticks(range(1, len(labels_) + 1), labels_, fontsize=7)
a1.set_xscale("log")
a1.set_xlabel("response time (s, log)")
a1.set_title("nova-api response time by endpoint", loc="left")
pab = p.loc["abnormal"]
a2.plot(pab.index, pab.values, color=C_NORMAL, lw=1.4, label="per-minute p95, GET servers/detail")
for iid, r_ in life[life.label].iterrows():
    a2.axvspan(r_.claim, r_.vm_stopped, color=C_ANOM, alpha=.3)
a2.set_title("abnormal split: API latency over time (orange = labeled VM lifecycles)", loc="left")
a2.set_ylabel("p95 response time (s)")
a2.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(figdir / "os_api_latency.png", dpi=130)
plt.close(fig)

# F4: swimlane timeline anomalous vs normal instance
fig, axes = plt.subplots(2, 1, figsize=(12, 5.2), sharex=True)
lanes = {"nova-api": 2, "nova-compute": 1}
for ax, (split_, iid, ttl, col) in zip(axes, [("abnormal", ex, "LABELED anomalous VM " + ex[:8], C_ANOM),
                                             ("normal1", ref, "typical normal VM " + ref[:8], C_NORMAL)]):
    tr_ = trace(split_, iid)
    t0_ = tr_.ts.min()
    xs = (tr_.ts - t0_).dt.total_seconds()
    ys = tr_.service.map(lanes)
    ax.scatter(xs, ys, color=col, s=28, zorder=3)
    keyev = {"Creating image": "Creating image", "VM Started": "VM Started", "network-vif-plugged": "vif-plugged",
             "seconds to build": "build done", '"DELETE': "DELETE", '"POST /v2/54fadb412c4e40cdbaed9335e4c35a9e/servers HTTP': "POST /servers",
             "VM Stopped": "VM Stopped"}
    for k, lab_ in keyev.items():
        m = tr_.content.str.contains(k, regex=False)
        if m.any():
            x0 = xs[m].iloc[0]
            y0 = ys[m].iloc[0]
            ax.annotate(lab_, (x0, y0), xytext=(0, 9 if y0 == 2 else -14), textcoords="offset points",
                        fontsize=7.5, ha="center", color="#191919")
    ci = tr_[tr_.content.str.contains("Creating image", regex=False)].ts.iloc[0]
    vs = tr_[tr_.content.str.contains("VM Started", regex=False)].ts.iloc[0]
    ax.hlines(1, (ci - t0_).total_seconds(), (vs - t0_).total_seconds(), color=col, lw=4, alpha=.35)
    ax.set_yticks([1, 2], ["nova-compute", "nova-api"])
    ax.set_ylim(0.4, 2.6)
    ax.set_title(f"{ttl}: image->VM Started = {(vs-ci).total_seconds():.1f}s (thick bar)", loc="left")
axes[1].set_xlabel("seconds since first event of the VM")
fig.tight_layout()
fig.savefig(figdir / "os_instance_timeline.png", dpi=130)
plt.close(fig)

# F5: one root cause, symptoms across services (abnormal split)
fig, axes = plt.subplots(4, 1, figsize=(12, 9.6), sharex=True)
lab_ab = life.loc["abnormal"]
lab_ab = lab_ab[lab_ab.label]
pa = polls[polls.split == "abnormal"]
la = life.loc["abnormal"].dropna(subset=["took_spawn_s", "claim"])
ax = axes[0]
ax.scatter(la.claim[~la.label], la.took_spawn_s[~la.label], s=14, color=C_NORMAL, lw=0, label="unlabeled VM")
ax.scatter(la.claim[la.label], la.took_spawn_s[la.label], s=55, color=C_ANOM, edgecolor="white", lw=1, label="labeled VM", zorder=3)
ax.axhline(nrm.took_spawn_s.max(), color=C_INK2, ls="--", lw=1)
ax.text(la.claim.min(), nrm.took_spawn_s.max() + 1, "max in normal runs", fontsize=7.5, color=C_INK2)
ax.set_ylabel("spawn time (s)")
ax.set_title("nova-compute: 'Took X seconds to spawn' per VM (root-cause location)", loc="left")
ax.legend(frameon=False, loc="upper left", ncol=2)
ax = axes[1]
ga = gaps[gaps.split == "abnormal"]
ax.vlines(ga.ts, 0, ga.gap_s, color=C_THIRD, lw=1)
ax.axhline(normal_gap_max, color=C_INK2, ls="--", lw=1)
ax.text(ga.ts.min(), normal_gap_max + 1, "max gap in normal runs", fontsize=7.5, color=C_INK2)
ax.set_ylabel("silence (s)")
ax.set_title("nova-compute: seconds since the previous compute log line ('log silence')", loc="left")
ax = axes[2]
ax.scatter(pa.claim[~pa.label], pa.polls_post_to_build[~pa.label], s=14, color=C_NORMAL, lw=0)
ax.scatter(pa.claim[pa.label], pa.polls_post_to_build[pa.label], s=55, color=C_ANOM, edgecolor="white", lw=1, zorder=3)
ax.axhline(npoll.max(), color=C_INK2, ls="--", lw=1)
ax.set_ylabel("GET servers/detail calls")
ax.set_title("nova-api: client status polls between POST /servers and 'build done' (symptom in another service)", loc="left")
ax = axes[3]
ax.plot(pab.index, pab.values, color=C_NORMAL, lw=1.3)
ax.axhline(p.loc[["normal1", "normal2"]].quantile(0.99), color=C_INK2, ls="--", lw=1)
ax.set_ylabel("p95 latency (s)")
ax.set_title("nova-api: per-minute p95 response time of GET servers/detail (no symptom)", loc="left")
for ax in axes:
    for _, r_ in lab_ab.iterrows():
        ax.axvspan(r_.create_image, r_.vm_started, color=C_ANOM, alpha=.18, lw=0)
axes[-1].set_xlabel("abnormal split, 2017-05-14 (orange bands = 'Creating image' -> 'VM Started' of labeled VMs)")
fig.tight_layout()
fig.savefig(figdir / "os_cross_service_symptoms.png", dpi=130)
plt.close(fig)

# F6: the 06:25 identity incident in normal2
w0, w1 = inc - pd.Timedelta(minutes=60), inc + pd.Timedelta(minutes=60)
win_ = df[(df.split == "normal2") & (df.ts >= w0) & (df.ts <= w1)].set_index("ts")
fig, axes = plt.subplots(3, 1, figsize=(12, 7.6), sharex=True)
ax = axes[0]
for svc, col in [("nova-api", C_NORMAL), ("nova-compute", C_THIRD), ("nova-scheduler", C_INK2)]:
    v = win_[win_.service == svc].resample("1min").size()
    ax.plot(v.index, v.values, color=col, lw=1.6, label=svc)
ax.legend(frameon=False, ncol=3, loc="upper right")
ax.set_ylabel("lines / min")
ax.set_title("normal2, 2017-05-17: log volume per service around the 06:25 identity-service failure", loc="left")
ax = axes[1]
aw = api[(api.split == "normal2") & (api.ts >= w0) & (api.ts <= w1)]
ok = aw.http_status < 500
ax.scatter(aw.ts[ok], aw.resp_time_s[ok], s=5, color=C_NORMAL, alpha=.5, lw=0, label="2xx/4xx response")
ax.scatter(aw.ts[~ok], aw.resp_time_s[~ok], s=60, color=C_ANOM, marker="X", label="503 (CRITICAL: unable to validate token)", zorder=3)
ax.set_yscale("log")
ax.set_ylabel("response time (s, log)")
ax.legend(frameon=False, loc="upper left")
ax.set_title("nova-api: every request's response time", loc="left")
ax = axes[2]
fw = win_.dropna(subset=["host_used_vcpus"])
ax.step(fw.index, fw.host_used_vcpus, where="post", color=C_THIRD, lw=1.6)
ax.set_ylim(-0.2, 1.5)
ax.set_yticks([0, 1])
ax.set_ylabel("VMs allocated")
ax.set_title("nova-compute resource tracker: used_vcpus (VMs on host) - last VM is never deleted after the failure", loc="left")
for ax in axes:
    ax.axvline(inc, color=C_ANOM, ls="--", lw=1)
fig.tight_layout()
fig.savefig(figdir / "os_incident_0625.png", dpi=130)
plt.close(fig)
print("figures written to", figdir)
