"""Precursor / early-warning analysis.

Usage: python3 -P scripts/04_precursors.py <BGL.parquet> <out_dir>
Needs <out_dir>/incidents_cat30.csv and episodes30.csv from 03_incidents.py.

Three views:
 A) System-wide early warning on a 5-minute grid: at every "quiet" 5-min bin (no alert in the
    last hour) ask: did precursor family F appear in the last W hours, and does an alert start
    within the next hour?  -> P(alert next 1h | F seen) vs base rate, recall.
 B) Episode-centred: for "fresh" episodes (no alert in previous 6h) how often does F appear in
    [-W, -5min) before the start, vs random alert-free reference times.
 C) Node-local: for single-node incidents, are there precursor lines on the SAME node /
    node card / midplane in the 6h before (excluding the last minute), vs random node-times.
Also prints concrete examples (timestamps + raw lines) for the FINDINGS write-up.
"""
import sys

import numpy as np
import pandas as pd

pq, out = sys.argv[1:3]
rng = np.random.default_rng(0)
cols = ["ts_unix", "time", "label", "is_alert", "node", "nodecard", "midplane", "component",
        "level", "template_id", "content"]
df = pd.read_parquet(pq, columns=cols)
df["template_id"] = df["template_id"].astype(str)
lines = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 140)
pd.set_option("display.max_rows", 200)

FAM = {
    "CE_sym(DDR correctable symbol)": ["E38"],
    "DDR_errors_corrected": ["E4", "E5", "E354", "E355"],
    "DDR_threshold/bit-steering": ["E3", "E104", "E105", "E106", "E112", "E113", "E114", "E115", "E143"],
    "cache_parity_corrected": ["E189", "E97"],
    "L3_EDRAM_corrected": ["E10", "E11"],
    "torus/tree_link_corrected": ["E16", "E17", "E18", "E19", "E20", "E21", "E23", "E24", "E92", "E93", "E153"],
    "SRAM_corrected_threshold": ["E151", "E152"],
    "alignment_exceptions(app)": ["E6", "E9", "E195"],
    "core_dumps(app crash)": ["E168", "E69"],
    "ciod_job_load_errors": ["E54", "E56", "E57", "E58", "E59", "E60", "E73", "E74", "E41", "E61",
                             "E43", "E45", "E46", "E47", "E52", "E76", "E80"],
    "MMCS_idoproxy_errors": ["E180", "E181", "E182", "E183", "E177"],
}
na = ~df["is_alert"]
fam = pd.Series(pd.NA, index=df.index, dtype="object")
for f, ids in FAM.items():
    fam[na & df["template_id"].isin(ids)] = f
fam[na & fam.isna() & (df["component"] == "DISCOVERY")] = "DISCOVERY(any level)"
fam[na & fam.isna() & (df["component"] == "HARDWARE")] = "HARDWARE(service actions)"
fam[na & fam.isna() & (df["component"] == "MONITOR")] = "MONITOR(env. monitor)"
fam[na & fam.isna() & (df["level"] == "FATAL")] = "other_nonalert_FATAL(reg dumps)"
df["fam"] = fam
p("precursor-family line counts (non-alert lines only):")
p(df["fam"].value_counts().to_string())
FAMS = list(df["fam"].value_counts().index) + ["ANY_nonalert_line", "nonalert_WARN/ERR/SEV"]

# ---------------- A) 5-minute grid early warning --------------------------------------
B = 300
t0 = int(df["ts_unix"].min())
b = ((df["ts_unix"] - t0) // B).to_numpy()
nb = int(b.max()) + 1
alert_bin = np.bincount(b[df["is_alert"].to_numpy()], minlength=nb)
cnt = {}
for f in FAMS[:-2]:
    cnt[f] = np.bincount(b[(df["fam"] == f).to_numpy()], minlength=nb)
cnt["ANY_nonalert_line"] = np.bincount(b[na.to_numpy()], minlength=nb)
cnt["nonalert_WARN/ERR/SEV"] = np.bincount(
    b[(na & df["level"].isin(["WARNING", "ERROR", "SEVERE"])).to_numpy()], minlength=nb)


def past_sum(x, k):
    """sum over bins [i-k+1, i] (inclusive)"""
    c = np.r_[0, np.cumsum(x)]
    i = np.arange(len(x))
    return c[i + 1] - c[np.maximum(i + 1 - k, 0)]


def future_sum(x, k):
    """sum over bins [i+1, i+k]"""
    c = np.r_[np.cumsum(x), np.full(k, np.cumsum(x)[-1])]
    i = np.arange(len(x))
    return c[i + k] - c[i]


H = 12  # next hour
quiet = past_sum(alert_bin, 12) == 0          # no alert in last hour (incl. current bin)
y = future_sum(alert_bin, H) > 0
anch = quiet
p(f"\n=== A) EARLY WARNING on 5-min grid (anchors = quiet bins, no alert in last 1h) ===")
p(f"anchors {anch.sum():,} ; base rate P(alert in next 1h) = {y[anch].mean():.3%}")
rows = []
for W, k in [("1h", 12), ("6h", 72)]:
    for f in FAMS:
        x = past_sum(cnt[f], k) > 0
        xa, ya = x[anch], y[anch]
        if xa.sum() == 0:
            continue
        prec = ya[xa].mean()
        rows.append({"window": W, "family": f, "anchors_flagged": int(xa.sum()),
                     "flag_rate": xa.mean(), "P(alert|flag)": prec,
                     "P(alert|no flag)": ya[~xa].mean() if (~xa).sum() else np.nan,
                     "lift": prec / ya.mean(), "recall": xa[ya].mean()})
A = pd.DataFrame(rows)
fmt = A.copy()
for c in ["flag_rate", "P(alert|flag)", "P(alert|no flag)", "recall"]:
    fmt[c] = fmt[c].map("{:.1%}".format)
fmt["lift"] = fmt["lift"].map("{:.2f}".format)
p(fmt.sort_values(["window", "lift"], ascending=[True, False]).to_string(index=False))
A.to_csv(f"{out}/precursor_grid.csv", index=False)

# ---------------- B) episode-centred --------------------------------------------------
ep = pd.read_csv(f"{out}/episodes30.csv")
ep = ep.sort_values("start_ts").reset_index(drop=True)
prev_end = ep["end_ts"].shift(1)
ep["fresh6h"] = (ep["start_ts"] - prev_end).fillna(1e9) > 6 * 3600
fresh = ep[ep["fresh6h"]]
p(f"\n=== B) EPISODE-CENTRED: {len(ep)} episodes, {len(fresh)} 'fresh' (no alert in previous 6h) ===")
sb = ((fresh["start_ts"] - t0) // B).to_numpy().astype(int)
# random reference bins: no alert within +-6h
pa = past_sum(alert_bin, 72)
fa = future_sum(alert_bin, 72)
okref = np.where((pa == 0) & (fa == 0))[0]
okref = okref[okref > 72]
ref = rng.choice(okref, size=min(5000, len(okref)), replace=False)
p(f"reference bins (no alert within +-6h): {len(okref):,} available, {len(ref)} sampled")
rows = []
for W, k in [("1h", 12), ("6h", 72)]:
    for f in FAMS:
        # window [-W, -5min): bins s-k .. s-2  (excludes the bin of the start and the one before)
        ps = past_sum(cnt[f], k - 1)
        pre = ps[np.clip(sb - 2, 0, None)] > 0
        rf = ps[ref - 2] > 0
        rows.append({"window": W, "family": f, "fresh_eps_with_F": pre.mean(),
                     "ref_with_F": rf.mean(),
                     "lift": pre.mean() / rf.mean() if rf.mean() > 0 else np.inf})
Bt = pd.DataFrame(rows)
fmt = Bt.copy()
for c in ["fresh_eps_with_F", "ref_with_F"]:
    fmt[c] = fmt[c].map("{:.1%}".format)
fmt["lift"] = fmt["lift"].map("{:.2f}".format)
p(fmt.sort_values(["window", "family"]).to_string(index=False))
# volume ratio: mean lines/hour in the 6h before fresh episodes vs reference
tot = cnt["ANY_nonalert_line"]
ps6 = past_sum(tot, 71)
p(f"median non-alert lines in [-6h,-5m) before fresh episodes: {np.median(ps6[np.clip(sb-2,0,None)]):.0f}"
  f" ; at reference times: {np.median(ps6[ref-2]):.0f}")
p(f"share with ZERO log lines in [-6h,-5m): fresh episodes {np.mean(ps6[np.clip(sb-2,0,None)]==0):.1%} ;"
  f" reference {np.mean(ps6[ref-2]==0):.1%}")

# ---------------- C) node-local precursors --------------------------------------------
inc = pd.read_csv(f"{out}/incidents_cat30.csv")
loc = inc[(inc["nodes"] == 1) & inc["first_node"].str.contains(":J", na=False)].copy()
p(f"\n=== C) NODE-LOCAL: {len(loc)} single-node incidents (per-category, 30-min grouping) ===")
p("by category: " + loc["category"].value_counts().to_dict().__str__())
pre_df = df[df["fam"].notna()][["ts_unix", "node", "nodecard", "midplane", "fam", "time", "content"]]
alert_df = df[df["is_alert"]][["ts_unix", "node"]]


def index_by(key):
    d = {}
    for k, g in pre_df.groupby(key, observed=True):
        d[k] = (g["ts_unix"].to_numpy(), g["fam"].to_numpy(), g.index.to_numpy())
    return d


idx = {k: index_by(k) for k in ["node", "nodecard", "midplane"]}
al_by_node = {k: g["ts_unix"].to_numpy() for k, g in alert_df.groupby("node", observed=True)}


def scope_of(node, level):
    if level == "node":
        return node
    parts = node.split("-")
    return "-".join(parts[:3]) if level == "nodecard" else "-".join(parts[:2])


def fams_before(level, node, t, w=6 * 3600, margin=60):
    key = scope_of(node, level)
    if key not in idx[level]:
        return set(), 0, None
    ts, fm, ix = idx[level][key]
    lo, hi = np.searchsorted(ts, t - w), np.searchsorted(ts, t - margin)
    if hi <= lo:
        return set(), 0, None
    return set(fm[lo:hi]), hi - lo, ix[lo:hi]


# only "fresh" node incidents: no alert of any category on the same node in the prior 6h / 24h
def node_quiet(nd, t, w):
    a = al_by_node.get(nd, np.array([]))
    return not np.any((a >= t - w) & (a < t))


loc["fresh6h"] = [node_quiet(r.first_node, r.start_ts, 6 * 3600) for r in loc.itertuples()]
loc["fresh24h"] = [node_quiet(r.first_node, r.start_ts, 24 * 3600) for r in loc.itertuples()]
p(f"fresh single-node incidents (no alert on that node in prior 6h): {loc.fresh6h.sum()} ; prior 24h: {loc.fresh24h.sum()}")
locf = loc[loc.fresh6h]
# leakage check on ALL single-node incidents (not only fresh): crash-dump lines logged just before the alert line
_all = [fams_before("node", r.first_node, r.start_ts, w=24 * 3600, margin=1) for r in loc.itertuples()]
_lead = np.array([(r.start_ts - df.loc[x[2][0], "ts_unix"]) / 60 for r, x in zip(loc.itertuples(), _all) if x[1]])
p(f"ALL {len(loc)} single-node incidents (incl. repeats): with >=1 precursor-family line on same node in prior 24h: "
  f"{len(_lead)} ; median lead {np.median(_lead):.1f} min ; share with lead < 1 min: {np.mean(_lead < 1):.0%}")

# baseline: same nodes, random times with no alert on that node within +-6h
tmin, tmax = df["ts_unix"].min() + 6 * 3600, df["ts_unix"].max()
base = []
nodes = locf["first_node"].to_numpy()
while len(base) < 4000:
    nd = nodes[rng.integers(len(nodes))]
    t = int(rng.integers(tmin, tmax))
    a = al_by_node.get(nd, np.array([]))
    if len(a) and np.any(np.abs(a - t) < 6 * 3600):
        continue
    base.append((nd, t))
rows = []
for level in ["node", "nodecard", "midplane"]:
    inc_f = [fams_before(level, r.first_node, r.start_ts)[0] for r in locf.itertuples()]
    bas_f = [fams_before(level, nd, t)[0] for nd, t in base]
    allf = sorted(set().union(*inc_f, *bas_f))
    rows.append({"scope": level, "family": "ANY precursor family",
                 "incidents_with_F": np.mean([len(s) > 0 for s in inc_f]),
                 "baseline_with_F": np.mean([len(s) > 0 for s in bas_f])})
    nodump = "other_nonalert_FATAL(reg dumps)"
    rows.append({"scope": level, "family": "ANY family except reg-dumps",
                 "incidents_with_F": np.mean([len(s - {nodump}) > 0 for s in inc_f]),
                 "baseline_with_F": np.mean([len(s - {nodump}) > 0 for s in bas_f])})
    for f in allf:
        rows.append({"scope": level, "family": f,
                     "incidents_with_F": np.mean([f in s for s in inc_f]),
                     "baseline_with_F": np.mean([f in s for s in bas_f])})
C = pd.DataFrame(rows)
C["lift"] = C["incidents_with_F"] / C["baseline_with_F"].replace(0, np.nan)
C.to_csv(f"{out}/precursor_nodelocal.csv", index=False)
fmt = C.copy()
for c in ["incidents_with_F", "baseline_with_F"]:
    fmt[c] = fmt[c].map("{:.1%}".format)
fmt["lift"] = fmt["lift"].map("{:.1f}".format)
p(f"{len(locf)} fresh single-node incidents; window [-6h, -1min) before start; baseline = same nodes at 4000 random alert-free times")
p(fmt.to_string(index=False))

p("\nper-category share of FRESH single-node incidents with ANY precursor on same node / nodecard / midplane in [-6h,-1min):")
cc = []
for c, g in locf.groupby("category"):
    r = {"category": c, "n": len(g)}
    for level in ["node", "nodecard", "midplane"]:
        r[level] = np.mean([fams_before(level, x.first_node, x.start_ts)[1] > 0 for x in g.itertuples()])
    cc.append(r)
cc = pd.DataFrame(cc).sort_values("n", ascending=False)
p(cc.head(12).to_string(index=False, float_format=lambda v: f"{v:.0%}"))

# lead-time distribution (node scope, 24h lookback, fresh24h incidents only)
leads = []
loc24 = loc[loc.fresh24h]
for r in loc24.itertuples():
    s, n, ix = fams_before("node", r.first_node, r.start_ts, w=24 * 3600, margin=1)
    if n:
        first_t = df.loc[ix[0], "ts_unix"]
        lastnd = df.loc[ix[-1], "ts_unix"]
        leads.append({"category": r.category, "node": r.first_node, "start": r.start,
                      "start_ts": r.start_ts, "lead_min": (r.start_ts - first_t) / 60,
                      "last_gap_min": (r.start_ts - lastnd) / 60,
                      "n_pre": n, "fams": ",".join(sorted(s))})
leads = pd.DataFrame(leads)
p(f"\nFRESH(24h) single-node incidents: {len(loc24)}; with >=1 precursor line on SAME node in prior 24h: {len(leads)}")
if len(leads):
    p(f"  of which first precursor >=10 min before: {(leads.lead_min >= 10).sum()} ; >=60 min: {(leads.lead_min >= 60).sum()}")
    p("lead time (minutes from FIRST precursor line to incident) describe:\n" +
      leads["lead_min"].describe(percentiles=[.1, .25, .5, .75, .9]).to_string())
    p("leads by category (median minutes, count):\n" +
      leads.groupby("category")["lead_min"].agg(["median", "count"]).sort_values("count", ascending=False).head(10).to_string())
    p("most common precursor family sets:\n" + leads["fams"].value_counts().head(12).to_string())
    leads.to_csv(f"{out}/nodelocal_leads.csv", index=False)

# ---------------- examples --------------------------------------------------------------
p("\n=== EXAMPLES: fresh single-node incidents preceded by precursors on the same node (lead >= 30 min) ===")
ex = leads[leads["lead_min"] >= 30].copy()
ex["mem"] = ex["fams"].str.contains("CE_sym|DDR|L3_EDRAM|cache_parity")
ex = ex.sort_values(["mem", "n_pre"], ascending=[False, False])
seen_fams, k = set(), 0
for r in ex.itertuples():
    key = (r.category, r.fams)
    if key in seen_fams:
        continue
    seen_fams.add(key)
    k += 1
    p(f"\n--- {r.category} on {r.node} at {r.start}; {r.n_pre} precursor lines on that node in prior 24h, first {r.lead_min:.0f} min before; families: {r.fams}")
    h = df[(df.node == r.node) & (df.ts_unix >= r.start_ts - 24 * 3600) & (df.ts_unix <= r.start_ts + 5)]
    show = pd.concat([h.head(4), h[h.ts_unix < r.start_ts].tail(3), h[h.ts_unix >= r.start_ts].head(2)]).drop_duplicates()
    for z in show.itertuples():
        p(f"   {z.time}  {z.label:9s} {z.level:7s} {z.content[:110]}")
    if k >= 10:
        break

open(f"{out}/04_precursors.txt", "w").write("\n".join(lines))
