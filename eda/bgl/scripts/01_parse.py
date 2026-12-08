"""Parse the raw BGL log once into a structured parquet file.

Usage (run from /home/sinha/code/bosch/eda/bgl/):
    python3 -P scripts/01_parse.py <BGL.log> <BGL_templates.csv> <out.parquet> <out_dir>

Raw line layout (space separated):
    label unix_ts date node full_timestamp node_repeat type component level content...
A few hundred lines are irregular (node = '-', missing / garbled node_repeat), so we
parse with a regex anchored on the "<type> <component> <level>" triple instead of
naive splitting.

Templates: loghub's BGL_templates.csv (377 templates with <*> wildcards) is turned into
regexes. To avoid running 377 regexes on every unique message we first mask numbers/hex
(our own simple "masked key"), match a few representatives per masked key, and only
fall back to matching every raw message in a key-group when representatives disagree.
When several templates match, the most specific (most literal characters) wins.
"""
import re
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

raw_path, tmpl_path, out_parquet, out_dir = sys.argv[1:5]
t0 = time.time()

COMPONENTS = "KERNEL|APP|MMCS|DISCOVERY|HARDWARE|MONITOR|LINKCARD|CMCS|BGLMASTER|SERV_NET"
LEVELS = "INFO|FATAL|ERROR|WARNING|SEVERE|FAILURE"
LINE_RE = re.compile(
    r"^(\S+) (\d+) (\d{4}\.\d{2}\.\d{2}) (\S+) "
    r"(\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+) "
    r"(?:(.*?) )?(RAS|NULL) (" + COMPONENTS + r") (" + LEVELS + r")(?: (.*))?$"
)

rows = []
bad = []
with open(raw_path, "r", encoding="latin-1") as fh:
    for i, line in enumerate(fh, 1):
        line = line.rstrip("\n")
        m = LINE_RE.match(line)
        if m is None:
            bad.append((i, line[:200]))
            continue
        label, ts, _date, node, ftime, node_rep, typ, comp, lvl, content = m.groups()
        rows.append((i, label, int(ts), node, ftime, node_rep or "", typ, comp, lvl,
                     (content or "").strip()))
print(f"parsed {len(rows):,} lines, {len(bad):,} unparsable, {time.time()-t0:.1f}s")
for b in bad[:10]:
    print("  BAD", b)

df = pd.DataFrame(rows, columns=["line_id", "label", "ts_unix", "node", "time_str",
                                 "node_repeat", "type", "component", "level", "content"])
del rows
df["line_id"] = df["line_id"].astype("int32")
df["time"] = pd.to_datetime(df["time_str"], format="%Y-%m-%d-%H.%M.%S.%f")
df["node_repeat_ok"] = df["node_repeat"] == df["node"]
df = df.drop(columns=["time_str", "node_repeat"])
df["is_alert"] = df["label"] != "-"

# ---- node hierarchy -----------------------------------------------------------
node = df["node"]
hier = node.str.extract(r"^(R\d\d)(?:-(M\d))?(?:-([NLS][0-9A-Fa-f]?))?(?:-([CI]):(J\d\d)-(U\d\d))?")
df["rack"] = hier[0]
df["midplane"] = np.where(hier[1].notna(), hier[0] + "-" + hier[1], None)
df["nodecard"] = np.where(hier[2].notna() & hier[2].str.startswith("N", na=False),
                          hier[0] + "-" + hier[1] + "-" + hier[2], None)
kind = np.select(
    [hier[3] == "C", hier[3] == "I",
     hier[2].str.startswith("N", na=False) & hier[3].isna(),
     hier[2].str.startswith("L", na=False),
     hier[2].str.startswith("S", na=False),
     hier[1].notna() & hier[2].isna(),
     hier[0].notna() & hier[1].isna(),
     node == "NULL", node == "UNKNOWN_LOCATION"],
    ["compute_node", "io_node", "node_card", "link_card", "service_card", "midplane",
     "rack", "NULL", "UNKNOWN_LOCATION"], default="other")
df["node_kind"] = kind
print("node kinds:\n", df["node_kind"].value_counts())

# ---- template assignment ------------------------------------------------------
tm = pd.read_csv(tmpl_path)
# a few extra templates (X*) for frequent messages loghub's list does not cover
# (loghub's own parse swallowed "Kill" into the level field, and has no "after X_MESSAGE"
# variant of the CioStream error; 34k lines have an empty message body).
extra = pd.DataFrame({
    "EventId": ["X1", "X2", "X3"],
    "EventTemplate": [
        "ciod: Error reading message prefix after <*> on CioStream socket to <*> Link has been severed",
        "Kill job <*> timed out. Block freed.",
        "<EMPTY MESSAGE>",
    ]})
tm = pd.concat([tm, extra], ignore_index=True)
tmpl_ids = tm["EventId"].tolist()
tmpl_txt = [t.strip() for t in tm["EventTemplate"].tolist()]
tmpl_re = []
tmpl_spec = []
for t in tmpl_txt:
    parts = t.split("<*>")
    pat = "^" + "(.*?)".join(re.escape(p) for p in parts) + "$"
    tmpl_re.append(re.compile(pat, re.S))
    tmpl_spec.append(len(t.replace("<*>", "").replace(" ", "")))
tmpl_re[tmpl_ids.index("X3")] = re.compile(r"^$")  # empty message body
# prefilter: longest literal chunk of each template must be a substring
tmpl_lit = [max(t.split("<*>"), key=len).strip() for t in tmpl_txt]
tmpl_lit[tmpl_ids.index("X3")] = ""


def match_template(s):
    best, best_spec = None, -1
    for k in range(len(tmpl_re)):
        if tmpl_lit[k] and tmpl_lit[k] not in s:
            continue
        if tmpl_re[k].match(s) and tmpl_spec[k] > best_spec:
            best, best_spec = k, tmpl_spec[k]
    return best


MASK_RE = [
    (re.compile(r"R\d\d-M\d-[A-Z0-9:\-]+"), "<LOC>"),
    (re.compile(r"0x[0-9a-fA-F]+"), "<HEX>"),
    (re.compile(r"\b[0-9a-fA-F]{8,}\b"), "<HEX>"),
    (re.compile(r"\d+"), "<NUM>"),
]


def mask(s):
    for rx, rep in MASK_RE:
        s = rx.sub(rep, s)
    return s


codes, uniq = pd.factorize(df["content"], sort=False)
print(f"unique raw messages: {len(uniq):,}")
uniq = pd.Series(uniq)
masked = uniq.map(mask)
mcodes, muniq = pd.factorize(masked)
print(f"unique masked keys: {len(muniq):,}")

assign = np.full(len(uniq), -1, dtype=np.int32)
grp = pd.Series(np.arange(len(uniq))).groupby(mcodes)
n_full = 0
for g, idx in grp:
    idx = idx.to_numpy()
    sample = idx[:5] if len(idx) <= 5 else np.concatenate([idx[:3], idx[-2:]])
    res = [match_template(uniq.iat[j]) for j in sample]
    if len(set(res)) == 1:
        assign[idx] = -1 if res[0] is None else res[0]
    else:
        n_full += 1
        for j in idx:
            r = match_template(uniq.iat[j])
            assign[j] = -1 if r is None else r
print(f"masked groups needing full matching: {n_full}")

line_t = assign[codes]
tid = np.array(tmpl_ids + ["E_UNMATCHED"], dtype=object)
df["template_id"] = pd.Categorical(tid[np.where(line_t < 0, len(tmpl_ids), line_t)])
df["mask_key"] = pd.Categorical.from_codes(mcodes[codes], categories=pd.Index(muniq))
unm = (line_t < 0).sum()
print(f"lines with no loghub template: {unm:,} ({unm/len(df):.3%})")
print("top unmatched masked keys:")
print(df.loc[line_t < 0, "mask_key"].value_counts().head(15).to_string())

# ---- final types & save -------------------------------------------------------
for c in ["label", "node", "type", "component", "level", "rack", "midplane",
          "nodecard", "node_kind"]:
    df[c] = df[c].astype("category")
df["content"] = df["content"].astype("string[pyarrow]")
df = df[["line_id", "label", "is_alert", "ts_unix", "time", "node", "node_repeat_ok",
         "rack", "midplane", "nodecard", "node_kind", "type", "component", "level",
         "content", "template_id", "mask_key"]]
df.to_parquet(out_parquet, index=False, compression="zstd")
tm.assign(EventTemplate=tmpl_txt).to_csv(f"{out_dir}/templates_used.csv", index=False)
pd.DataFrame(bad, columns=["line_no", "text"]).to_csv(f"{out_dir}/unparsable_lines.csv", index=False)
print(df.dtypes)
print(f"saved {out_parquet} rows={len(df):,} in {time.time()-t0:.1f}s")
