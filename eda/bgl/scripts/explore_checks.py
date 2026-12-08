"""Ad-hoc checks used while writing FINDINGS (label consistency, examples).
Usage: python3 -P scripts/explore_checks.py <BGL.parquet>"""
import sys
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120); pd.set_option("display.max_rows", 300)
df = pd.read_parquet(sys.argv[1], columns=["time", "label", "is_alert", "node", "level", "component", "template_id", "content", "mask_key"])
for t in ["E204", "E302", "E98", "E235", "E8"]:
    s = df[df.template_id == t]
    print(t, s.groupby(["is_alert", "mask_key"], observed=True).size().sort_values(ascending=False).head(6).to_string(), "\n")
# KERNMC alert lines: content
print(df[df.label == "KERNMC"]["mask_key"].value_counts().head(8).to_string())
# non-alert lines that share mask_key with alert lines
mk = df.groupby("mask_key", observed=True)["is_alert"].agg(["mean", "size"])
mixed = mk[(mk["mean"] > 0) & (mk["mean"] < 1)].sort_values("size", ascending=False)
print("\nmixed masked keys:", len(mixed)); print(mixed.head(10).to_string())

# --- monthly drift of alert incidents per category (uses out/incidents_cat30.csv) ---
inc = pd.read_csv("out/incidents_cat30.csv", parse_dates=["start"])
inc["month"] = inc.start.dt.to_period("M")
top = inc.category.value_counts().head(10).index
print("\nincidents per month x category:\n", pd.crosstab(inc.month, inc.category.where(inc.category.isin(top), "other")).to_string())
lab = df[df.is_alert]
print("\nalert lines per month:\n", lab.groupby(lab.time.dt.to_period("M")).size().to_string())
print("\nnode '-' lines:", (df.node == "-").sum(), df[df.node == "-"].template_id.value_counts().head(3).to_dict())
