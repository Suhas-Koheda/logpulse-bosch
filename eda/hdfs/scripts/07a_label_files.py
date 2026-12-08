"""Q5: where are anomaly type labels? Inspect preprocessed label files and HDFS.npz headers (no unpickling).
Usage: python3 -P scripts/07a_label_files.py <preprocessed_dir>"""
import sys, os, zipfile
import numpy as np
import pandas as pd
d = sys.argv[1]
tr = pd.read_csv(os.path.join(d, "Event_traces.csv"), usecols=["BlockId", "Label", "Type"])
om = pd.read_csv(os.path.join(d, "Event_occurrence_matrix.csv"), usecols=["BlockId", "Label", "Type"])
lab = pd.read_csv(os.path.join(d, "anomaly_label.csv"))
print("anomaly_label.csv columns:", list(lab.columns))
for name, df in [("Event_traces.csv", tr), ("Event_occurrence_matrix.csv", om)]:
    print(f"\n{name}: Type dtype={df.Type.dtype}; Label values={df.Label.value_counts().to_dict()}")
    print("  Type non-null by Label:", df.groupby("Label").Type.apply(lambda s: int(s.notna().sum())).to_dict())
    vc = df.Type.dropna().astype(int).value_counts().sort_index()
    print(f"  distinct codes: {vc.size}; codes: {vc.index.tolist()}")
    print("  counts:", vc.to_dict())
m = tr.merge(om, on="BlockId", suffixes=("_tr", "_om"))
print("\nType identical in both files:", bool(((m.Type_tr == m.Type_om) | (m.Type_tr.isna() & m.Type_om.isna())).all()))
z = zipfile.ZipFile(os.path.join(d, "HDFS.npz"))
for n in z.namelist():
    with z.open(n) as f:
        ver = np.lib.format.read_magic(f)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0)(f)
        print(f"HDFS.npz member {n}: shape={shape} dtype={dtype}")
