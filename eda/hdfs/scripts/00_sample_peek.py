"""Quick look at the loghub HDFS 2k sample (structured CSV). Usage: python3 -P 00_sample_peek.py <HDFS_2k.log_structured.csv>"""
import sys
import pandas as pd

df = pd.read_csv(sys.argv[1], dtype=str)
print(df.shape)
print(df[["Level"]].value_counts())
print(df[["Component"]].value_counts())
print(df[["EventId", "EventTemplate"]].value_counts())
print("time range", df.Date.min(), df.Time.min(), df.Date.max(), df.Time.max())
print("pids", df.Pid.nunique())
blk = df.Content.str.extract(r"(blk_-?\d+)")[0]
print("lines with blk", blk.notna().sum(), "distinct blocks", blk.nunique())
print(df[df.Level != "INFO"].head(10).to_string())
