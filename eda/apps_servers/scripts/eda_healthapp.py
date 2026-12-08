"""EDA for HealthApp (Huawei Health step counter app on one Android phone).

usage: python3 -P scripts/eda_healthapp.py <processed_dir> <figures_dir>
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from common import PALETTE, GRAY, INK2, STATUS  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 140)


def hdr(t):
    print("\n" + "=" * 8 + " " + t)


FAIL_PATTERNS = {
    "sync_failed (no cloud version)": r"sendSyncFailedBroadcast",
    "saveOneDetailData fail": r"saveOneDetailData fail",
    "bulkSave ERR_DATA_INSERT": r"ERR_DATA_INSERT",
    "uploadStaticsToDB failed": r"uploadStaticsToDB failed",
    "timeStamp back (clock went backwards)": r"timeStamp back",
    "FAILED_SCREEN_OFF block report": r"FAILED_SCREEN_OFF",
}


def main():
    proc, figdir = sys.argv[1], sys.argv[2]
    df = pd.read_parquet(os.path.join(proc, "HealthApp.parquet")).sort_values("line_no").reset_index(drop=True)

    hdr("scale & span")
    print("lines", len(df), "first", df.ts.min(), "last", df.ts.max(), "span", df.ts.max() - df.ts.min())
    back = df.ts.diff() < pd.Timedelta(0)
    print("ts going backwards:", back.sum(), "| max backwards jump", (-df.ts.diff()[back]).max())
    print(df.loc[back, ["line_no", "ts", "component", "content"]].head(8).to_string())
    print("pid values:", df.pid.unique()[:5], "| components:", df.component.nunique(), "| modules:", df.module.value_counts().to_dict())
    print("NUL-prefixed lines:", df.loc[df.nul_prefix, ["line_no", "ts", "content"]].to_string())
    daily = df.set_index("ts").resample("D").size()
    print("lines/day:\n", daily.to_string())
    hourly = df.set_index("ts").resample("h").size()
    print("hourly lines: median", hourly.median(), "p95", hourly.quantile(.95), "max", hourly.max(), "at", hourly.idxmax(),
          "| zero hours", (hourly == 0).sum(), "of", len(hourly))
    print("hour-of-day profile:", df.groupby(df.ts.dt.hour).size().to_dict())
    s = df.ts.sort_values()
    g = s.diff()
    print("silences > 30 min:")
    for i, v in g[g > pd.Timedelta(minutes=30)].items():
        print("   ", s.loc[i] - v, "->", s.loc[i], v)

    hdr("components")
    print(df.component.value_counts().head(20).to_string())

    hdr("templates")
    vc = df.template.value_counts()
    cum = vc.cumsum() / vc.sum()
    print("regex-masked templates:", len(vc), "| seen once:", (vc == 1).sum(),
          "| top-10 cover %.1f%%, top-20 %.1f%%" % (100 * cum.iloc[9], 100 * cum.iloc[19]))
    print(vc.head(20).to_string())

    hdr("reboots / app restarts")
    boot = df[df.content.str.contains("BOOT_COMPLETED")]
    for _, r in boot.iterrows():
        prev = df[df.line_no < r.line_no].tail(1)
        gap = r.ts - prev.ts.iloc[0] if len(prev) else None
        print(f"   BOOT_COMPLETED {r.ts}  | previous line {prev.ts.iloc[0] if len(prev) else None} (silence {gap})"
              f" | prev msg: {prev.content.iloc[0][:70] if len(prev) else ''}")
    sd = df[df.content.str.contains("setDeviceShutDownValue|getFirstStartDaemonFromUI|onCreate", regex=True)]
    print("shutdown/start markers:", sd.template.value_counts().to_dict())

    hdr("failure-like messages")
    for name, pat in FAIL_PATTERNS.items():
        m = df.content.str.contains(pat, regex=True)
        d = df[m]
        print(f"   {name:40s} n={m.sum():5d}  days={d.ts.dt.date.nunique()}  first={d.ts.min()}  example: {d.content.iloc[0][:110]}")
    df["fail"] = None
    for name, pat in FAIL_PATTERNS.items():
        df.loc[df.content.str.contains(pat, regex=True), "fail"] = name
    # cascade: do the DB failures happen in the same second as each other?
    f = df.dropna(subset=["fail"])
    sec = f.groupby(f.ts.dt.floor("s")).fail.apply(lambda x: tuple(sorted(set(x))))
    print("failure co-occurrence within the same second (top combos):")
    print(sec.value_counts().head(8).to_string())
    # what immediately precedes an ERR_DATA_INSERT
    idx = df.index[df.content.str.contains("ERR_DATA_INSERT")]
    prev = pd.Series([df.loc[max(i - k, 0), "template"] for i in idx for k in (1, 2, 3)])
    print("templates in the 3 lines before ERR_DATA_INSERT:\n", prev.value_counts().head(6).to_string())
    ins = df[df.content.str.contains(r"insertHiHealthData\(\) size", regex=True)]
    print("insertHiHealthData calls", len(ins), "| ERR_DATA_INSERT", int(df.content.str.contains("ERR_DATA_INSERT").sum()),
          "-> failure ratio %.2f" % (df.content.str.contains("ERR_DATA_INSERT").sum() / max(len(ins), 1)))
    fh = f.pivot_table(index=pd.Grouper(key="ts", freq="h"), columns="fail", values="line_no", aggfunc="size").fillna(0)
    print("hourly failure counts: max per type", fh.max().to_dict())

    hdr("numeric signals")
    rep = df.content.str.extract(r"^REPORT : (\d+) (\d+) (\d+) (\d+)").astype(float)
    rep.columns = ["steps", "distance_m", "calories", "floor"]
    rep["ts"] = df.ts
    rep = rep.dropna()
    print("REPORT lines", len(rep), "| fields: steps, distance (m), calories (cal), floor/altitude")
    rep["date"] = rep.ts.dt.date
    per_day = rep.groupby("date").agg(max_steps=("steps", "max"), max_dist_m=("distance_m", "max"), max_cal=("calories", "max"),
                                      n=("steps", "size"))
    print("daily totals (max of cumulative counter):\n", per_day.to_string())
    dec = rep.steps.diff()
    resets = rep[dec < -100]
    print("counter decreases (> 100 steps):", len(resets))
    print(resets.assign(prev=rep.steps.shift()[dec < -100])[["ts", "prev", "steps"]].to_string())
    print("steps per km sanity: %.0f" % (per_day.max_steps.sum() / (per_day.max_dist_m.sum() / 1000)))
    # per-minute step uploads: time=<minute since epoch>,a,steps,b,type
    om = df.content.str.extract(r"upLoadOneMinuteDataToEngine time=(\d+),(\d+),(\d+),(\d+),(\d+)").dropna().astype(np.int64)
    om.columns = ["minute", "f1", "steps", "f3", "type"]
    om["minute_ts"] = pd.to_datetime(om.minute * 60, unit="s") + pd.Timedelta(hours=8)  # epoch is UTC; log is local (UTC+8)
    om["log_ts"] = df.loc[om.index, "ts"].values
    print("per-minute uploads:", len(om), "| steps/minute median", om.steps.median(), "max", om.steps.max(),
          "| types", om.type.value_counts().to_dict())
    lag = (om.log_ts - om.minute_ts).dt.total_seconds() / 60
    print("upload lag (log time - minute stamp, assuming UTC+8) minutes: median", lag.median(), "p90", lag.quantile(.9))
    cal = df.content.str.extract(r"totalCalories=(\d+)").dropna().astype(float)
    alt = df.content.str.extract(r"totalAltitude=(\d+)").dropna().astype(float)
    print("totalCalories samples", len(cal), "range", cal[0].min(), cal[0].max(), "| totalAltitude samples", len(alt),
          "range", alt[0].min(), alt[0].max())
    st = df.content.str.extract(r"onStandStepChanged (\d+)").dropna().astype(float)
    print("onStandStepChanged samples", len(st), "range", st[0].min(), st[0].max())
    det = df.content.str.extract(r"getTodayTotalDetailSteps = (\d+)##(\d+)##(\d+)##(\d+)##(\d+)##(\d+)").dropna().astype(np.int64)
    print("getTodayTotalDetailSteps samples", len(det), "field ranges:", {c: (det[c].min(), det[c].max()) for c in det})
    # hourly step activity from REPORT diffs (robust to resets)
    rep_s = rep.set_index("ts").steps
    inc = rep_s.diff().clip(lower=0)
    steps_h = inc.resample("h").sum()
    print("steps per hour (from REPORT increments): median", steps_h.median(), "p95", steps_h.quantile(.95), "max", steps_h.max(),
          "at", steps_h.idxmax())
    print("steps by hour-of-day (sum over 10 days):", steps_h.groupby(steps_h.index.hour).sum().astype(int).to_dict())

    hdr("screen on/off vs logging (why volume varies)")
    on = df.content.str.contains("SCREEN_ON") & (df.component == "Step_StandReportReceiver")
    off = df.content.str.contains("SCREEN_OFF") & (df.component == "Step_StandReportReceiver")
    print("SCREEN_ON", on.sum(), "SCREEN_OFF", off.sum())
    tick = df.content.str.contains("TIME_TICK")
    print("TIME_TICK lines", tick.sum(), "-> minutes covered %.1f%% of span" % (
        100 * tick.sum() / ((df.ts.max() - df.ts.min()).total_seconds() / 60)))
    lines_h = df.set_index("ts").resample("h").size()
    print("corr(hourly lines, hourly steps) = %.2f" % lines_h.corr(steps_h.reindex(lines_h.index).fillna(0)))

    hdr("example raw lines")
    for pat in ["onStandStepChanged", "REPORT :", "upLoadOneMinuteDataToEngine", "getTodayTotalDetailSteps", "ERR_DATA_INSERT",
                "sendSyncFailedBroadcast", "timeStamp back", "BOOT_COMPLETED"]:
        r = df[df.content.str.contains(pat, regex=False)].iloc[0]
        print(f"{r.ts:%Y%m%d-%H:%M:%S}.{r.ts.microsecond // 1000:03d} | {r.component} | {r.pid} | {r.content}")

    # ------------------------------------------------------------ figure
    common.set_style()
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(12, 7.8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1, 1]})
    a1.plot(rep.ts, rep.steps, color=PALETTE[0], lw=1.4)
    a1.set_ylabel("steps today\n(cumulative)")
    a1.set_title("Daily step counter from 'REPORT : steps distance calories floor' lines (drops = midnight reset)", fontsize=10)
    for _, r in per_day.iterrows():
        pass
    a2.bar(steps_h.index, steps_h.values, width=1 / 24, color=PALETTE[2], align="edge", linewidth=0)
    a2.set_ylabel("steps / hour")
    a2.set_title("Activity rate: hourly step increments - a clean human day/night cycle", fontsize=10)
    fails = ["bulkSave ERR_DATA_INSERT", "sync_failed (no cloud version)", "timeStamp back (clock went backwards)"]
    cols = [PALETTE[7], PALETTE[3], PALETTE[6]]
    fh2 = fh.reindex(columns=fails, fill_value=0)
    for c, col in zip(fails, cols):
        a3.plot(fh2.index, fh2[c].values, color=col, lw=1.3, label=c)
    a3.set_ylabel("lines / hour")
    a3.set_title("Failure-like messages per hour (routine, periodic - not incidents)", fontsize=10)
    a3.legend(loc="upper left", ncol=3)
    for ax in (a1, a2, a3):
        for t in boot.ts:
            ax.axvline(t, color=STATUS["critical"], lw=1, ls="--", alpha=0.8)
    a1.text(boot.ts.iloc[-1], a1.get_ylim()[1] * 0.92, " phone reboot\n (BOOT_COMPLETED)", color=STATUS["critical"], fontsize=8, va="top")
    a3.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    a3.xaxis.set_major_locator(mdates.DayLocator())
    common.suptitle(fig, "HealthApp: a real numeric signal (steps), but no failures worth predicting",
                    "One phone, 2017-12-23 to 2018-01-03. Dashed red = BOOT_COMPLETED (device restarts).")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(figdir, "03_healthapp_steps_and_failures.png")
    fig.savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main()
