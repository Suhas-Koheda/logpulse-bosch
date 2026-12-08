# BGL (Blue Gene/L supercomputer) log: EDA findings for LogPulse

**Dataset:** loghub BGL, `data/raw/BGL/BGL.log`. It has 4,747,963 lines covering 214.7 days (2005-06-03 to 2006-01-04) from the Blue Gene/L supercomputer at Lawrence Livermore National Laboratory (LLNL).
**Parsed copy for the team:** `data/processed/BGL.parquet` (one row per log line; schema in section 13).
**Scripts:** `eda/bgl/scripts/01..07*.py`. **Text outputs:** `eda/bgl/out/`. **Figures:** `eda/bgl/figures/`.
All numbers below were computed by these scripts.

---

## 0. TL;DR

* **What it is.** A hardware and system-software event log (called "RAS", explained in §1) from a 131,072-CPU machine. Every line names its physical location (rack, then midplane, then node card, then chip). It contains **no CPU, memory-utilisation or response-time metrics**.
* **What the labels are.** Human-defined alert tags (41 categories) mark 7.34% of lines (348,460). The tag is almost a pure function of the message text. If you give each template its majority label, you reproduce the labels with F1 = 0.9998. **Detecting labelled alerts is a keyword-lookup problem, not a hard anomaly-detection problem.**
* **The alert lines are very bursty.** 348k alert lines collapse to **about 1,006 incidents** (same category, 30-min gap) or **614 system-wide episodes**. One node alone (R30-M0-N9-C:J16-U01) produced **43.7% of all alert lines** in a 6.4-hour TLB-error storm. Evaluate on incidents, not lines.
* **Early warning is weak, but real in places.**
  * System-wide, no non-alert signal predicts "an alert in the next hour" much better than chance. The best ML model reaches ROC-AUC 0.54 on a time-split test set.
  * Node-local precursors exist but are rare. Examples are memory correctable-error (ECC) storms before a fatal error, and machine checks before a kernel panic.
  * The strongest predictor is **recurrence**: after a single-node failure, 39% of nodes fail again within 24 h. A random node fails in a given 24 h with probability of about 0.004%.
* **Root-cause and correlation stories are good.**
  * Hardware machine check, then runtime panic on the same node: 76% of local KERNRTSP incidents follow a KERNMC within 10 minutes.
  * Filesystem (Lustre) and I/O outages hit all 1,024 I/O nodes within minutes.
  * Planned service actions are followed by link and power alerts.
  * Huge harmless bursts (core dumps) sit next to real failures.
* **Verdict.** Strong for **understand / correlate / root cause / normal-vs-anomaly**, moderate for **predict** (node-level, few clean examples), and poor for **CPU, memory or response-time** scenarios (no such metrics exist). Recommended use is in §12.

---

## 1. What this log is, in plain words

Blue Gene/L is a supercomputer built from 64 refrigerator-sized **racks**. A central control system collects **RAS events** (Reliability, Availability, Serviceability) from every chip, card and service daemon into one database, and this file is a dump of that database.

Most lines are written by the tiny kernel running on a compute chip ("I corrected a memory bit flip", "my job crashed and I am writing a core dump"). Other lines come from the I/O daemon `ciod`, the control system (`MMCS`), hardware discovery and monitors, and link cards.

This is **not** an application or web-server log. There are no requests, users or latencies.

### Anatomy of one raw line

```
- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected
```

| # | Field | Example | Meaning |
|---|---|---|---|
| 1 | **label** | `-` | `-` means non-alert. Anything else is an **alert category tag** (e.g. `KERNDTLB`) assigned afterwards by system administrators (§6). |
| 2 | **unix timestamp** | `1117838570` | Seconds since 1970, UTC. **Use this for ordering.** |
| 3 | date | `2005.06.03` | Local date (redundant). |
| 4 | **node / location** | `R02-M1-N0-C:J12-U11` | Physical place the event came from (decoded below). |
| 5 | full timestamp | `2005-06-03-15.42.50.363779` | Local wall-clock time (US Pacific) with microseconds. It is UTC−7 for 3,669,612 lines and UTC−8 for 1,078,351 lines, because the daylight-saving switch on 2005-10-30 moves it. |
| 6 | node (repeated) | `R02-M1-N0-C:J12-U11` | Copy of field 4. It differs in 324 lines (see quirks). |
| 7 | **type** | `RAS` | `RAS` (4,643,748 lines) or `NULL` (104,215 lines, from the control system and discovery). |
| 8 | **component** | `KERNEL` | Which software layer reported it: KERNEL, APP, MMCS, DISCOVERY, HARDWARE, MONITOR, LINKCARD, CMCS, BGLMASTER or SERV_NET. |
| 9 | **level** | `INFO` | Severity: INFO, WARNING, SEVERE, ERROR, FATAL or FAILURE. |
| 10+ | **message** | `instruction cache parity error corrected` | Free text. The variable parts (numbers, addresses, paths) are what template mining removes. |

### Decoding the location (why it matters for correlation)

`R02-M1-N0-C:J12-U11` reads as rack **R02** (row 0, column 2 of the 8×8 floor), then **M**idplane 1 (each rack has M0 and M1), then **N**ode card 0 (16 per midplane, N0–NF), then a **C**ompute card in slot **J12** (slots J02–J17), then chip **U11** (two chips per card: U01 and U11).

| Location pattern | What it is | Lines | Distinct |
|---|---|---|---|
| `Rxx-Mx-Nx-C:Jxx-Uxx` | compute node (chip) | 4,152,035 | 65,537 (all 65,536 plus one malformed name) |
| `Rxx-Mx-Nx-I:J18-Uxx` | **I/O node** (each serves 64 compute nodes and talks to the file system) | 400,923 | 1,024 |
| `Rxx-Mx-Nx` | node card (power, clock, service processor for 32 chips) | 73,545 | 2,025 |
| `Rxx-Mx-Lx[-Uxx-x]` | link card (cables between midplanes) | 3,909 | 524 |
| `Rxx-Mx-S`, `Rxx-Mx`, `Rxx` | service card, midplane, rack | 892 | 139 |
| `NULL`, `UNKNOWN_LOCATION`, `-` | control-system messages with no hardware location | 116,659 | 3 |

**Why it matters.** Hardware that shares a parent shares failure causes. Chips on one node card share power and clock. A midplane (512 compute nodes) is the unit in which jobs are allocated. An I/O node failure hits its 64 compute nodes, and a file-system problem hits all 1,024 I/O nodes.

So "correlate events across services" maps here to **correlate across the location tree**. The parquet file already has `rack`, `midplane`, `nodecard` and `node_kind` columns.

### Parsing quirks (handled in `01_parse.py`)

* **34,470 lines have an empty message.** They read `RAS KERNEL FATAL` with nothing after it (template `X3`).
* **316 lines have node `-` and no repeated node.** These are the `Kill job N timed out. Block freed.` lines (template `X2`).
* **8 lines carry garbled text in the repeated-node field.**
* **Parse rate.** A regex anchored on `<type> <component> <level>` parses 100% of lines. The loghub sample CSV had swallowed "Kill" into the level field.

---

## 2. Scale and time

| Metric | Value |
|---|---|
| Lines | 4,747,963 |
| Span | 214.7 days (216 calendar days, 1 with zero lines) |
| Lines/day | median 4,933, mean 21,981, max 381,827 (2005-07-09) |
| Lines/hour | median **13**, 75th percentile 130, max **160,082** (2005-06-14 10:00) |
| Hours with zero lines | 1,536 of 5,154 (30%) |
| Share of lines in the busiest 1% of hours | **55.1%** |
| Gaps > 1 h / > 6 h / > 24 h | 1,005 / 62 / 1 (49 h from 2005-07-31 12:10) |

Lines per month:

| Month | Jun | Jul | Aug | Sep | Oct | Nov | Dec | Jan |
|---|---|---|---|---|---|---|---|---|
| Lines | 1,240,932 | 1,667,866 | 403,715 | 219,277 | 153,351 | 638,208 | 421,645 | 2,969 |
| Alert lines | 225,153 | 6,729 | 27,113 | 34,742 | 8,434 | 28,019 | 17,797 | 473 |

**What this means.**

* **The log is event-driven, not periodic.** There is no heartbeat, so silence is normal and a "rate" is mostly a count of things going wrong or of jobs crashing.
* **The logging regime changes.** June and July hold 61% of all lines, and **June alone holds 65% of all alert lines**, mostly from two storms. Some message types exist only on a handful of days. For example, the interrupt-statistics pair `E22`/`E12` adds 135,096 lines each, from 65,534 nodes, on only 3 days, mostly in two hours on 2005-12-01. These look like machine-wide diagnostic dumps.
* **Any train/test split by time will see a different mix of failure types** (§11).
* Figure 1 shows the volume over time: `figures/fig1_daily_volume_and_incidents.png`.

---

## 3. Components, levels, nodes

| Component | Lines | | Level | Lines |
|---|---|---|---|---|
| KERNEL | 4,324,967 | | INFO | 3,735,823 |
| APP | 228,536 | | FATAL | 855,501 |
| DISCOVERY | 97,172 | | ERROR | 112,355 |
| MMCS | 88,930 | | WARNING | 23,357 |
| HARDWARE | 5,148 | | SEVERE | 19,213 |
| MONITOR | 1,681 | | FAILURE | 1,714 |
| LINKCARD / CMCS / BGLMASTER / SERV_NET | 1,170 / 211 / 145 / 3 | | | |

* **Levels depend on the component.** APP lines are always FATAL. ERROR comes only from MMCS and DISCOVERY. SEVERE and WARNING come only from DISCOVERY, HARDWARE and MONITOR.
* **Nodes.** 69,252 distinct location strings. Every compute and I/O node logs at least once; the median node logs 46 lines.
* **Top talkers:**
  * R30-M0-N9-C:J16-U01: 152,329 lines (the TLB storm)
  * NULL: 89,296
  * R02-M1-N0-C:J12-U11: 64,651
  * R37-M1-NC-C:J02-U11: 35,288
  * UNKNOWN_LOCATION: 27,039
* **Concentration.** The top 10 locations produce 8.9% of lines; the top 1% (692 locations) produce 17.3%.
* **Nodes with at least one alert line:** 31,375. Most of them come from system-wide incidents that touch every node.

---

## 4. Templates (message types)

A template is the message with its variable parts masked. For example, `CE sym 0, at 0x0b8580c0, mask 0x10` becomes `CE sym <*> at <*> mask <*>`.

We matched loghub's 377 full-dataset templates, plus 3 extras for gaps in loghub's list, against all 358,354 distinct raw messages. Every distinct message falls into one of 15,025 groups after masking numbers and hex. **99.97% of lines match a template**; the 1,640 unmatched lines are mostly register-dump fragments.

| | |
|---|---|
| Templates in use | 369 |
| Top 1 / 5 / 10 / 50 templates cover | 35.9% / 61.4% / 74.3% / 93.5% of lines |
| Templates with fewer than 100 lines / fewer than 10 / exactly 1 | 182 / 63 / 23 |

Top 10 templates:

| ID | Template | Lines | Alert? |
|---|---|---|---|
| E168 | `generating <*>` (job core dump) | 1,706,751 (35.9%) | no |
| E173 | `iar <*> dear <*>` (exception addresses) | 442,966 | no |
| E6 | `<*> double-hummer alignment exceptions` | 295,764 | no |
| E9 | `<*> floating point alignment exceptions` | 267,725 | no |
| E38 | `CE sym <*> at <*> mask <*>` (memory ECC correction) | 201,206 | no |
| E15 | `<*> TLB error interrupt` | 152,735 | **yes (KERNDTLB)** |
| E12, E22 | interrupt / signal-handler statistics | 135,096 each | no |
| E189 | `instruction cache parity error corrected` | 105,924 | no |
| E180 | `idoproxydb hit ASSERT condition ...` | 84,168 | no |

Long tail: Figure 2, `figures/fig2_template_long_tail.png`. Alert templates are spread across the whole frequency range; many are rare (fewer than 100 lines).

---

## 5. Example lines

Normal (non-alert) lines:

```
- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected
- 1117839710 2005.06.03 R16-M1-N2-C:J17-U01 2005-06-03-16.01.50.945374 R16-M1-N2-C:J17-U01 RAS KERNEL INFO CE sym 0, at 0x0b8580c0, mask 0x10
- 1117840660 2005.06.03 R26-M0-NC-I:J18-U11 2005-06-03-16.17.40.190183 R26-M0-NC-I:J18-U11 RAS APP FATAL ciod: Error loading /p/gb2/stella/RAPTOR/65641/raptor: invalid or missing program image, No such file or directory
```

The third line is **FATAL but not an alert**: a user tried to launch a missing program.

Alert lines:

```
KERNDTLB 1117955293 2005.06.05 R20-M0-N2-C:J10-U11 2005-06-05-00.08.13.410695 R20-M0-N2-C:J10-U11 RAS KERNEL FATAL data TLB error interrupt
KERNMNTF 1123108534 2005.08.03 R00-M0-NC-I:J18-U11 2005-08-03-15.35.34.555500 R00-M0-NC-I:J18-U11 RAS KERNEL FATAL Lustre mount FAILED : bglio11 : block_id : location
APPSEV   1121885667 2005.07.20 R03-M1-N8-I:J18-U01 2005-07-20-11.54.27.005995 R03-M1-N8-I:J18-U01 RAS APP FATAL ciod: Error reading message prefix after LOGIN_MESSAGE on CioStream socket to 172.16.96.116:56214: Link has been severed
```

---

## 6. Labels: what an "alert" is here

| | |
|---|---|
| Alert lines | **348,460 (7.34%)** |
| Alert categories | 41 (KERNDTLB 43.8% of alert lines, KERNSTOR 18.2%, APPSEV 14.2%, KERNMNTF 9.0%, KERNTERM 6.7%, ...; 17 categories have fewer than 20 lines) |

Level versus label:

| Level | Non-alert | Alert |
|---|---|---|
| FATAL | 507,103 | 348,398 |
| FAILURE | 1,652 | 62 |
| ERROR / SEVERE / WARNING / INFO | 112,355 / 19,213 / 23,357 / 3,735,823 | **0** |

* **Every alert is FATAL or FAILURE, but only 41% of FATAL/FAILURE lines are alerts.** As a rule, "FATAL means alert" has precision 0.407 and recall 1.0.
* **Non-alert FATAL lines are mostly of two kinds.** One is multi-line crash/register dumps (`instruction address: 0x...`, `machine check enable....1`, `r00=0x...`). The other is user job-launch errors (`ciod: Error loading ...`, `LOGIN chdir(...) failed`).
* **No alert is INFO, WARNING, SEVERE or ERROR.** This holds even for DISCOVERY/HARDWARE "SEVERE" messages and `Temperature Over Limit on link card` (MONITOR FAILURE, 972 lines, non-alert).

**Is the label just a keyword shortcut? Essentially yes.**

* Of 369 templates, 310 are always non-alert, 54 are always alert and only 5 are mixed. The mixed ones hold 1.59% of lines.
* Labelling every line with its template's majority label gives **precision 1.0000, recall 0.9995, F1 0.9998**.
* Within masked messages, only 4 keys are mixed. The largest is `program interrupt`: 5 FATAL lines are alerts and 3,662 INFO lines are not.
* The labels were produced by expert-written rules over message text (Oliner & Stearley, DSN 2007).

**Consequences.**

1. A classifier that sees alert templates will look excellent, because it is relearning the rule list.
2. The labels say nothing about "unknown unknowns" or slow degradation.
3. Some labelled "alerts" are expected consequences of maintenance (§9).
4. Labels may be inconsistent inside crash dumps. For example, `machine check interrupt` is an alert, while the dozens of dump lines around it are non-alert FATAL.

---

## 7. Temporal structure: lines versus incidents

An **incident** here is a run of alert lines of the same category in which consecutive lines are at most G minutes apart.

| Gap G | 1 min | 5 min | **30 min** | 60 min | 6 h |
|---|---|---|---|---|---|
| Incidents (all categories) | 1,295 | 1,202 | **1,006** | 914 | 665 |

With G = 30 min (`out/incidents_cat30.csv`):

* **Size.** The median incident is **1 line** (540 incidents are single lines). The 90th percentile is 511 lines and the maximum is 152,182 lines.
* **Concentration.** The 46 incidents with at least 1,000 lines hold **80.2% of all alert lines**.
* **Duration.** Median 0 min, 99th percentile 75 min, maximum 382 min.
* **Biggest incident.** The KERNDTLB storm on **R30-M0-N9-C:J16-U01**, 2005-06-11 17:17 for 6.4 h: 152,182 `data TLB error interrupt` lines, about 7 per second, from one chip. That node shows no warning signs beforehand.
* **Global episodes** (any category merged with a 30-min gap): **614**, of which 283 mix several categories. The most common mix is `KERNMC + KERNRTSP` (110 episodes).
* **Coverage.** 191 of 216 days contain at least one alert. Episodes are a median of 4.4 h apart.
* **5-minute windows.** 14,494 windows are non-empty, and 1,054 of them (7.3%) contain an alert.

Line counts versus incident counts per category: Figure 3, `figures/fig3_alert_lines_vs_incidents.png`.

* KERNDTLB: 152,734 lines but 22 incidents.
* KERNSTOR: 63,491 lines but 5 incidents.
* KERNRTSP: 3,983 lines but 236 incidents.

**Why it matters.** Line-level precision and recall on BGL are dominated by 2–3 storms. Use incident-level (or window-level) metrics and de-duplicate storms, or the demo will look far better or worse than it really is.

---

## 8. Precursors: can we predict failures before they happen?

Three complementary tests (`scripts/04_precursors.py`, `out/04_precursors.txt`).

Non-alert lines were grouped into "precursor families", for example:

* memory ECC: `CE sym`, `ddr errors detected and corrected`, `Suppressing further CE interrupts`, `Unable to steer ... consider replacing the card`
* cache parity corrections, L3 EDRAM corrections, torus/tree link corrections
* application-side: alignment exceptions, core dumps, `ciod` job-load errors
* control system and hardware: MMCS errors, DISCOVERY, HARDWARE service actions, MONITOR
* other non-alert FATAL (crash dumps)

### A) System-wide early warning (5-minute grid)

At each "quiet" 5-minute point (no alert in the last hour; 53,878 points) we ask two things: did family F appear in the last hour, and does any alert start within the next hour? The base rate of an alert in the next hour is **10.6%**.

| Signal in last 1 h | Points flagged | P(alert next 1 h \| flagged) | Lift | Recall |
|---|---|---|---|---|
| MONITOR (env. monitor) | 43 | 46.5% | 4.4 | 0.4% |
| MMCS idoproxy errors | 99 | 35.4% | 3.3 | 0.6% |
| DISCOVERY / HARDWARE service actions | 1,609 / 1,660 | 20.5% | 1.9 | about 6% |
| any non-alert WARNING/ERROR/SEVERE | 1,922 | 20.2% | 1.9 | 6.8% |
| CE sym (memory ECC) | 17,581 | 13.1% | 1.24 | 40.5% |
| DDR errors corrected | 20,870 | 12.1% | 1.14 | 44.1% |
| core dumps | 4,972 | 10.4% | 0.98 | 9.1% |
| alignment exceptions | 807 | 5.9% | 0.56 | 0.8% |

Figure 6, `figures/fig6_precursor_signal_strength.png`.

**Reading.**

* The signals that beat chance (control-system, hardware and service activity) fire rarely.
* The common "warning-looking" signals, such as memory corrections, fire constantly and barely beat chance.
* Core dumps and alignment exceptions are *not* precursors; they are normal application noise.

### B) Before "fresh" episodes

We took the 250 of 614 episodes that had no alert in the previous 6 h and looked at the window from 1 hour to 5 minutes before each start. We compared them with 5,000 reference times that had no alert within ±6 h.

| Family seen in [−1 h, −5 min) | Before fresh episodes | Reference times | Lift |
|---|---|---|---|
| CE sym (memory ECC) | 36.0% | 25.3% | 1.42 |
| torus/tree link corrections | 32.0% | 25.9% | 1.24 |
| any non-alert WARNING/ERROR/SEVERE | 3.6% | 1.5% | 2.34 |
| DISCOVERY | 2.4% | 1.3% | 1.88 |
| any non-alert line | 68.4% | 61.0% | 1.12 |

The median number of non-alert lines in the 6 h before a fresh episode is 366, against 233 at reference times. **Activity rises a little before failures, but not enough to separate the two cases.**

### C) Node-local precursors

We looked at the 555 single-node incidents and at the same node, node card and midplane over the window from 6 hours to 1 minute before each start. The baseline was the same nodes at 4,000 random alert-free times.

* **Leakage trap.** Across all 555 incidents, 272 have "precursor" lines on the same node in the prior 24 h. But the **median lead is 1.9 min, and 39% lead by less than 1 minute**. These are mostly crash-dump lines printed in the same second as the alert, or the aftermath of a previous failure on that node. **They are not predictions.**
* **Honest version: fresh incidents only** (no alert on that node in the prior 6 h; 340 incidents):

| Scope | Any precursor family | Memory-ECC families |
|---|---|---|
| Same node | 6.2% of incidents vs 3.1% baseline (lift 2.0) | 0.9% vs 0.1% (lift about 6) |
| Same node card | 12.6% vs 9.2% (lift 1.4) | 3.2% vs 1.7% |
| Same midplane | 42.4% vs 34.7% (lift 1.2) | 20.6% vs 16.9% |

* **Lead times.** Among the 321 incidents with no alert on that node in the prior 24 h, 55 have a same-node precursor in that 24 h, and 45 of those lead by at least 60 min. The median lead is 767 min. Many of these are user job errors on I/O nodes, which only loosely relate to the failure.
* **Recurrence is the strongest signal** (`05_spatial_spikes_numeric.py`). After a single-node incident, the same node has another one within 1 h with probability 32.8%, within 24 h 39.3%, and within 7 days 43.4%. For a random node in a 24-h window the probability is about 0.004%. The 555 incidents sit on only 285 distinct nodes. R00-M0-NC-I:J18-U11 alone has 29, and R03-M1-NF-C:J07-U01 has 16.
* **Memory errors are a weak predictor of node failure.**
  * 1,764 nodes ever log DDR correctable errors, and 0.6% of them later have a single-node incident. Across all nodes, 0.4% do. For the top 100 nodes by correctable-error count the figure is 4.0%.
  * 215 nodes logged "Suppressing further CE interrupts" or "Unable to steer ... consider replacing the card"; 5.6% of them later raised any alert on that node.
  * Daily correctable-error volume versus next-day incidents: Spearman correlation 0.08.

### Concrete precursor examples (real lines, local time)

**Example 1: memory degradation, then a fatal error** (Figure 4, `figures/fig4_precursor_example_node.png`). Node **R47-M1-N4-C:J17-U11** logs 324 memory-correction lines over 22 h before the fatal error:

```
2005-12-02 10:04:31  -        INFO  55152 ddr error(s) detected and corrected on rank 0, symbol 27 over 515 seconds
2005-12-02 10:04:31  -        INFO  CE sym 27, at 0x00008ec0, mask 0x01
2005-12-03 05:58:15  -        INFO  total of 333360 ddr error(s) detected and corrected over 2269 seconds
2005-12-03 06:12:55  -        INFO  ddr: Suppressing further CE interrupts
2005-12-03 07:57:10  KERNTLBE FATAL instruction TLB error interrupt
```

The lead time is about 22 h from the first correction and 1 h 44 min from "Suppressing further CE interrupts". This is the cleanest "errors increasing before failure" story in the dataset.

**Example 2: a small error count, then a hardware fatal.** Node R63-M1-NC-C:J06-U01:

```
2005-10-03 09:51:37  -       INFO  CE sym 13, at 0x139582e0, mask 0x20
2005-10-04 08:51:00  -       INFO  total of 7 ddr error(s) detected and corrected
2005-10-04 08:52:14  KERNMC  FATAL machine check interrupt (bit=0x06): L3 major internal error
```

**Example 3: a recurring link problem, then repeated panics.** Node R07-M0-NE-C:J17-U01 reports torus z− retransmission errors for hours, and each `rts panic` follows a `torus sender z- retransmission error was corrected` interrupt:

```
2005-06-29 23:38:50  -        INFO  184159 torus sender z- retransmission error(s) (dcr 0x02f9) detected and corrected
2005-06-30 18:57:20  -        FATAL external input interrupt (unit=0x02 bit=0x0e): torus sender z- retransmission error was corrected
2005-06-30 18:57:20  KERNRTSP FATAL rts panic! - stopping execution
```

The node then panics again on 2005-07-01 00:38 and 2005-07-02 03:43 and 09:07, which is recurrence again.

---

## 9. Spatial correlation, root cause, and normal spikes versus real anomalies

### Footprint of incidents (`out/05_spatial_spikes_numeric.txt`)

| Footprint | Incidents | Share of alert lines |
|---|---|---|
| single node | 644 | 44.0% (mostly the one TLB storm) |
| within one midplane | 68 | 3.0% |
| 2–31 midplanes | 147 | 4.5% |
| ≥ 32 midplanes (system-wide) | 147 | 48.5% |

* **Local categories:** KERNMC (259 of 274 incidents on a single node), KERNRTSP, KERNCON, KERNPOW, LINKIAP, MASABNORM.
* **System-wide categories:**
  * APPSEV: 78 of 130 incidents span ≥ 32 midplanes.
  * KERNMNTF (Lustre mount failures): 29 of 57.
  * KERNTERM: 16 of 44.
  * These hit all 1,024 I/O nodes or thousands of compute nodes at once.

### Root cause in one component, many alerts

* **Hardware, then software (same node).** 76% of local KERNRTSP ("rts panic") incidents have a KERNMC (machine check: L2/L3 cache parity or "L3 major internal error") on the **same node in the preceding 10 minutes**: 167 cases. Example on R12-M0-N0-C:J12-U01, 2005-12-06: `uncorrectable error detected in external DDR` dump at 05:33:11, KERNMC at 05:33:12, then `rts panic` at 05:33:29. Cause and effect line up across components on one chip.
* **Shared infrastructure, then a machine-wide burst.**
  * 2005-09-03 13:39: `Lustre mount FAILED : bglioNNN : point /p/gb1` (KERNMNTF) gives 3,200 lines from 1,016 I/O nodes in 127 midplanes over 85 min. Half the midplanes are hit within 29 min. The root cause is the shared file system, not 1,016 broken nodes.
  * 2005-06-14 09:05: KERNSTOR `data storage interrupt` on 22,528 compute nodes in 44 midplanes. Half of them are hit within 155 s.
  * The first reporting node is R10-M0-N5-C:J09-U11 both on that day and on the previous day's 16,384-node KERNSTOR incident. That makes it a candidate for root-cause ranking, but the log cannot confirm it.
* **Planned maintenance, then "alerts".** Before link and power alert incidents, a `PrepareForService` line appears within the previous 2 h much more often than at random times (7.7%):
  * LINKIAP 45%, LINKPAP 60%, LINKDISC 50%, KERNCON 44%, KERNSERV 67%.
  * Example, midplane R72-M1, 2005-08-08: `PrepareForService shutting down NodeCard R72-M1-NC` (11:59), then `EndServiceAction 339 performed upon R72-M1-NC by gooding3` (12:15), then LINKIAP `receiveTrain() iap failed: R72-M1-L1-U18-A` (13:41).
  * Some labelled alerts are therefore *expected side effects* of service work. An AI recommender should suppress them, or explain them.
* **Spatial map.** Figure 5, `figures/fig5_spatial_midplane_map.png`. Single-node incidents cluster on a few midplanes, led by R00-M0 because of the repeatedly failing I/O node R00-M0-NC-I:J18-U11. Memory-correction volume varies by more than 10× between midplanes.

### Normal spikes versus anomalies

* **Of the 20 busiest hours, 17 contain zero alerts.** They are dominated by harmless bursts:
  * `generating core.N` (job core dumps): for example 2005-07-09 11:00, 82,788 lines, 100% this template.
  * Floating-point and double-hummer alignment exceptions (application inefficiency, not failure).
  * `iar/dear` exception addresses.
  * The 2005-12-01 interrupt-statistics dump (129,762 lines in one hour).
  * An MMCS `idoproxydb hit ASSERT` loop on 2005-09-20: an hour of 72,336 lines, 88% of them this assert, all non-alert.
* **Volume tells you little.**
  * Of the 37 hours at or above the 99th-percentile volume (≥ 29,891 lines/h), only 19% contain any alert. Among all non-empty hours, 18% contain an alert.
  * "Volume above the median" as an alert detector has precision 30% and recall 82%. "Volume above the 99th percentile" has precision 19% and recall 1%.
* **Real anomalies are often tiny.** The median incident is one line (e.g. `kernel panic`, `no ethernet link`).
* **This is the best "normal spike vs real anomaly" teaching material in the dataset.** A volume or z-score detector would flag the core-dump bursts and miss most real failures. A template-aware detector does the opposite.

---

## 10. Numeric signals inside messages (resource-like data)

**There are no CPU-utilisation, memory-usage, temperature-value, voltage-value or response-time metrics.** The messages that mention temperature or voltage are status flags with no readings: `Temperature Over Limit on link card` (972 lines, 3 days) and `THE 2.5 VOLT RAIL IS NOT OK`.

What can be extracted (`out/numeric_signals.csv`):

| Signal (template) | Lines / nodes / days | Values | Possible use as a proxy |
|---|---|---|---|
| `total of N ddr error(s) detected and corrected` (E354; E355 is the "over T s" variant) | 28,485 / 1,572 / 169 | median 1, max 724,871,808 | **memory health trend per node** (best "resource-degradation" proxy) |
| `CE sym S, at ADDR, mask M` (E38) | 201,206 / 1,653 / 184 | symbol 0–35, address, mask | which DRAM symbol or chip is failing |
| `N L3 EDRAM error(s) ... corrected` (E11) | 4,978 / 286 / 167 | median 17, max 3.55e9 | cache health |
| `N torus receiver/sender ... error(s) corrected` (E18, E21) | 10,487 / 1,554 / 165 (E18) | up to 2.96e8 | network-link health (a "degradation" proxy) |
| `N total interrupts ... microseconds ... critical input interrupts` (E22), `N microseconds spent in the rbs signal handler` (E12) | 135,096 each / 65,534 / **3** | mostly 0 | time spent handling errors (closest thing to "CPU overhead"), but only a one-off dump |
| `N double-hummer / floating point alignment exceptions` (E6, E9) | 295,764 / 267,725 | median 2.2M / 15 | application inefficiency counter |
| `ciod: generated N core files` (E69) | 62,484 / 1,024 / 73 | 1–128 | job-crash blast radius |
| `L1 DCACHE ... #ofDirtyLines: N out of 1024` (E197) | 3,149 / 131 / 3 | 0–1021 | cache occupancy (rare) |
| `NFS Mount failed ... slept N seconds, retrying (k)` (E259) | 2,670 / 971 / 4 | 1–30 s | I/O retry or back-off, the nearest thing to a latency signal |
| `program image too big, N > LIMIT` (E59) | 1,512 / 528 / 12 | about 381 MB requested vs about 266/532 MB limit | memory-limit violations by jobs |

For the "CPU/memory rising before degradation" and "response-time spike before outage" scenarios, the only honest proxies are **counts and rates of corrected hardware errors** (memory, cache, link) and **retry/back-off counts**. Figure 4 shows the clearest case of a rising count.

---

## 11. Cheap baseline: how separable are alert windows?

`scripts/06_baseline.py`, `out/06_baseline.txt`, `out/baseline_results.csv`.

* **Setup.** 5-minute windows (14,501 non-empty). The features are counts of each template in the window, log-scaled. The split is by time: the first 60% of the span (to 2005-10-10) for training, the last 40% for testing.
* **Models.** Logistic regression and gradient boosting (`HistGradientBoostingClassifier`).

| Task | Test positives | Best model ROC-AUC | PR-AUC | Best F1 (P / R) |
|---|---|---|---|---|
| T1: detect an alert window, all templates as features | 5.3% | 0.923 (logistic) | 0.744 | 0.78 (0.91 / 0.69) |
| T1 rule: "window contains a template that was an alert in training" | | | | precision **1.000**, recall 0.704 |
| T2: detect an alert window from **non-alert lines only** | 5.3% | 0.834 | 0.499 | 0.56 (0.91 / 0.40) |
| T3: **predict** an alert in the next hour from the previous hour (quiet points) | 9.2% | **0.541** | 0.105 | 0.18 (0.10 / 0.74) |
| T3 heuristic: hours since the last alert anywhere | | 0.580 | 0.127 | |

**Reading.**

* **T1 is not perfect only because failure types drift over time.** The test period has 16 alert templates that were never alerts in training. They account for 73.1% of test alert lines, and 97 of 318 test alert windows contain *only* unseen alert templates.
* **T2 shows that crash-dump context around an alert is detectable.** The top features are register-dump and machine-check fields.
* **T3 shows that system-wide next-hour prediction from bag-of-templates is about chance.** Prediction has to be node- or location-scoped, recurrence-aware and incident-based to work.

---

## 12. Verdict for LogPulse

### The 5 capabilities

| Capability | Fit | Why |
|---|---|---|
| (1) Understand logs | **Strong** | Rich, real-world vocabulary: 369 templates, 41 alert types, a location tree, multi-line crash dumps, user errors versus hardware errors. Good for an LLM explanation agent ("what does `CE sym 27 ... mask 0x01` mean?"). |
| (2) Detect anomalies | **Medium** | The labels exist but are keyword-defined (F1 0.9998 from template lookup), so the "detection" demo is easy. Novel-template detection is a fairer test (16 alert templates appear only after October). |
| (3) Correlate across services and time | **Strong** | Location hierarchy plus components (KERNEL / APP / MMCS / DISCOVERY / HARDWARE): machine check → panic, file system → all I/O nodes, service action → link alerts. |
| (4) Predict failures | **Weak to medium** | A handful of clear node-local stories (memory ECC → fatal) and strong recurrence. System-wide, next-hour prediction is about chance (AUC 0.54). |
| (5) Recommend actions | **Medium** | Messages contain actionable hints (`consider replacing the card`, `A service action may be required`, `PrepareForService`). Recurrence supports a "drain or replace this node" recommendation. There is no ground truth for actions. |

### The 5 scenarios

| Scenario | Fit | Best material |
|---|---|---|
| Increasing errors before a failure | **Good (node-level, few cases)** | R47-M1-N4-C:J17-U11, 2005-12-02 10:04 → 2005-12-03 07:57 (Figure 4); R63-M1-NC-C:J06-U01, 2005-10-03/04 |
| CPU/memory rising before degradation | **Poor (no metrics)** | Proxy only: corrected-DDR-error counts per node (E354/E355), "Suppressing further CE interrupts" |
| Multiple service errors, root cause in one service | **Good** | Lustre/file-system outage 2005-09-03 13:39 (1,016 I/O nodes); KERNMC → KERNRTSP chains (167 cases); service action → LINKIAP on R72-M1, 2005-08-08 |
| Response-time spike before outage | **Not supported** | No latency data. The weak proxy is NFS mount retry/back-off (`slept N seconds, retrying`). |
| Normal spikes vs real anomalies | **Excellent** | Core-dump bursts (2005-07-09: 381,827 lines that day, its busiest hours alert-free) and the interrupt-statistics dump (2005-12-01) versus one-line `kernel panic` incidents; the 152k-line TLB storm (2005-06-11) as "one incident, not 152k" |

### Pitfalls to avoid

1. **Evaluating on lines.** One node supplies 43.7% of alert lines. Use incidents or windows.
2. **Calling template lookup "AI anomaly detection".** State clearly that the labels come from rules.
3. **Treating FATAL as failure.** 59% of FATAL/FAILURE lines are non-alert (dumps, user errors).
4. **Leakage in "prediction".** Crash-dump lines precede the alert line by seconds. Use a margin of at least 1–5 min and only "fresh" incidents.
5. **Shuffled train/test splits.** Storms and regime changes leak. Split by time and expect category drift.
6. **Using local time.** It has a daylight-saving jump; use `ts_unix`.
7. **Reading volume as risk.** The biggest bursts are harmless.

### Recommended use

Use BGL as LogPulse's **"infrastructure/HPC hardware" dataset** for:

* the parsing and template agent
* the location-aware correlation and root-cause agent (with the node → node card → midplane → rack tree)
* the storm de-duplication and noise-vs-anomaly agent
* a node-level health or recurrence predictor ("this node has failed N times or is logging ECC storms, so drain it")

Pair it with another loghub dataset for request/latency-style scenarios. Curate 4–6 demo slices from the examples above rather than running on the full 4.7M lines live.

---

## 13. Reproduce, and what is in the parquet

```
cd /home/sinha/code/bosch/eda/bgl
python3 -P scripts/01_parse.py ../../data/raw/BGL/BGL.log ../../data/loghub/BGL/BGL_templates.csv ../../data/processed/BGL.parquet out   # ~65 s
python3 -P scripts/02_overview.py ../../data/processed/BGL.parquet out
python3 -P scripts/03_incidents.py ../../data/processed/BGL.parquet out
python3 -P scripts/04_precursors.py ../../data/processed/BGL.parquet out
python3 -P scripts/05_spatial_spikes_numeric.py ../../data/processed/BGL.parquet out
python3 -P scripts/06_baseline.py ../../data/processed/BGL.parquet out
python3 -P scripts/07_figures.py ../../data/processed/BGL.parquet out figures
# ad-hoc checks: scripts/explore_checks.py, scripts/explore_service_actions.py
```

`data/processed/BGL.parquet` has 4,747,963 rows (55 MB, zstd-compressed):

| Column | Meaning |
|---|---|
| `line_id` | Line number in the raw file. |
| `label` | Raw label: `-` or the category tag. |
| `is_alert` | True if the line is an alert. |
| `ts_unix` | UTC timestamp in seconds. |
| `time` | Local timestamp with microseconds. |
| `node` | Location string. |
| `node_repeat_ok` | Whether the repeated node field equals the node. |
| `rack`, `midplane`, `nodecard` | Parent locations decoded from `node`. |
| `node_kind` | compute_node, io_node, node_card, link_card, service_card, midplane, rack, NULL, UNKNOWN_LOCATION or other. |
| `type`, `component`, `level` | Fields 7–9 of the raw line. |
| `content` | The message text. |
| `template_id` | loghub E1–E377, or X1–X3 for the extra templates, or E_UNMATCHED. Template texts are in `eda/bgl/out/templates_used.csv`. |
| `mask_key` | Our own number- and hex-masked message (15,025 values), useful for finer grouping. |

Incident tables:

* `out/incidents_cat30.csv`: per-category incidents with a 30-min gap.
* `out/episodes30.csv`: cross-category episodes.
* `out/nodelocal_leads.csv`: same-node precursors with their lead times.

**Not done:** we did not validate against the original LLNL/Sandia failure annotations beyond the loghub labels, which the log cannot provide. We did not model full node-level survival curves.
