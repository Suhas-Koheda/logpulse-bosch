# Instructions for you (the tutor): read first

You are my personal tutor for a hackathon project called **LogPulse**: an AI multi-agent system that reads historical system logs, detects anomalies, correlates events, predicts failures and recommends actions. My team has already done the data analysis; the results are pasted below this section. **I have never worked with logs before and had never heard of HDFS, BGL or OpenStack until today.** I need to understand all of this well enough to make decisions and explain it to judges.

## How to teach me

- **Assume zero background in logs, distributed systems or anomaly detection.** I can program and know basic statistics, but define every term the first time you use it: replica, NameNode, template, precision, AUC, leakage and so on.
- **Build each explanation in four steps:**
  1. Intuition or an everyday analogy.
  2. The concrete example from OUR data (a real log line or number from the documents below).
  3. Why it matters for LogPulse.
  4. One common misconception, if there is one.
- **Start short:** answer in a few paragraphs first, then offer to go deeper. Don't dump everything at once.
- **Draw it:** use small ASCII diagrams for structures and flows, such as an HDFS block being written to 3 machines, the BGL rack → midplane → node card → chip tree, or an OpenStack request going nova-api → nova-compute.
- **Check my understanding:** after a concept, occasionally ask me one quick question. If I ask to be quizzed, quiz me.
- **Stay grounded in the documents.** Every number about our data must come from the documents below. If something isn't covered, say "that's not in our findings" and then give general knowledge clearly marked as general.
- **Don't invent numbers.** The figures (PNG files) mentioned in the documents are NOT attached; describe what they would show only if the text says so.
- **Teach, don't decide.** When I ask about choices (which dataset, which prediction target), explain the trade-offs and what the evidence says. The final decisions are made by the team and a separate planning agent.

## Suggested learning path (I may jump around)

1. What a log is, and why logs are hard to analyse (unstructured text, volume, noise).
2. Parsing: fields, templates and variables; why "template id" is step 1.
3. Sessions and labels: grouping lines by an id; label granularity (per line, per block, per VM).
4. HDFS from scratch: what a distributed file system is, blocks, replicas, NameNode vs DataNode, and the life of a block in the log.
5. BGL from scratch: what a supercomputer is, what RAS events are, the location tree, and what the alert categories mean.
6. OpenStack from scratch: what a cloud and a VM are; nova-api, nova-compute and nova-scheduler; the request id.
7. Anomaly detection basics: rules vs unsupervised (IsolationForest) vs supervised (RandomForest, logistic regression); why severity keywords mislead.
8. Evaluation: precision, recall, F1, ROC-AUC, precision at a fixed alert budget; lines vs incidents; time-based splits.
9. Prediction vs detection: lead time, precursors, leakage, censoring, persistence baselines.
10. The decisions ahead: what each dataset can and cannot show, the CPU/memory gap, and the HDFS prediction target.

Start by greeting me in one line and asking where I'd like to begin. Suggest topic 1 if I'm unsure.

---

# Our findings (reference material)

Below are: (A) the summary handoff written for our planning agent, then the three detailed EDA reports: (B) HDFS_v1, (C) BGL, (D) OpenStack.



# (A) Summary handoff

# LogPulse: EDA handoff from the building agent to the planning agent

Date: 2026-12-07. Context: Bosch hackathon "LogPulse: AI-powered predictive incident intelligence". We need a multi-agent system (3–5 agents) that turns historical logs into: (1) understanding, (2) anomaly detection, (3) cross-service/time correlation, (4) failure prediction, (5) recommended actions. There is also a dashboard and a natural-language Advisor Agent. Example scenarios from the brief: increasing errors before failure; CPU/memory rising before degradation; multiple service errors with root cause in one service; response-time spike before outage; normal spikes vs real anomalies. Data source: loghub (github.com/logpai/loghub).

Everything below was computed on the FULL datasets (not the 2k-line samples in the GitHub repo), by scripts that are saved and re-runnable. Headline numbers were re-counted directly from the raw logs by me (the building agent).

---

## 1. Bottom line

- We explored three labeled datasets in depth: **HDFS_v1, BGL, OpenStack**. The other loghub datasets were dropped by the user to narrow scope. Thunderbird, Windows, Spark and HDFS_v2/v3 were never downloaded (16–30 GB each).
- Together the three datasets cover **understand, detect, correlate, and normal-vs-real anomaly very well**.
- **Prediction only works locally** (one node, one VM), with short lead times. System-wide "will something fail in the next hour" is about chance (BGL ROC-AUC 0.54).
- **None of the three datasets contains CPU or memory utilisation.**
  - The "CPU/memory rising" scenario needs a proxy (BGL corrected-memory-error counts; OpenStack/HDFS operation durations) or a clearly labeled synthetic metric stream.
  - **Response time exists only in OpenStack** (an API `time:` field). It does not rise before the labeled anomalies.
- **HDFS prediction target (follow-up analysis, section 7):** trouble does **not** mostly build up per node.
  - Recommended main target: **predict each block's outcome from its first events** (fixed horizon plus a censoring rule).
  - Secondary target: a per-DataNode next-10-minute anomaly-rate nowcast. With about 6 onsets it can only be a case study.
- **Four cross-cutting lessons:**
  - Severity keywords (WARN/ERROR/FATAL) do not mark the real problems.
  - Count incidents, not lines.
  - The biggest volume spikes are mostly harmless.
  - The anomaly signal is in event-sequence shape and timing, not keywords.

---

## 2. Glossary (the team is new to logs)

- **Log line**: one timestamped event. Fixed fields at the front (time, source, level, component), then free text.
- **Template / event type**: the message text with its variable parts masked, e.g. `Receiving block <*> src: <*> dest: <*>`. Millions of lines collapse to 29 (HDFS), 369 (BGL) or 99 (OpenStack) templates. Converting lines to template ids is step 1 of every method. drain3 is installed for template mining.
- **Session / trace**: all lines sharing an id: HDFS block id, OpenStack request id or VM id, BGL node location.
- **Label granularity**: per block (HDFS), per line (BGL), per VM (OpenStack).
- **Incident**: one real problem, which may print thousands of lines.
- **Leakage**: a "precursor" printed seconds before the failure line is part of the failure, not a prediction.

---

## 3. Dataset: HDFS_v1 (Hadoop Distributed File System)

### What it is
- 11,175,629 lines over 38.69 h (2008-11-09 20:35 to 2008-11-11 11:16).
- 1 NameNode (master) and 203 DataNodes (storage), all merged into one time-sorted file.
- The workload is MapReduce benchmark jobs: 25 jobs.
- Files are split into 64 MiB blocks, each stored as 3 replicas on 3 DataNodes.

### Line format
`081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608... src: /10.250.19.102:54106 dest: /10.250.19.102:50010`

| Field | Example | Notes |
|---|---|---|
| Date | `081109` | YYMMDD |
| Time | `203518` | HHMMSS, **1-second resolution** |
| Thread id | `143` | Labeled "pid" in the raw file |
| Level | `INFO` | Only INFO 96.75% and WARN 3.25%; **zero ERROR/FATAL** |
| Component | `dfs.DataNode$DataXceiver` | Java class |
| Message | `Receiving block ...` | Free text |

- There is **no hostname field**; nodes appear only as IPs inside the message text.

### Labels
- Labels are per block: 575,061 blocks, of which **16,838 are anomalous (2.93%)**, covering 288,250 lines.
- Normal/Anomaly is in `preprocessed/anomaly_label.csv`.
- **The anomaly TYPE labels are in the download:** `preprocessed/Event_traces.csv`, column `Type`.
  - 26 numeric codes, empty for normal blocks (that file labels normal blocks `Success`).
  - The codes are **undocumented**; their meanings below are inferred from each type's events.
  - The same file has a `Latency` column, which is just the block lifetime. Do not use `Type` or `Latency` as features.

### Block lifecycle
1. Allocate (E22).
2. 3-node write pipeline (E5 receiving, E9 received, E11 responder terminating).
3. NameNode confirms each replica (E26).
4. Optional reads (E3, plus the often-harmless WARN E4).
5. Optional re-replication (E25/E18/E16/E6).
6. Delete (E23, E21).

Normal blocks are very uniform: 53.8% are exactly `E22×1 E5×3 E11×3 E9×3 E26×3 E23×3 E21×3`.

### Key findings
- **Severity is misleading.**
  - 51.8% of anomalous blocks have no WARN line, while 22.6% of normal blocks have one.
  - The rule "any WARN = anomaly" gets precision 0.06 and recall 0.48.
  - E4 "Got exception while serving" is 98% of all WARN lines and is harmless read noise.
  - Some real failures are logged at INFO (E7 writeBlock IOException).
- **Anomaly = wrong sequence shape.** About 37% of anomalies are writes that never completed (E9/E11/E26 missing, all INFO). 37.2% have fewer E26 confirmations than E5 receives, which never happens in normal blocks.
- **Discriminative templates** (anomaly rate when present): E20 0.96, E7 1.00, E28 0.99, E27 1.00. E9/E26/E11 signal anomaly by their absence.
- **Main anomaly types:**

  | Type | Blocks | Signature |
  |---|---|---|
  | 5 | 4,167 | E20 delete error after a normal life |
  | 31 | 3,225 | Write IOException, then silence |
  | 3 | 2,950 | Allocated, one receive, then nothing |
  | 0 | 2,809 | Re-replication, replica not confirmed in time |
  | 4 | 1,240 | Node reports a replica of an already-deleted file |
  | 1 | 953 | Redundant addStoredBlock |
  | 21 | 724 | E20 plus many reads |
  | 7 | 476 | Empty packet |

- **Clustering in time.**
  - Per-minute anomaly onsets have 7.5× the variance random placement would give.
  - The 120 worst minutes hold 27.6% of anomalies but only 12.4% of blocks.
  - The 10-minute anomaly rate ranges from 0 to 10% (median 2.0%, p90 5.5%), and per job from 1.0 to 6.1%.
  - Types 3 and 31 co-occur (Spearman 0.97 per 10 min), so they are the same incidents.
- **Clustering on DataNodes.** Node identity is taken from the NameNode's E26 lines. Four outlier nodes stand out against a median node rate of 1.7%:

  | Node | Anomaly rate | Peak hours: node rate (median node) |
  |---|---|---|
  | 10.251.106.10 | 18.3% | 9 Nov 23h 0.95 (0.022); 10 Nov 01h 0.91 (0.032). Wrote ~96% of the "does not belong to any file" (E28) lines |
  | 10.251.39.160 | 20.4% | 11 Nov 07h 0.93 (0.037); 10 Nov 12h 0.85 (0.042) |
  | 10.251.123.33 | 12.8% | 10 Nov 12h 0.96 (0.042) |
  | 10.251.107.50 | 9.5% | 11 Nov 05h 0.77 (0.024) |

  - These four nodes are involved in 24.7% of anomalous blocks (vs 4.2% of normal blocks). Their excess accounts for about 21% of all anomalies.
  - By type they are involved in: type 4 99.6%, type 0 72.5%, type 5 13.1%, type 3 1.7%, type 31 1.3%.
  - Write failures (types 3 and 31, 36.7% of anomalies) are not concentrated on any node.
  - In any hour the worst node is involved in only 2–24% of that hour's anomalies. Node-specific incidents sit on top of cluster-wide background.
- **Precursors.**
  - WARN volume is anti-correlated with anomaly onsets (r = −0.30 at lag 0). 6 of the 7 big episodes had zero normal-block WARN lines in the prior 30 minutes.
  - Normal-block write latency vs future anomaly rate: |r| ≤ 0.2 at lags of 0–60 min.
  - Persistence is the best cluster signal: the anomaly rate's autocorrelation at 10 minutes is 0.76.
  - One node-level lead exists: 10.251.123.33 had 43–62% of its replicas confirmed late (>120 s) from 11:00 to 11:40 on 10 Nov, before its anomalous share rose from 2% to 46% to 100% (11:30–12:10). That is about a 30–40 minute lead.
  - Pooled over all node × 10-minute bins this signal is weak: Spearman 0.11, against 0.36 for persistence.
  - **Best early signal found: deletion bursts.**
    - 4 of the 7 episode onsets come 1–10 min after a large burst of deletions.
    - The 15 min after a burst hold 10% of blocks but 38.9% of type-0 anomalies.
    - Caveat: every burst falls at a job boundary, so deletion load and the start of the next job cannot be separated.
- **Normal vs real spikes.**
  - The 42 burst minutes (up to 210,778 lines/min, 24.9% of all lines) are deletion storms (94.6% E23/E21) and are normal.
  - Yet 35.4% of anomaly-only events (mostly E20) occur inside those bursts.
- **Timing within a block.**
  - The anomaly-only event appears a median 4 s after allocation for type 31, 3 s for type 7 and 41 s for type 1.
  - For delete-time types it appears hours later: type 5 at 6,726 s, type 4 at 38,299 s, type 21 at 48,306 s.
  - About 34% of anomalous blocks use only templates common in normal blocks, so they are anomalous only by counts or missing events. The exact breakdown is in section 7, Q3.
  - Only 9 count vectors are shared between normal and anomalous blocks, covering 319 anomalies (1.9%). These are indistinguishable by counts alone.
- **Durations.** All are derived from 1-second timestamps.
  - Write latency (E22 to last E26), normal blocks: median 38 s, p90 58 s, p99 236 s.
  - Confirmation lag (E22 to a replica's E26), normal: median 38 s, p90 57 s, p99 165 s. Anomalous: p90 623 s.
  - Block size is 64 MiB in ~94% of lines.
  - There are no CPU, memory or response-time metrics.
- **Baselines** on 29 per-block event counts, chronological split (train on blocks before 2008-11-11 06:00):

  | Method | Precision | Recall | F1 |
  |---|---|---|---|
  | Unseen-in-normal count vector | 0.979 | 1.000 | 0.990 |
  | RandomForest | 0.999 | 0.998 | 0.998 |
  | LogisticRegression | | | 0.987 |
  | Anomaly-only template OR incomplete pipeline | | | 0.950 |
  | IsolationForest (unsupervised) | | | 0.50 |

  - The labels were made by hand-written rules over these same events, so the high scores are partly circular.
- **Early detection** (RandomForest seeing only events within T after allocation):

  | T | Precision | Recall |
  |---|---|---|
  | 5 s | 0.72 | 0.43 (types 3 and 31 at 85–100%) |
  | 1 min | 0.97 | 0.55 |
  | 1 h | 0.92 | 0.64 |
  | 6 h | 0.98 | 0.997 |

### Pitfalls
- Labels are per block, so group lines by block id first.
- WARN and "exception" are not labels.
- The workload phase drives the signals; there are no read phases in the last ~30% of the timeline. Use chronological splits and normalise by the number of blocks written.
- In E5 "Receiving block" lines, src == dest and that IP is the upstream sender, not the receiving node. Take node identity from the NameNode's E26 "blockMap updated: <node> is added to <blk>" lines (also E23/E28).
- Delete-time anomalies (types 5, 4, 21) only reveal themselves 2–13 h after the block is allocated. Labels therefore leak future events across any time split unless the label is limited to a horizon or boundary-crossing blocks are dropped.
- The GitHub 2k sample is a random sample of lines (1,994 different blocks in 2,000 lines), so traces cannot be rebuilt from it. Its template ids (E1–E14) differ from the full set's (E1–E29).

### Verdict

| Capability | Rating |
|---|---|
| Understand | strong |
| Detect | strong (canonical benchmark; caveat: almost too easy with supervision) |
| Correlate | medium |
| Predict | weak |
| Recommend | weak |

| Scenario | Verdict |
|---|---|
| Normal vs real spikes | yes |
| Root cause in one node | partial (DataNode level) |
| Response-time spike | weak proxy only (confirmation lag) |
| Increasing errors before failure | no |
| CPU/memory | no |

---

## 4. Dataset: BGL (Blue Gene/L supercomputer, LLNL)

### What it is
- 4,747,963 lines over 214.7 days (2005-06-03 to 2006-01-04).
- A hardware and system event log ("RAS" = reliability, availability, serviceability).
- 65,536 compute nodes and 1,024 I/O nodes. No requests or latencies.

### Line format
`- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected`

| Field | Example | Notes |
|---|---|---|
| Label | `-` | `-` = normal; otherwise one of 41 alert categories |
| Unix time | `1117838570` | UTC. Use this, because local time has a daylight-saving jump on 2005-10-30 |
| Date | `2005.06.03` | Redundant |
| Location | `R02-M1-N0-C:J12-U11` | Rack R02, midplane M1, node card N0, compute card J12, chip U11 |
| Local timestamp | `2005-06-03-15.42.50.363779` | Microsecond precision |
| Location again | `R02-M1-N0-C:J12-U11` | Repeated |
| Type | `RAS` | RAS or NULL |
| Component | `KERNEL` | KERNEL, APP, MMCS, DISCOVERY, HARDWARE, ... |
| Level | `INFO` | INFO, WARNING, SEVERE, ERROR, FATAL, FAILURE |
| Message | `instruction cache parity error corrected` | Free text |

- The location tree is the correlation structure: hardware that shares a parent shares failure causes.

### Labels
- Labels are per line: **348,460 alert lines (7.34%)** in 41 categories. KERNDTLB is 43.8% of alert lines, KERNSTOR 18.2%, APPSEV 14.2%.
- Every alert is FATAL or FAILURE, but only 41% of FATAL/FAILURE lines are alerts (crash dumps and user job errors make up the rest).
- **The label is essentially a keyword rule.** Giving each template its majority label reproduces the labels with F1 = 0.9998 (labels come from admin rules, per Oliner & Stearley, DSN 2007).

### Key findings
- **Storms dominate.**
  - 348k alert lines collapse to about 1,006 incidents (same category, 30-min gap) or 614 cross-category episodes.
  - The median incident is a single line, while 46 incidents hold 80.2% of alert lines.
  - **One chip, R30-M0-N9-C:J16-U01, produced 43.7% of all alert lines** in a 6.4-hour TLB-error storm, with no warning beforehand.
- **Volume is bursty and the regime changes.** The median hour has 13 lines and the busiest 160,082. June–July hold 61% of lines, and June alone holds 65% of alert lines.
- **Normal vs real spikes.**
  - 17 of the 20 busiest hours contain zero alerts; they are core dumps, alignment exceptions and diagnostic dumps.
  - A volume threshold as an alert detector gets 19–30% precision.
  - Real incidents are often a single line.
- **Root cause and correlation.**
  - **Hardware then software:** 76% of node-local "rts panic" incidents (KERNRTSP) follow a machine check (KERNMC) on the same node within 10 min, 167 cases.
  - **One cause, many symptoms:** a Lustre file-system outage on 2005-09-03 13:39 hit 1,016 I/O nodes across 127 of 128 midplanes in 85 min. A data-storage-interrupt storm on 2005-06-14 hit 22,528 compute nodes.
  - **Planned maintenance:** "PrepareForService" precedes 45–67% of link and power alert incidents, against 7.7% at random times. These alerts are expected side effects that a recommender should suppress or explain.
- **Prediction.**
  - **System-wide is about chance.** Predicting "alert in the next hour" from the previous hour's templates scores ROC-AUC 0.54. The best warning-like signals reach a lift of 2–4 but rarely fire. Memory-correction lines have a lift of only 1.24.
  - **Recurrence is the strongest signal.** After a single-node incident, the same node fails again within 24 h 39.3% of the time (32.8% within 1 h), against ~0.004% for a random node.
  - **Leakage trap:** same-node "precursors" have a median lead of 1.9 min, and 39% lead by under 1 minute, because they are crash-dump lines. Among fresh incidents only 6.2% have a real same-node precursor in the prior 6 h, against 3.1% at random times.
  - **Clean node-level example:** on R47-M1-N4-C:J17-U11, corrected memory errors climb from 55,152 to 333,360. The node then logs "Suppressing further CE interrupts" (2005-12-03 06:12), and a fatal TLB error follows at 07:57. That is about a 22 h lead from the first correction. A second example is R63-M1-NC-C:J06-U01.
- **Numeric signals.** There is no CPU, memory-usage, temperature reading or latency. Proxies:
  - corrected DDR memory error counts per node (the best degradation proxy)
  - cache and torus-link corrected-error counts
  - NFS retry back-off seconds
  - "program image too big" memory-limit violations
- **Baselines** on 5-minute windows of template counts, time split 60/40:

  | Task | Result |
  |---|---|
  | Detect alert windows | ROC-AUC 0.92 |
  | Rule "contains a template that was an alert in training" | precision 1.0, recall 0.70 |
  | Detect from non-alert lines only | ROC-AUC 0.83 |

  - The recall gap is drift: 16 alert templates first appear in the test period.

### Pitfalls
- Evaluate on incidents, not lines.
- Don't present template lookup as "AI detection".
- FATAL ≠ failure.
- Use a lead margin of at least 1–5 min to avoid leakage.
- Use time-based splits.
- Use `ts_unix`, not local time.

### Verdict

| Capability | Rating |
|---|---|
| Understand | strong |
| Correlate / root cause | strong |
| Detect | medium (labels are keyword-defined) |
| Recommend | medium (messages contain hints like "consider replacing the card"; recurrence supports "drain this node") |
| Predict | weak–medium (node-level only) |

| Scenario | Verdict |
|---|---|
| Normal vs real spikes | excellent |
| Root cause in one component | good |
| Increasing errors before failure | good (node-level, few clean cases) |
| CPU/memory | proxy only |
| Response time | not supported |

---

## 5. Dataset: OpenStack (CloudLab, failure injection)

### What it is
- 207,820 lines in 3 files:
  - normal1: 52,312 lines, 6.4 h
  - normal2: 137,074 lines, 20.8 h
  - abnormal: 18,434 lines, 2.3 h, recorded 2 days earlier
- May 2017, a single compute host.
- 3 services: nova-api (REST front door, 102,868 lines), nova-compute (builds VMs, 104,086), nova-scheduler (866).
- A synthetic loop creates, boots and deletes one VM about every 41.8 s: 2,069 VMs in total.
- 99 templates. The top 10 cover 66% of lines.

### Line format
`nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server [req-<uuid> <user> <project> - - -] 10.11.10.1 "GET /v2/<project>/servers/detail HTTP/1.1" status: 200 len: 1893 time: 0.2477829`

| Field | Notes |
|---|---|
| Source file | Gives the service |
| Timestamp | Millisecond resolution |
| Pid | Process id |
| Level | INFO / WARNING / ERROR / CRITICAL |
| Component | Python module |
| Request context | `req-` id, user, project |
| Message | API lines carry HTTP status, response bytes and **response time in seconds** |

### Labels
- `anomaly_labels.txt` lists **4 VM UUIDs**: 2% of the 198 VMs in the abnormal file, 112 lines, all INFO.
- No timestamps and no description of what was injected.

### Key findings
- **The injected anomaly is a slow boot.**
  - Spawn times of the labeled VMs: 41.81, 29.46, 50.72 and 31.27 s. Normal VMs: median 19.74 s, max 22.56 s over 1,869 VMs.
  - All the extra time is in one nova-compute phase, "Creating image → VM Started": 22.4–44.5 s against a normal max of 15.3 s.
- **The event sequence is unchanged.** All 4 labeled VMs follow the most common normal sequence of 28 events. Template- or sequence-only detection (DeepLog-style) scores AUC 0.50.
- **They are really 2 incidents** (21:07–21:09 and 21:42–21:47).
- **One unlabeled VM, d7d68893** (spawn 26.69 s, between two labeled VMs), is flagged by every timing rule. It is probably a missed label.
- **Cross-service trace.** Request id and VM id link nova-api and nova-compute exactly: 4,129 request ids appear in both services, and the api → compute hop takes 0.30 s at the median. nova-scheduler logs only a periodic sync with no ids, so an api → scheduler → compute trace is impossible.
- **Root cause in one service, symptom in another.** Three real cases:
  - **A. Labeled slow boots.**
    - nova-compute goes silent for 14.7–31.2 s (normal max 13.85 s over 29 h) while nova-api keeps logging.
    - Client polls per VM rise to 40–68 (normal max 30; r = 0.95 with spawn time).
    - API latency does **not** change: 262.9 vs 264.6 ms median.
  - **B. An unlabeled real outage inside the "normal" files.**
    - At 06:25 on both days, the identity service (Keystone) returned 503. nova-api logged ERROR, WARNING and CRITICAL, and the workload stopped: polling fell from 2,822/h to 1 call in the next 5.6 h.
    - A VM was left stranded (used_vcpus stays at 1).
    - Log files rotated in the same second; daily logrotate restarting the identity web server is a hypothesis.
    - The slowest API calls in the whole dataset (2.1–4.2 s) come right after the failure.
  - **C. Benign errors.** All 8 ERROR tracebacks (192 lines, 24 per traceback) are a race between VM deletion and a periodic image-cache task (17–46 ms after the deletion).
- **Response time.**
  - Distributions match between the normal and abnormal files (servers/detail KS p = 0.18, POST p = 0.38).
  - Spikes above 0.539 s are random tail noise (3.4 per active hour) and are not tied to the labels.
  - The duration that actually works is the compute operation time ("Took X seconds to spawn"), not the API `time:` field.
- **Precursors.**
  - There is no WARNING/ERROR ramp and no latency rise before the anomalies.
  - **In-flight early warning works:** alerting when "VM Started" is overdue (more than 15.3 s after "Creating image") fires 14–36 s before the build completes.
  - Thresholds learned on normal1 give 0 false alarms on 1,313 normal2 VMs.
- **Normal noise that looks alarming:**
  - 2,064 HTTP 404s on os-server-external-events (one per VM, normal)
  - 1,905 metadata 404s
  - the 8 benign tracebacks
  - 3,059 "Unknown base file" WARNINGs, a constant rate
- **Metrics.**
  - Exist: response time, response size, HTTP status, operation durations.
  - CPU and memory appear only as allocations (flat 512/2,560 MB, vcpus 0/1), not utilisation.
- **Baselines:**

  | Detector | Result |
  |---|---|
  | Severity rule | 0 of 4 found |
  | Template bigrams | AUC 0.50 |
  | Per-minute counts + IsolationForest | AUC 0.76 |
  | Timing rules | 4 of 4, 1 false positive (d7d68893) |
  | IsolationForest on timing features | AUC 1.00 |

  - With 4 positives (2 incidents), these metrics are very uncertain.

### Pitfalls
- Only 4 labels; report per incident.
- The "normal" files contain the 06:25 outage and 5.6 idle hours. Clean them before learning "normal".
- One traceback is 24 ERROR lines, so count events.
- The GitHub 2k sample (the first 2,000 lines of normal1) contains no anomalies.

### Verdict

| Capability | Rating |
|---|---|
| Understand | strong |
| Correlate api ↔ compute | strong |
| Detect timing anomalies | good, but a poor benchmark (tiny label set) |
| Recommend | some material (stuck boot phase → check hypervisor disk/image backend; identity outage → check the Keystone reload during logrotate, client retry, stranded VM cleanup) |
| Predict | weak (seconds ahead, in-flight only) |

| Scenario | Verdict |
|---|---|
| Normal vs real spikes | good |
| Root cause in one service | partial (cases A/B/C) |
| Response-time spike before outage | weak/negative |
| Increasing errors before failure | no |
| CPU/memory | no |

---

## 6. Capability × dataset matrix

| Brief item | HDFS_v1 | BGL | OpenStack |
|---|---|---|---|
| Understand logs | Strong | Strong | Strong |
| Detect anomalies | Strong (labels rule-made) | Medium (keyword labels) | Medium (timing works, only 4 labels) |
| Correlate events | Medium (block/IP/job ids, no hostname) | Strong (location tree) | Strong (request/VM ids, api↔compute) |
| Predict failures | Weak (in-trace; one node ~30–40 min) | Weak–medium (per node, recurrence) | Weak (seconds, in-flight) |
| Recommend actions | Weak | Medium | Medium (few cases) |
| Errors increasing before failure | No | Medium (node R47, 22 h) | No |
| CPU/memory rising | No | Weak (memory-error-count proxy) | No (allocations only) |
| Root cause in one service | Medium (one DataNode) | Strong | Medium |
| Response-time spike before outage | Weak (confirmation-lag proxy) | No | Weak (latency exists, doesn't rise) |
| Normal spikes vs real anomalies | Strong | Strong | Strong |

---

## 7. HDFS prediction design: answers to the six questions (final)

All numbers come from follow-up scripts `eda/hdfs/scripts/07a–07c` (outputs in `eda/hdfs/out/q*.csv`). The split counts were re-checked by the building agent.

### Q1. Do anomalous blocks cluster in time and on particular DataNodes?

Yes to both, but most anomalies are not tied to one node.

- **Time.**
  - Per-minute onset variance is 7.51× random.
  - The 120 worst minutes hold 27.6% of anomalies vs 12.4% of blocks.
  - 7 episodes (minutes with ≥39 onsets, merged when <30 min apart) cover 7.0% of the time and 16.6% of blocks, but **33.4% of anomalies** (5,616).
- **Nodes.**
  - The 4 outlier nodes are involved in 24.7% of anomalous blocks; the excess is about 21% of all anomalies.
  - Only 59 of 20,113 node × 10-min bins are "hot" (≥50% of the node's blocks anomalous), yet 21.2% of anomalous blocks have a replica in a hot bin.

### Q2. Do warning templates or write durations rise before a cluster, and by how many minutes?

**Mostly no.** Method:
- Signals are trailing 5-min averages (10 min per node).
- The baseline is the p95 of the same signal from 6 h to 61 min before onset.
- "Lead" means the signal stayed above baseline continuously up to onset.
- Chance rate: cluster signals exceed their baseline in 7–10% of active minutes.

| Onset | Type | Top node | WARN | Write latency | Late confirms (cluster) | Late confirms (node) | Node confirm latency |
|---|---|---|---|---|---|---|---|
| 11-09 20:47 | 21 | 106.10 | n/a | n/a | n/a | n/a | n/a |
| 11-09 23:53 | 31 | 106.10 | no | no | no | no | no |
| 11-10 01:06 | 3 | 106.10 | no | 1 min | no | no | no |
| 11-10 10:39 | 0 | 123.33 | no | no | no | 6 min | no |
| 11-10 21:11 | 5 | 107.196 | no | 12 min | 7 min | 7 min | 4 min |
| 11-11 04:44 | 0 | 107.50 | no | no | no | no | no |
| 11-11 06:56 | 5 | 107.50 | no | no | 2 min | 42 of 60 min above | 48 min (but the node had failed ~2 h earlier, so this is persistence) |

Node IPs drop the shared `10.251.` prefix. The first episode has no baseline (n/a) because the log starts at 20:35.

- **WARN never leads** (0 of 6).
- Write durations lead in 2 of 6 episodes; node late-confirmations lead in 3 of 6.
- **The strongest precursor is deletion bursts.**
  - 4 of 7 onsets come 1–10 min after one: 10:30 → 10:39, 21:01 → 21:11, 04:43 → 04:44, 06:52 → 06:56.
  - After 7 of 8 bursts followed by writes, the next 15 min have a higher anomaly rate (median 4.0% vs 2.2%) and more late confirmations (10.4% vs 2.7%).
  - Caveat: bursts sit at job boundaries, so they are confounded with the start of the next job.

### Q3. What share of anomalous blocks contain only normal templates in unusual counts?

| Definition of "normal template" | Anomalies using only these | Identical to a normal block's counts | Incomplete write | Extra or repeated events |
|---|---|---|---|---|
| Strict: in ≥1 normal training block (17 templates) | 12,993 (77.2%) | 319 (1.9%) | 2,950 (17.5%) | 9,724 (57.8%), mostly E20, then E21/E28/E27 |
| **Practical: in ≥0.1% of normal blocks** (14 templates; drops E20/E27/E28) | **5,694 (33.8%)** | 299 (1.8%) | 2,950 (17.5%), all type 3 | 2,445 (14.5%), mostly type 0 with extra E21/E6/E5/E26/E18/E16 |

- "Incomplete write" = fewer than 3 of E9, E11 or E26.
- Type 31 is excluded because E7 never appears in normal blocks; counting it, incomplete writes are 36.7% of all anomalies.

### Q4. Does each third of the 38.7 h contain enough anomalies for a time split?

**Equal thirds are unbalanced.** The boundaries fall at 2008-11-10 09:29:01 and 22:22:44.

| Third | Blocks | Anomalies | Rate | Episodes | Anomalies revealed only after the boundary |
|---|---|---|---|---|---|
| 1 | 108,047 | 5,350 | 4.95% | 3 | 2,257 (42%) |
| 2 | 150,364 | 4,370 | 2.91% | 2 | 250 |
| 3 | 316,650 | 7,118 | 2.25% | 2 | n/a |

- Type 4 is almost all in third 1 (1,226 of 1,240, the 10.251.106.10 incident); type 0 is nearly absent there.
- About 97% of third-1 normal traces end after the boundary, because later jobs delete the blocks.
- Reads (E3/E4) continue into the last third but stop after about 06:00 on 11 Nov.
- **Recommended split: cut in idle gaps at 2008-11-10 10:00 and 2008-11-11 01:00.**

  | Part | Blocks | Anomalies | Rate |
  |---|---|---|---|
  | 1 | 108,047 | 5,350 | 4.95% |
  | 2 | 178,016 | 4,759 | 2.67% |
  | 3 | 288,998 | 6,729 | 2.33% |

  - Each part has ≥2 episodes, types 5/31/3/0/1 and read phases.
  - Only 394 anomalies are revealed after the second boundary.
  - Type 4 exists only in part 1, so it cannot be tested.
  - Splitting at 11-11 06:00 instead leaves a test part with no E4 reads and 1 episode.
- **A censoring rule is mandatory.** Either limit the label to events within H hours of allocation, or drop training blocks whose trace crosses the boundary.

### Q5. Are the anomaly type labels in the download?

**Yes.**
- They are in `preprocessed/Event_traces.csv`, column `Type`. The `Type` column in `Event_occurrence_matrix.csv` is identical.
- 26 non-contiguous codes (no 2, 6, 14, 15, 26, 29). Counts: 5: 4,167; 31: 3,225; 3: 2,950; 0: 2,809; 4: 1,240; 1: 953; 21: 724; 7: 476; 12: 130; the other 17 codes have 1–45 each.
- Normal blocks have no Type. Success/Fail in those files equals Normal/Anomaly exactly.
- `anomaly_label.csv` and `HDFS.npz` carry no types.
- **No documentation** of the codes exists. Our meanings are read from each type's events.

### Q6. Is 1-second timestamp resolution enough for per-DataNode write duration?

| Measure (normal blocks) | n | Median | IQR | Share at 0–2 s |
|---|---|---|---|---|
| E22 allocation → that node's E26 confirmation, per replica | 1,677,282 | 38 s | 29–47 s | 1.52% |
| E5 → E9 receive duration (paired by thread id) | 1,394,913 | 36 s | 28–45 s | 2.06% |

- **Enough for slow-node episodes, not for ranking healthy nodes.**
- Across 202 nodes, median confirmation times span only 37–39 s (p5–p95), about the size of the ±1 s rounding.
- Slow nodes are obvious: 10.251.39.160 has a median of 77 s and 10.251.123.33 a median of 54 s.
- The 10.251.123.33 episode reached medians of 912–1,340 s.
- E5 → E9 cannot be attributed to the receiving node, because the IP is the sender. Use E22 → E26.

### Conclusion: does trouble build up per DataNode?

**Partly, but not enough to be the main target.**

- Once a node goes bad it stays bad: the chance that a hot bin is followed by another hot bin is 0.758, against 0.0006 otherwise.
- But there are only **6 sudden onsets** among 19,932 candidate node-bins. 4 of them fall in the same 10 minutes (11-11 04:40), right after the largest deletion burst, which points to a cluster trigger rather than independent node decay.
- Predicting the next 10 minutes for a node:
  - from the node's own anomaly share in the previous bin: AUC 0.71
  - from its late-confirmation share in the previous bin: **AUC 0.79** (about a 10-minute warning)
- Node-driven anomalies are only about 21% of the total.
- The largest groups (write failures, 36.7%, and delete errors, type 5) are spread across nodes. Write failures are caught within 5 s at the block level (85–100% recall for types 3 and 31).

### Draft protocol (for the planner to confirm)

**Main target: block-outcome early prediction.**
- **Unit:** one block.
- **Input:** only the events seen within T of allocation. Candidate T: 5 s, 60 s, 10 min.
- **Label:** loghub Normal/Anomaly. Training uses only blocks whose trace ends before the training boundary (censoring rule).
- **Splits:**
  - train: start → 2008-11-10 10:00
  - validation: → 2008-11-11 01:00
  - test: → end (the suggested split in Q4)
- **Metrics:**
  - precision and recall at a fixed alert budget (e.g., flag the top 3% of blocks, about the base rate)
  - recall per anomaly type
  - lead time = time from the alert to the block's first anomaly-only event (or to trace end)
  - per-episode recall
- **Naive baselines to beat:**
  1. "An anomaly-only template has appeared within T."
  2. "Pipeline incomplete at T" (fewer than 3 of E9/E11/E26).
  3. Random choice at the same budget.

**Secondary target: per-DataNode nowcast.**
- **Unit:** one node × 10-minute bin.
- **Target:** whether the next bin is hot (≥50% of the node's blocks anomalous), or the node's anomaly share in the next bin.
- **Features:**
  - persistence (the node's anomaly share in the current bin)
  - late-confirmation share
  - deletion-burst indicator
- **Baseline:** persistence.
- **Evaluation:** only about 6 onsets and 7 episodes, so present the onsets as case studies rather than claiming statistical results.

---

## 8. Open decisions for planning

1. **Which dataset carries which part of the demo.** The building agent suggests:
   - HDFS: detection and "explain what is missing from this trace"
   - BGL: location-aware root cause, storm de-duplication, normal-vs-real, node-health / recurrence prediction
   - OpenStack: cross-service tracing, timing anomalies, in-flight early warning
   - If one must be cut, BGL + OpenStack cover the most scenarios.
2. **How to handle the CPU/memory scenario.**
   - A: show real proxy signals (BGL corrected-memory-error counts, OpenStack durations) and say they are proxies.
   - B: add a synthetic metric stream aligned to real incidents, clearly labeled synthetic.
   - The building agent suggests A first, and B only if a literal CPU chart is required.
3. **Evaluation rules.** Score per incident or per window, never per line. Use time-based splits. Apply a lead margin to avoid leakage. Disclose that the labels come from rules (HDFS and BGL).
4. **The prediction target for HDFS** (section 7). The recommendation is block-outcome early prediction as the main target, plus a per-node nowcast as a case study. Still to confirm: horizon T, alert budget and censoring rule.

---

## 9. What exists on disk (building agent's machine)

All under the project root:

- **Parsed data in `data/processed/`:**
  - `HDFS_v1.parquet`: one row per line, with template id and block id.
  - `HDFS_v1_blocks.parquet`: one row per block, with label, type, E1–E29 counts, times, job, node and write latency.
  - `HDFS_v1_block_events.parquet`: event sequences.
  - `BGL.parquet`: 4.7M rows with UTC time, node, rack/midplane/nodecard, level, template id and alert label.
  - `OpenStack.parquet`: 207,820 rows × 36 columns, including service, request/VM ids, HTTP status, response time, durations and label.
  - `Hadoop.parquet` was also produced, but Hadoop is out of scope.
- **Per dataset in `eda/hdfs/`, `eda/bgl/` and `eda/openstack_hadoop/`:** a `FINDINGS.md` with every number, a `scripts/` folder (re-runnable), `figures/` (6 PNGs each) and `out/` (CSVs, for example BGL incident tables).
- **Raw data:** `data/raw/` holds the full downloads; `data/loghub/` holds the GitHub repo with the 2k samples.
- **Python:** `.venv/` with pandas, scikit-learn, scipy, statsmodels, duckdb, pyarrow and drain3. The system Python 3.12 also has pandas, scikit-learn and matplotlib.
- **Team explainer page:** https://claude.ai/artifact/JS5SB86ph5FUDQ7CGJnLG4 (currently private to its owner).


---

# (B) Detailed report: HDFS_v1

# HDFS_v1: exploratory data analysis for LogPulse

Dataset: loghub HDFS_v1 (Xu et al., SOSP 2009), file `data/raw/HDFS_v1/HDFS.log` plus `preprocessed/`. Every number below was computed by the scripts in `eda/hdfs/scripts/`; the full output is in `eda/hdfs/out/*.log`.

### 0. TL;DR
- **11,175,629 lines over 38.7 h.** One NameNode and 203 DataNodes are merged into a single time-sorted file. 29 event templates cover 100% of lines, and the top 8 cover 95%.
- **Only INFO (96.75%) and WARN (3.25%) exist; there are no ERROR or FATAL lines.** 98% of WARN lines are one mostly harmless message.
- **Labels are per block, not per line.** There are 575,061 blocks and 16,838 of them are anomalous (2.93%). Each block is a group of about 19 lines spread over minutes to hours.
- **Key lesson:** 51.8% of anomalous blocks contain no WARN line, and 22.6% of normal blocks do contain one. "WARN means anomaly" gives precision 0.06 and recall 0.48. Anomalies are a wrong shape of the event sequence (events missing or extra), not error keywords.
- **Anomalies cluster in time** (7.5 times the variance random placement would give) and arrive in episodes of a given type. Some episodes come from one bad datanode: 10.251.106.10 had 58–95% of its blocks anomalous per hour on 9–10 Nov, against about 3% for a typical node, and wrote 96.7% of one anomaly-only message.
- **No useful cluster-wide precursor.** WARN does not rise before anomaly episodes; it is anti-correlated with them. Volume spikes of up to 210k lines/min are normal deletion storms.
- **Detection is easy once traces are grouped by block.** A RandomForest on per-block counts reaches F1 0.998, and "count vector never seen in a normal block" reaches 0.99. The labels come from hand-written rules over the same events, so this is partly circular.
- **No CPU, memory, latency or response-time metrics.** The only proxies are durations computed from 1-second timestamps, plus block sizes.

### 1. What this dataset is
HDFS stores files as **blocks** of 64 MiB (ids like `blk_-1608999687919862906`). Each block is stored as 3 copies (**replicas**) on 3 **DataNodes** (storage machines). The **NameNode** is the master that tracks where each replica lives.

Life of one block in the log:
1. **Allocate** (E22).
2. **Write pipeline** through 3 datanodes: client, then datanode 1, then 2, then 3. Each logs E5 "Receiving", E9 "Received … of size" and E11 "PacketResponder … terminating".
3. **NameNode confirms** each replica (E26 "blockMap updated").
4. Optional **reads** (E3, and the often-harmless WARN E4).
5. Optional **re-replication** (E25, E18, E16, E6).
6. **Delete** (E23 at the NameNode, E21 at each datanode).

All lines that mention one block id form that block's **trace**, and the Normal/Anomaly label belongs to the trace.

The workload is a MapReduce benchmark: random-writer and sort jobs, with output directories such as `rand`, `sortrand`, `randtxt2`, `rand4`. There are 25 jobs under two JobTracker sessions (`job_200811092030_*`, `job_200811101024_*`). 99.98% of blocks are task outputs (`part-*` files).

### 2. Anatomy of a line
`081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010`

| field | value | meaning |
|---|---|---|
| date | 081109 | YYMMDD |
| time | 203518 | HHMMSS, 1-second resolution |
| pid | 143 | actually a thread id. Not unique across machines (pid 19 appears with both NameNode and DataNode components) |
| level | INFO | only INFO or WARN exist |
| component | dfs.DataNode$DataXceiver | Java class. FSNamesystem = NameNode; DataNode\*, FSDataset, DataBlockScanner = datanodes |
| content | free text | template plus variables |

A **template** (event type) is the fixed text a code line prints, for example E5 `Receiving block <*> src: <*> dest: <*>`. **Variables** are the parts that change: block ids, IP:port, sizes, paths. Replacing every line by its template id turns 11M text lines into sequences over 29 symbols.

My parser reproduces loghub's `Event_occurrence_matrix.csv` for 100% of blocks, and the event sequences are identical on a 3,000-block sample.

There is **no hostname field**. Node identity exists only as IPs inside the message text.

### 3. Scale and time
| metric | value |
|---|---|
| lines | 11,175,629 |
| span | 38.69 h (2,322 minutes) |
| file sorted by time | yes |
| gaps over 60 s | none (minimum 4 lines/min) |
| lines per minute | median 1,642; mean 4,813; p99 48,522; max 210,778 (2008-11-11 04:43) |
| burst minutes (more than median + 5·MAD = 13,358/min) | 42 minutes holding 24.9% of lines |

The volume follows the job schedule (fig1): write phases of about 8k lines/min, idle periods, and tall short spikes. The spikes are deletion storms: 94.6% of the lines in burst minutes are E23/E21.

### 4. Components and levels
| component | lines | % | WARN lines |
|---|---|---|---|
| FSNamesystem (NameNode) | 3,700,245 | 33.11 | 975 |
| DataNode$PacketResponder | 3,413,350 | 30.54 | 0 |
| DataNode$DataXceiver | 2,518,678 | 22.54 | 356,207 |
| FSDataset | 1,407,597 | 12.60 | 5,545 |
| DataBlockScanner | 120,046 | 1.07 | 10 |
| DataNode / DataTransfer / BlockReceiver / PendingReplicationMonitor | 7,002 / 6,946 / 1,718 / 47 | under 0.1 each | 0 / 9 / 0 / 47 |

INFO is 10,812,836 lines (96.75%) and WARN 362,793 (3.25%); ERROR and FATAL are 0.

**E4 "Got exception while serving"** accounts for 98.2% of WARN lines and appears in 22.6% of normal blocks. Its share of reads is a flat ~45% on every node (p5–p95: 0.44–0.47), so it is systematic, harmless read noise. Some real failures are logged at **INFO**: E7 "writeBlock … received exception IOException" and E14 "Exception in receiveBlock".

### 5. Templates
29 templates are used. loghub's list also has an E30, which never occurs. See fig2 (log scale).

| id | lines | % | level | meaning |
|---|---|---|---|---|
| E5 | 1,723,232 | 15.42 | INFO | Receiving block (replica write starts) |
| E26 | 1,719,741 | 15.39 | INFO | blockMap updated (NameNode confirms replica) |
| E11 | 1,706,679 | 15.27 | INFO | PacketResponder terminating |
| E9 | 1,706,514 | 15.27 | INFO | Received block of size |
| E21 | 1,402,047 | 12.55 | INFO | Deleting block file |
| E23 | 1,396,174 | 12.49 | INFO | delete: added to invalidSet |
| E22 | 575,061 | 5.15 | INFO | allocateBlock (exactly 1 per block) |
| E3 | 428,726 | 3.84 | INFO | Served block |
| E4 | 356,207 | 3.19 | WARN | Got exception while serving |
| E2 | 120,036 | 1.07 | INFO | Verification succeeded |
| E6, E18, E25, E16 | about 7,000 each | 0.06 | INFO | re-replication |
| E20 | 5,545 | 0.05 | WARN | Unexpected error trying to delete block … not found in volumeMap |
| E7 | 3,416 | 0.03 | INFO | writeBlock received exception (3,226 of them "Could not read from stream") |
| E13 | 1,464 | | INFO | Receiving empty packet |
| E28 | 1,288 | | INFO | addStoredBlock … does not belong to any file |
| E27 | 975 | | WARN | Redundant addStoredBlock |
| 10 more | 4–155 each | | | rare exception, timeout and recovery messages |

8 templates hold 95% of lines, and 13 templates have fewer than 2,000 lines each; the rare ones carry the information. Regex masking alone (block ids, IPs, paths and numbers replaced) on a 500k-line sample gives 37 forms. These are the same templates, split further by variable-length IP lists.

### 6. Labels: what an anomaly looks like
| metric | value |
|---|---|
| blocks | 575,061 |
| anomalous | 16,838 (2.928%) |
| lines in anomalous blocks | 288,250 (2.58%) |
| lines per block, normal | median 19 (p5–p95: 13–28) |
| lines per block, anomaly | median 20, p25 = 4, minimum 2 |
| loghub `Latency` column | equals first-to-last-line duration in 100% of blocks (block lifetime) |

**Normal blocks are very uniform.**
- 53.8% have exactly `E22×1 E5×3 E11×3 E9×3 E26×3 E23×3 E21×3`.
- 17.3% have the same without the deletes.
- There are 212 distinct count vectors for normal blocks and 386 for anomalies. Only 9 are shared, covering 319 anomalies (1.9%).

**WARN vs label:**

| | no WARN | at least one WARN |
|---|---|---|
| Normal | 432,103 | 126,120 (22.6%) |
| Anomaly | 8,718 (51.8%) | 8,120 |

| rule | precision | recall |
|---|---|---|
| any WARN line | 0.060 | 0.482 |
| any line with "exception" | 0.049 | 0.385 |
| any WARN other than E4 | 0.965 | 0.364 |

**Discriminative templates** (share of blocks containing each, by label):

| template | normal | anomaly | P(anomaly given present) |
|---|---|---|---|
| E9/E26/E11 (write completed) | 100% | 63% | 0.019 (it is their absence that signals anomaly) |
| E20 | 0.04% | 30.4% | 0.959 |
| E7 | 0% | 19.6% | 1.000 |
| E25/E18/E16/E6 | 0.3% | about 20.6% | 0.66 |
| E28 | 0% | 7.4% | 0.990 |
| E27 | 0% | 5.8% | 0.997 |
| E4 | 22.6% | 18.9% | 0.025 |

The full table is `out/template_presence_by_label.csv`. About 37% of anomalies lack E9/E11/E26 entirely: the write never finished, and no WARN was logged. 37.2% of anomalies have fewer E26 confirmations than E5 receive events, which never happens in normal blocks.

**Anomaly types.** The `Type` codes come from `Event_traces.csv` (26 codes). Their meaning is undocumented; the descriptions are my reading of each type's events.

| type | blocks | % with no WARN | signature |
|---|---|---|---|
| 5 | 4,167 | 0 | normal write and delete, then E20 delete error |
| 31 | 3,225 | 100 | E22, E5×2, E7: write IOException (INFO), then silence |
| 3 | 2,950 | 100 | E22, E5×1, then nothing |
| 0 | 2,809 | 55 | re-replication (replica not confirmed in time) |
| 4 | 1,240 | 36 | E28: a node reports a replica of an already-deleted file |
| 1 | 953 | 0 | E27 redundant addStoredBlock |
| 21 | 724 | 0 | E20 plus many reads |
| 7 | 476 | 98 | E13 empty packet |
| 12 | 130 | 0 | E20, some with re-replication |
| 17 other codes | 164 total | | rare combinations |

**Example lines**

Normal block (abbreviated from 19 lines):
```
081109 213518 2384 INFO dfs.DataNode$DataXceiver: Receiving block blk_4968804504756477033 src: /10.251.107.19:41207 dest: /10.251.107.19:50010
081109 213518 29 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/root/rand/_temporary/_task_200811092030_0001_m_001943_1/part-01943. blk_4968804504756477033
081109 213533 2385 INFO dfs.DataNode$PacketResponder: Received block blk_4968804504756477033 of size 67108864 from /10.251.107.19
081109 213533 29 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.31.160:50010 is added to blk_4968804504756477033 size 67108864
081109 213817 18 INFO dfs.FSDataset: Deleting block blk_4968804504756477033 file /mnt/hadoop/dfs/data/current/subdir41/blk_4968804504756477033
```

Anomaly, type 31 (the complete trace, all INFO):
```
081110 145530 12695 INFO dfs.DataNode$DataXceiver: Receiving block blk_7731761066800768770 src: /10.251.107.98:39212 dest: /10.251.107.98:50010
081110 145530 34 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/root/sortrand2/_temporary/_task_200811101024_0003_r_000213_0/part-00213. blk_7731761066800768770
081110 145531 12620 INFO dfs.DataNode$DataXceiver: Receiving block blk_7731761066800768770 src: /10.251.107.98:45122 dest: /10.251.107.98:50010
081110 145534 12695 INFO dfs.DataNode$DataXceiver: writeBlock blk_7731761066800768770 received exception java.io.IOException: Could not read from stream
```

Anomaly, type 4 (the node reports the replica 15 minutes after the delete):
```
081110 103141 30 INFO dfs.FSNamesystem: BLOCK* NameSystem.delete: blk_4502923655959732222 is added to invalidSet of 10.251.106.10:50010
081110 104629 27 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: addStoredBlock request received for blk_4502923655959732222 on 10.251.106.10:50010 size 67108864 But it does not belong to any file.
```

### 7. Temporal patterns (fig3, fig5 right)
- **Clustering.**
  - Per-minute anomaly onsets have 7.5 times the variance random placement would give.
  - The 120 worst minutes hold 27.6% of anomalies but only 12.4% of blocks.
  - The 10-minute anomaly rate ranges from 0% to 10% (median 2.0%, p90 5.5%).
  - Large jobs range from 1.0% to 6.1% (`out/jobs.csv`).
- **Types co-occur.** Types 3 and 31 correlate at Spearman 0.97 per 10 minutes, so they are the same incidents. Type 4 is separate (r 0.22–0.38 with the others).
- **Persistence.** The anomaly rate's autocorrelation at 10 minutes is 0.76, the best usable "predictive" signal (nowcasting).
- **No WARN precursor.**
  - WARN lines from normal blocks against anomaly onsets: r = −0.30 at lag 0. The peak (+0.17) comes when WARN *follows* anomalies by 60 minutes, because reads happen in a different job phase.
  - In 6 of the 7 big episodes there were zero normal-block WARN lines in the preceding 30 minutes (`out/anomaly_episodes.csv`).
  - Against the anomaly *rate*: WARN and normal-block write latency stay at |r| ≤ 0.2 for lags of 0–60 minutes; total volume is negative (down to −0.43 at 20–30 minutes).
  - Raw volume against anomaly *counts* gives r = 0.375 at a 6-minute lead, but that is only the workload effect.
- **Normal spikes vs anomalies.** The 42 burst minutes (deletion storms, 24.9% of lines) contain 2.37% anomalous-block lines, against 2.65% outside. Yet 35.4% of anomaly-only events (mostly E20) occur inside them.
- **Timing inside a block.**
  - 66% of anomalous blocks contain an anomaly-only template.
  - Its first occurrence comes a median 4 s after allocation for type 31, 3 s for type 7 and 41 s for type 1.
  - It comes hours later for delete-time types: type 5 at 6,726 s, type 4 at 38,299 s, type 21 at 48,306 s.

### 8. Correlation keys and root cause (fig5 left, fig6)
| key | coverage | links |
|---|---|---|
| block id | 100% of lines (exactly 1 distinct block per line) | NameNode and DataNode events; label join |
| IP:port | 203 IPs; 50010 is the datanode port; about 28k ephemeral ports | node of a replica. Use E26/E23/E28. In E5, src == dest in 100% of lines, and normal blocks show only 2 IPs against 3 replicas, so E5 is unreliable |
| pid (thread id) | 27,799 distinct; most are short-lived threads (median 256 lines); low pids such as 13–35 are long-lived | the pair (block, pid) links E7 (no IP in its text) to its E5 line, and so to a node, for 100% of E7 lines |
| job id | every allocateBlock path | 25 jobs |
| hostname | absent | |

**Outlier datanodes.** The result holds whether nodes come from E5, E26 or both. The table uses the E26 definition; the median node rate is 1.7%.

| node | anomaly rate | z | type | evidence |
|---|---|---|---|---|
| 10.251.106.10 | 18.3% | 81 | 4 | reports 1,246 of the 1,288 E28 lines (96.7%); involved in 64% of type-4 anomalies; 58–95% of its blocks anomalous per hour from 20:00 on 9 Nov to 02:00 on 10 Nov (median node 2.4–3.8%) |
| 10.251.39.160 | 20.4% | 80 | 0 | 92% of its blocks anomalous at 2008-11-11 07:00 |
| 10.251.123.33 | 12.8% | 46 | 0 | 98% at 2008-11-10 12:00 |
| 10.251.107.50 | 9.5% | 34 | 0 | 77% at 2008-11-11 05:00; went from 3% to 77% to 100% within 20 minutes |

Per hour, the worst node is involved in only 2–24% of that hour's anomalies. The anomalous blocks of a 10-minute episode touch 118–168 distinct first-hop nodes, so node-specific incidents sit on top of cluster-wide background. 46.6% of type-0 anomalies involve at least one of the four nodes.

**Confirmation lag**, a response-time proxy (time from E22 to a replica's E26):
- Normal: median 38 s, p90 57 s, p99 165 s. Anomalous: p90 623 s.
- Node 10.251.123.33 had 43–62% of its replicas confirmed late (over 120 s) from 11:00 to 11:40 on 10 Nov, while the cluster median was 0%. The share of its blocks labelled anomalous then rose from 2% to 46% to 100% (11:30 to 12:10), a lead of about 30–40 minutes.
- Pooled over all node×10-minute bins the signal is weak: Spearman(slow now, anomaly share next) = 0.11, against 0.36 for persistence. Bins with over 50% slow confirmations (136 of them) have a median next-bin anomaly share of 4.0%, against 1.1% for all bins.

### 9. Numeric signals
- **Block size:** 67,108,864 bytes (64 MiB) in about 94% of E9/E26 lines.
- **PacketResponder index** 0/1/2: the position in the write pipeline, about 569k each.
- **Ports:** identifiers, not measurements.
- **Timeouts and offsets:** a few dozen to 65 lines.
- **Derived durations:**
  - Block lifetime: normal median 7,303 s. This is lifetime, not response time.
  - Write latency (E22 to last E26): normal median 38 s, p90 58 s, p99 236 s.
  - Per-node confirmation lag (§8).
- **No CPU, memory, disk or response-time metrics exist.**

### 10. Baselines
Features are the 29 per-block counts (`05_baseline.py`). The chronological split trains on blocks started before 2008-11-11 06:00.

| method | random split P / R / F1 | chronological split P / R / F1 |
|---|---|---|
| any WARN | 0.061 / 0.484 / 0.109 | 1.000 / 0.446 / 0.617 \* |
| anomaly-only template (from train) | 0.978 / 0.672 / 0.796 | 1.000 / 0.721 / 0.838 |
| … OR incomplete pipeline (E9, E11 or E26 < 3) | 0.982 / 0.843 / 0.907 | 1.000 / 0.904 / 0.950 |
| count vector unseen among normal train blocks | 0.995 / 0.981 / 0.988 | 0.979 / 1.000 / 0.990 |
| IsolationForest | 0.803 / 0.580 / 0.674 | 0.445 / 0.576 / 0.502 |
| LogisticRegression | 0.954 / 0.999 / 0.976 | 0.978 / 0.996 / 0.987 |
| RandomForest | 0.996 / 1.000 / 0.998 | 0.999 / 0.998 / 0.998 |

\* There are no read phases in the last 30% of the timeline, so the E4 noise disappears and "any WARN" looks precise. The noise depends on the workload phase.

**Early detection** (RandomForest using only events seen within T after allocation; fig4 right):

| T | lines seen | precision | recall |
|---|---|---|---|
| 5 s | 21.8% | 0.72 | 0.43 (types 3 and 31 at 85–100%) |
| 1 min | 63.5% | 0.97 | 0.55 |
| 1 h | 73.2% | 0.92 | 0.64 (type 0 at 0.49, type 5 at 0.15) |
| 6 h | 85.5% | 0.98 | 0.997 |

### 11. Verdict for LogPulse
**Capabilities:**

| capability | rating | why |
|---|---|---|
| Understand | strong | clean and fully templated; parser validated |
| Detect | strong (the canonical benchmark) | sequence and shape anomalies; caveat: almost too easy with supervision |
| Correlate | medium | block id, IPs, pid and job id link events; no hostname; 2 roles; 1-s timestamps |
| Predict | weak | no failure or outage events; no WARN precursor; only within-trace early detection, persistence (0.76) and one node-level latency lead |
| Recommend | weak / indirect | no action ground truth |

**Scenarios:**

| scenario | verdict |
|---|---|
| Increasing errors before a failure | **No** (no ERROR level, no failure events) |
| CPU/memory rising before degradation | **No** (no metrics) |
| Root cause in one service | **Partially**, at datanode level (10.251.106.10 etc.) |
| Response-time spike before an outage | **Weak proxy** (confirmation lag) |
| Normal spike vs anomaly | **Yes** (deletion storms; harmless E4 WARNs) |

**Pitfalls:**
1. Labels are per block; group by `block_id`.
2. WARN and "exception" are not labels.
3. Labels come from rules, so results are partly circular. Do not use `Type` or `Latency` as features.
4. There is no hostname, and E5 IPs are unreliable.
5. 1-second timestamps.
6. Workload phases drive the signals; use chronological splits and normalise by blocks written.
7. The 2k sample is a random sample of lines (1,994 blocks in 2,000 lines), so no traces can be rebuilt. Its template ids (E1–E14) do **not** match the full dataset's (E1–E29).

**Recommended use:** the main dataset for the detect and understand agents (explain which expected events are missing or extra), plus the normal-spike, keywords-mislead and node root-cause demos. Pair it with a metrics or failure dataset for the other scenarios.

### 12. Files
- `data/processed/HDFS_v1.parquet`: one row per line (columns: line_id, timestamp, pid, level, component, content, block_id, n_blocks, template_id). n_blocks is 2 for E21 lines whose path repeats the id.
- `data/processed/HDFS_v1_block_events.parquet`: the sequence view.
- `data/processed/HDFS_v1_blocks.parquet`: one row per block.
- Scripts in `eda/hdfs/scripts/`: 01_parse, 02_overview, 03_blocks, 04_time_nodes, 04b_node_deepdive, 04c_confirm_latency, 05_baseline, 06_examples (plus 00_sample_peek for the 2k sample).
- Figures in `eda/hdfs/figures/`: fig1_volume_per_minute, fig2_template_frequency, fig3_anomaly_timeline, fig4_template_presence_and_early_detection, fig5_nodes_and_precursors, fig6_suspicious_datanodes.


---

# (C) Detailed report: BGL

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


---

# (D) Detailed report: OpenStack

# OpenStack (loghub) - EDA findings for LogPulse

Scope: OpenStack only. Every number below was computed by the scripts in `scripts/` on the full raw files in `data/raw/OpenStack/`. Reproduce with (run from `eda/openstack_hadoop/`):

```
python3 -P scripts/parse_openstack.py /home/sinha/code/bosch/data/raw/OpenStack /home/sinha/code/bosch/data/loghub/OpenStack /home/sinha/code/bosch/data/processed/OpenStack.parquet
python3 -P scripts/eda_openstack.py   /home/sinha/code/bosch/data/processed/OpenStack.parquet figures
```

**Short version.** The data is a lab loop on one compute host: create a VM, wait for it to boot, delete it, repeat every ~42 s. That gives about 24 h of active workload (29.5 h of logs). The "anomalies" are only **4 VMs that booted slowly**. They produce **no errors or warnings, and no unusual event sequence**. They show up only as **timing**: a longer "Creating image -> VM Started" phase in nova-compute. That slowdown has visible knock-on effects in another service (nova-api gets more client polling). The "normal" files also contain an **unlabeled real incident**: an identity-service failure at 06:25 that stopped the whole workload. The data is very good for latency- and silence-based detection and for cross-service tracing. It is weak for "predict before failure" and has almost no labels.

---

## 0. Log vocabulary in 60 seconds

| Term | Meaning here |
|---|---|
| **log line / event** | One timestamped message written by a program. |
| **service** | Which OpenStack program wrote it: `nova-api` (the REST front door), `nova-compute` (the agent on the hypervisor host that actually builds VMs), `nova-scheduler` (picks a host). |
| **component / logger** | The Python module inside the service, e.g. `nova.compute.claims`. |
| **level** | Severity chosen by the developer: INFO < WARNING < ERROR < CRITICAL. Severity is *not* the same as "something is wrong" (see section 8). |
| **template** | The fixed text of a message with variable parts masked, e.g. `[instance: <*>] Took <*> seconds to spawn the instance`. Thousands of lines collapse into ~100 templates. |
| **request id (`req-...`)** | A UUID that OpenStack attaches to everything done on behalf of one API call. It is the main **correlation key** across services. |
| **instance id** | The UUID of a VM. The second correlation key, and the unit that the labels use. |

---

## 1. Format: one raw line, field by field

```
nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server [req-38101a0b-2096-447d-96ea-a692162415ae 113d3a99c3da401fbd62cc2caa5b96d2 54fadb412c4e40cdbaed9335e4c35a9e - - -] 10.11.10.1 "GET /v2/54fadb412c4e40cdbaed9335e4c35a9e/servers/detail HTTP/1.1" status: 200 len: 1893 time: 0.2477829
```

| # | Field | Example | Meaning |
|---|---|---|---|
| 1 | Log record (source file) | `nova-api.log.1.2017-05-16_13:53:08` | Which service log the line came from. The prefix before `.log` is the **service**. A change from `.log.1` to `.log` marks a **log rotation** (this matters in section 6, case B). |
| 2-3 | Date, time | `2017-05-16 00:00:00.008` | Millisecond resolution. Local time. The hourly usage audit is logged 6 h ahead of the period it covers, so the clock is UTC-6. |
| 4 | PID | `25746` | Process id. nova-api has 22 worker PIDs. nova-compute and nova-scheduler have 1 each. |
| 5 | Level | `INFO` | INFO 204,506 / WARNING 3,118 / ERROR 194 / CRITICAL 2 lines. |
| 6 | Component | `nova.osapi_compute.wsgi.server` | Python logger name. |
| 7 | Request context `[...]` | `[req-<uuid> <user> <tenant> - - -]` | `req-` id + user id + project id (+3 unused domain fields). `[req-... - - - - -]` = a periodic/system task. `[-]` = no context. |
| 8 | Content | `10.11.10.1 "GET ..." status: 200 len: 1893 time: 0.2477829` | Free text. For API access lines it holds the client IP, HTTP method and path, **status code**, **response size in bytes (`len`)** and **response time in seconds (`time`)**. |

Other content families: `[instance: <uuid>] Took 19.73 seconds to spawn the instance on the hypervisor.` (nova-compute timings), claims (`Attempting claim: memory 2048 MB, disk 20 GB, vcpus 1 CPU`), the resource tracker (`Final resource view: ... used_ram=2560MB ... used_vcpus=1`), and Python tracebacks (one ERROR line per traceback line).

Parsing: one regex handles 207,820/207,820 lines (the context bracket and the content are optional). Output: `data/processed/OpenStack.parquet` (207,820 rows x 36 columns). It holds `split, service, ts, level, component, req_id, user_id, tenant_id, instance_id, template_id, template, loghub_event_id, http_method, http_path, http_status, resp_len, resp_time_s, took_s/took_what, claim_*, host_used_*, sync_*, is_anomalous_instance`. 27.8% of lines carry an instance id and 92.5% carry a request id.

The loghub 2k sample (`data/loghub/OpenStack/OpenStack_2k.log`) is the first 2,000 lines of `openstack_normal1.log`: about 15 minutes, 1,969 INFO + 31 WARNING, no ERROR and no labeled VM. Use it only to learn the format, never for anomaly work.

---

## 2. Scale, time span, services, levels

| File (split) | Lines | Span | Lines/min | nova-api | nova-compute | nova-scheduler | WARNING | ERROR | CRITICAL |
|---|---|---|---|---|---|---|---|---|---|
| normal1 | 52,312 | 2017-05-16 00:00 -> 06:25 (6.42 h) | 136 | 27,739 | 24,384 | 189 | 855 | 25 | 1 |
| normal2 | 137,074 | 2017-05-16 15:15 -> 05-17 12:02 (20.78 h) | 110 | 65,321 | 71,143 | 610 | 1,988 | 169 | 1 |
| abnormal | 18,434 | 2017-05-14 19:39 -> 21:56 (2.29 h) | 134 | 9,808 | 8,559 | 67 | 275 | **0** | **0** |

- **One compute host only** (`cp-1.slowvm1.tcloud-pg0.utah.cloudlab.us`) and three nova services. Keystone (identity), Neutron (network), Glance (images) and libvirt do not have their own logs. They appear only indirectly, as clients or error messages inside nova logs.
- **The workload is a synthetic loop with one VM alive at a time.** A new `POST /servers` arrives every 41.8 s (median, all splits). A healthy VM goes: POST -> claim on compute 0.3 s later -> "Creating image" -> VM Started ~13 s later -> network plugged ~6.6 s later -> spawned (~19.8 s in total) -> ~7.5 s idle -> DELETE -> destroyed in ~1 s -> "VM Stopped" ~15.3 s after the DELETE. A client polls `GET /servers/detail` all the time (median gap 1.2 s), and booting guests call the metadata API.
- The abnormal file is dated **two days before** the normal files. All files are time-ordered.
- Volume is flat while the workload runs (Fig. 1). In normal2 it collapses at 05-17 06:25 (section 6, case B).
- **Errors are rare and come from only two sources** (all in normal files): 8 image-cache tracebacks in nova-compute (8 x 24 lines = 192 ERROR lines) and 2 identity failures in nova-api (each 1 ERROR + 1 WARNING + 1 CRITICAL line). If you collapse multi-line tracebacks, **196 ERROR/CRITICAL lines become 12 events**. Count events, not lines.
- WARNINGs are almost all one benign periodic message, `Unknown base file: /var/lib/nova/instances/_base/...`: 3,059 of 3,118, all from nova-compute. The median is about 116-135 WARNING lines per hour in every split, so WARNING volume carries no signal.

| Level per hour | nova-api | nova-compute |
|---|---|---|
| normal1 WARNING / ERROR / CRITICAL | 0.16 / 0.16 / 0.16 | 133.1 / 3.74 / 0 |
| normal2 WARNING / ERROR / CRITICAL | 0.05 / 0.05 / 0.05 | 95.6 / 8.09 / 0 (diluted by 5.6 idle h) |
| abnormal WARNING / ERROR / CRITICAL | 0 / 0 / 0 | 120.1 / 0 / 0 |

![Fig 1](figures/os_volume_by_service.png)
*Fig. 1 - Lines per 5 min per service. Dashed: minutes with ERROR/CRITICAL lines (normal files only). Orange bands: the 4 labeled VMs, which produce no visible volume change.*

---

## 3. Templates: head vs long tail

- **99 distinct templates** after regex masking (UUIDs, request ids, hex ids, IPs, paths and numbers replaced by placeholders). The 43 templates loghub derived from the 2k sample match **99.90%** of all 207,820 lines.
- Very top-heavy. The API access line alone is 33.6% of all lines. The top 5 templates cover 57.4%, the top 10 cover 66.3%, the top 20 cover 76.2% and the top 30 cover 86.2%. 35 templates have 10 lines or fewer, and most of those are traceback lines and rare metadata URLs.
- The abnormal file uses 68 templates and **contains no template that is absent from the normal files**. Methods that look for "new" or "rare" templates have nothing to find here.

---

## 4. Labels: what is marked and what the anomalies look like

`anomaly_labels.txt` lists **4 VM instance UUIDs** ("VM instances have injected anomalies as observed in openstack_abnormal.log"). The file says nothing about what was injected, and we could not check the original papers offline. So the labels are **per VM (per instance)**: no timestamps, no root cause, no per-line flags.

| | Value |
|---|---|
| VMs in abnormal file | 198 (195 with a complete lifecycle) |
| Labeled VMs | 4, i.e. **2.0%** of VMs in the abnormal file and 0.19% of all 2,069 VMs |
| Lines belonging to labeled VMs | 112 (28 each) = **0.61%** of the abnormal file |
| Levels of those lines | 112 INFO. **Zero WARNING/ERROR.** |
| Unlabeled VMs in the abnormal file | 194. Treat them as normal, with care (see VM d7d68893 below) |

**How the injected anomaly shows up: a slow boot, nothing else.** Per-VM phase timings from the compute log:

| Phase / metric (seconds) | normal VMs (n=1,869), median [max] | abnormal-file unlabeled (n=193), median [max] | **labeled (n=4), values** |
|---|---|---|---|
| `Took X seconds to spawn` | 19.74 [22.56] | 19.76 [26.69] | **41.81, 29.46, 50.72, 31.27** |
| `Took X seconds to build` | 20.54 [23.34] | 20.61 [27.61] | **42.81, 30.32, 51.59, 32.12** |
| Creating image -> VM Started | 13.08 [15.30] | 13.07 [19.81] | **34.65, 22.44, 44.45, 25.22** |
| claim -> Creating image | 0.63 [1.07] | 0.63 [0.92] | 0.71-0.82 (normal) |
| VM Started -> network-vif-plugged | 6.62 [8.14] | 6.67 [7.76] | 6.0-7.1 (normal) |
| destroy / deallocate network | 1.02 / 0.47 | 1.01 / 0.47 | 1.00-1.03 / 0.44-0.62 (normal) |
| API response times for this VM: POST / GET / DELETE (median) | 0.50 / 0.20 / 0.26 | same | within normal range (DELETE 0.24-0.45 s vs normal max 1.25 s) |

So all the extra time sits in **one phase on nova-compute, between "Creating image" and "VM Started"** (disk image creation plus domain launch). Every other phase, the network wait, the teardown and the API calls are normal (Fig. 2, Fig. 4).

The **event sequence is also normal.** All 4 labeled VMs have exactly the most common normal sequence of 28 events, which 1,561 of 1,872 normal VMs share. No VM in the abnormal file contains an event transition (bigram) that never occurs in normal data, so a sequence-only detector scores AUC = 0.50 (chance). **DeepLog-style "next log key" models cannot find these anomalies from the templates alone.** They need the timing and parameter values.

**Probable label noise.** VM `d7d68893` (unlabeled, created 21:44:37, between two labeled VMs) took 26.69 s to spawn, more than any of the 1,869 normal VMs. It is flagged by every timing signal below. Treat it as a borderline or unlabeled anomaly when scoring.

The anomalies come in **two bursts**: 21:07-21:09 (2 labeled VMs back to back) and 21:42-21:47 (2 labeled + d7d68893). That is effectively **2 incidents**, not 4.

Example anomalous lines (normal text, abnormal duration):
```
nova-compute.log.2017-05-14_21:27:09 2017-05-14 21:07:37.924 2931 INFO nova.virt.libvirt.driver [req-d6143bd4-... 113d3a99... 54fadb41... - - -] [instance: 544fd51c-4edc-4780-baae-ba1d80a0acfc] Creating image
nova-compute.log.2017-05-14_21:27:09 2017-05-14 21:08:12.571 2931 INFO nova.compute.manager [req-3ea4052c-... - - - - -] [instance: 544fd51c-4edc-4780-baae-ba1d80a0acfc] VM Started (Lifecycle Event)
nova-compute.log.2017-05-14_21:27:09 2017-05-14 21:08:19.736 2931 INFO nova.compute.manager [req-d6143bd4-...] [instance: 544fd51c-4edc-4780-baae-ba1d80a0acfc] Took 41.81 seconds to spawn the instance on the hypervisor.
```
(The normal pattern is "Creating image" -> "VM Started" in about 13 s and a spawn time of about 20 s.)

![Fig 2](figures/os_spawn_time_anomalies.png)
*Fig. 2 - Spawn time of every VM. The 4 labeled VMs (orange) are the only clear outliers. The one blue point near 27 s in the abnormal file is d7d68893.*

---

## 5. Correlation keys and a cross-service timeline

| Key | Where | What it links |
|---|---|---|
| `req-<uuid>` (user request) | api + compute | `POST /servers` (api) -> claim, Creating image, spawn, build (compute). `DELETE` (api) -> Terminating, destroy, delete files (compute). 4,129 request ids appear in both services, which is exactly 2,065 POSTs + 2,064 DELETEs. |
| `instance <uuid>` | api + compute | `GET /servers/<uuid>`, `DELETE /servers/<uuid>`, Neutron's `network-vif-plugged ... for instance <uuid>` event (api), and every `[instance: <uuid>]` compute line |
| `req-<uuid>` (system) | one service | Long-lived periodic contexts, e.g. `req-3ea4052c` = compute lifecycle-event handler for all VMs, `req-addc1839` = compute periodic tasks. **Do not use these to link VMs.** |
| host name | compute + scheduler | Only one host, so this is not useful |
| time | all | One VM at a time, so time windows are unambiguous |

**Where is nova-scheduler? It is not in the request path in these logs.** Its 866 lines are a periodic job every ~122 s with 2 templates ("Successfully synced instances from host" / "The instance sync ... did not match. Re-created its InstanceList"). They have no instance ids and no request id shared with api or compute. The scheduling decision happens between the API and the compute claim, but nothing is logged at INFO level. **An api -> scheduler -> compute trace is therefore not possible.** The trace is api -> compute via the request id. The hop takes 0.30 s median (POST logged -> claim logged, p99 0.44 s).

**Example timeline: labeled VM 1643649d, every line linked by instance id or user request id (30 lines, 2 services, 5 request ids).** See Fig. 4 for the same thing as a swimlane next to a normal VM.

| t (s) | Time | Service | req | Event |
|---|---|---|---|---|
| 0.000 | 21:46:48.301 | nova-api | req-1f32a51e | `POST /v2/<tenant>/servers` -> 202, time 0.54 s |
| 0.321 | 21:46:48.622 | nova-compute | req-1f32a51e | `Attempting claim: memory 2048 MB, disk 20 GB, vcpus 1 CPU` (+6 claim lines) |
| 0.557 | 21:46:48.858 | nova-api | req-d756f36f | `GET /servers/1643649d...` -> 200 |
| 1.027 | 21:46:49.328 | nova-compute | req-1f32a51e | `Creating image` |
| | | | | *(nova-compute writes nothing at all for 14.7 s; nova-api keeps serving polls)* |
| 26.244 | 21:47:14.545 | nova-compute | req-3ea4052c (system) | `VM Started` -> `VM Paused` (normal is about 13 s after Creating image, here 25.2 s) |
| 32.266 | 21:47:20.567 | nova-api | req-2cf27714 (Neutron's service user) | `Creating event network-vif-plugged:... for instance 1643649d...` + `POST os-server-external-events` -> 200 |
| 32.291 | 21:47:20.592 | nova-compute | - | `Instance spawned successfully.` |
| 32.292 | 21:47:20.593 | nova-compute | req-1f32a51e | `Took 31.27 seconds to spawn the instance on the hypervisor.` |
| 32.425 | 21:47:20.726 | nova-compute | req-1f32a51e | `Took 32.12 seconds to build instance.` |
| 39.475 | 21:47:27.776 | nova-api | req-a5e83dff | `DELETE /servers/1643649d...` -> 204 |
| 39.512 | 21:47:27.813 | nova-compute | req-a5e83dff | `Terminating instance` -> destroyed -> files deleted -> `Took 1.02 seconds to destroy` |
| 54.727 | 21:47:43.028 | nova-compute | - | `VM Stopped (Lifecycle Event)` |

![Fig 4](figures/os_instance_timeline.png)
*Fig. 4 - Swimlanes for a labeled VM vs a typical normal VM. Only the thick bar (Creating image -> VM Started) differs: 25.2 s vs 13.0 s.*

---

## 6. "Root cause in one service, symptoms in another": three real cases

**Case A - labeled slow boots: the cause is in nova-compute, the symptom shows in nova-api traffic, not latency** (Fig. 5)

| Signal | Service | Normal | Labeled VMs | Useful? |
|---|---|---|---|---|
| Creating image -> VM Started | compute | median 13.1 s, max 15.3 s | 22.4-44.5 s | **Root-cause location** |
| Longest silence between compute lines | compute | median 0.11 s, max 13.85 s over 29 h | 14.7-31.2 s | **Yes.** All 6 silences above the normal max in the abnormal file fall inside the image phase of a labeled VM (5) or d7d68893 (1). nova-api kept logging 18-40 lines during each silence, so the host was up and only compute had gone quiet. |
| Client polls `GET /servers/detail` per VM (POST -> build done) | api | median 27, max 30 | **40, 42, 56, 68** | **Yes.** This is the downstream symptom: the client keeps asking "is it ready?". Correlation with spawn time is r = 0.954. |
| POST -> DELETE time per VM | api | median 28.7 s, max 31.8 s | 37.9-59.8 s | yes (same effect) |
| API response time (`time:`) | api | servers/detail median 264.6 ms | 262.9 ms during labeled lifecycles (p95 331 ms vs 365 ms elsewhere) | **No.** Users see a slower VM, not a slower API. |
| POST -> compute claim hop | api -> compute | median 0.303 s | 0.321, 0.330, 0.509, 0.562 s (81st-99.8th pct of normal) | weak, n=4 |

Plain-language reading: a dashboard of API latency would show nothing. The compute agent's own timings, and its unusual silence, point to the faulty stage. The API layer shows the *consequence* (more polling, a longer end-to-end wait). This is the "symptoms elsewhere, root cause here" pattern, small but real.

![Fig 5](figures/os_cross_service_symptoms.png)
*Fig. 5 - The whole abnormal file. From top: spawn time per VM (compute), compute log silence, client polls per VM (api), per-minute p95 API latency (api). Dashed lines = maximum seen in normal runs. The last panel stays flat.*

**Case B - 06:25 identity failure (UNLABELED, in the "normal" files): the cause is outside nova (Keystone), the symptom is in nova-api, the consequence is in nova-compute** (Fig. 6)

```
nova-api.log.1.2017-05-17_12:02:19 2017-05-17 06:25:03.044 25749 ERROR keystonemiddleware.auth_token [...] Bad response code while validating token: 503
nova-api.log.1.2017-05-17_12:02:19 2017-05-17 06:25:03.045 25749 WARNING keystonemiddleware.auth_token [...] Identity response: <!DOCTYPE HTML PUBLIC "-//IETF//DTD HTML 2.0//EN">
nova-api.log.1.2017-05-17_12:02:19 2017-05-17 06:25:03.046 25749 CRITICAL keystonemiddleware.auth_token [...] Unable to validate token: Failed to fetch token data from identity server
nova-api.log.1.2017-05-17_12:02:19 2017-05-17 06:25:03.049 25749 INFO nova.osapi_compute.wsgi.server [...] "GET /v2/.../servers/detail HTTP/1.1" status: 503 len: 323 time: 0.0101860
```
- The same event happens at **06:25 on both days**: normal1 ends on its 503 at 06:25:02.870, and normal2 has it at 06:25:03.049. **Log files rotate at that same moment** (`nova-api.log.1...` ends 06:25:03.049 and `nova-api.log...` starts 06:25:06.592; compute 06:25:00 -> 06:25:05; scheduler 06:23:26 -> 06:25:31). 06:25 is the default time of Ubuntu's daily cron jobs, which include log rotation. Our *hypothesis* (not provable from these logs) is that daily log rotation restarted the identity web server for a few seconds.
- **The effect is a real outage of the workload.** The last `POST /servers` is at 06:24:44. `GET /servers/detail` drops from **2,822/hour** over the 6 h before to **1 call** in the 5.63 h after. After 06:25 nova-api writes only 101 lines, against 13,493 for nova-compute (periodic tasks only).
- **The symptom spreads to compute:** the last VM (`96c58299`, built at 06:25:06) is never deleted. All 332 resource-tracker samples afterwards report `used_ram=2560MB, used_vcpus=1`, i.e. a stranded VM.
- Right after the 503, the next calls are the **slowest of the whole dataset**: 4.16 s, 2.24 s, 2.24 s and 2.14 s between 06:25:06 and 06:25:17. That is 5-8x the normal p99 of their endpoints.
- Detecting it is easy (CRITICAL + 503 + volume collapse), but **it is not labeled**. Anyone training on "normal = clean" includes this outage as normal behaviour.

![Fig 6](figures/os_incident_0625.png)
*Fig. 6 - normal2, 05:25-07:25: nova-api volume goes to ~0 after the 503 (top), last-ever slow requests (middle), the host keeps 1 VM allocated for the rest of the file (bottom).*

**Case C - an ERROR in one compute component caused by an action in another** (normal noise, not a fault). All 8 ERROR tracebacks (`InvalidDiskInfo: ... qemu-img: Could not open '/var/lib/nova/instances/<uuid>/disk': No such file or directory`) come from the periodic image-cache task. Each one fires **17-46 ms after `Deletion of ... complete` for that same instance**. It is a race between the API's DELETE path and a background scan. It is harmless: the VM before and after behaves normally. A root-cause agent should explain it as "background task tripped over a VM being deleted", not as a disk fault.

---

## 7. Precursors: does anything rise before the failure?

| Question | Answer (computed) |
|---|---|
| WARNING/ERROR before the labeled VMs? | No. 63-68 WARNING lines in the 30 min before each labeled VM vs 53-63 per full 30-min bucket elsewhere in the file, all the same benign template. 0 ERROR in the whole abnormal file. |
| Spawn time trending up before? | No. The 3 VMs before each first-in-burst anomaly had normal spawn times (19.2-21.0 s and 18.9-19.9 s). Inside a burst, a slow VM is followed by another (41.81 -> 29.46 s, and 26.69 -> 31.27 s). With 2 bursts that is an anecdote, not a model. |
| API latency rising before? | No (Fig. 5, bottom). Per-minute p95 of `GET /servers/detail` in the abnormal file: median 0.341 s, max 0.414 s, the same as normal (0.347 / 0.415 and 0.343 / 0.471). |
| Before the 06:25 outage? | 5 latency spikes (>0.539 s) in the 30 min before, against 1.68 expected at the file-wide rate. But hours 01:00-04:59 of the same night had 5-7 spikes per hour, so this cannot be told apart from normal night-time noise. A sudden cron-triggered event would not be expected to have a precursor anyway. |
| **In-flight (early) detection?** | **Yes, and it is the best "predict" story here.** If no `VM Started` arrives within 15.3 s of `Creating image` (the normal max), raise an alert. The alert fires **26.7 s, 14.3 s, 35.6 s and 16.1 s** before the `Took .. to build` line for the 4 labeled VMs. The same rule tuned on normal1 alone gives **0 false alarms on 1,313 normal2 VMs**. The silence rule (compute quiet for >13.85 s) gives 0 false alarms in normal2 too. |

Takeaway for the "predict failures before they occur" scenario: this dataset supports **early detection of a slow operation while it is still running** (lead time of seconds). It does not support forecasting minutes or hours ahead. There is no gradual degradation to learn from.

---

## 8. Normal spikes vs real anomalies (examples to show the judge)

| Looks alarming | Count | Actually | How to tell |
|---|---|---|---|
| HTTP 404 on `POST /os-server-external-events` | 2,064 (exactly 1 per VM) | Normal: Neutron reports an event for a VM that was just deleted (`HTTP exception thrown: No instances found for any event`) | 1 per VM lifecycle, right after delete |
| HTTP 404 on metadata `GET .../user_data` | 1,905 | Normal: the guest asks for user-data and none was configured | Comes from guest IPs (10.11.x.x), on every boot |
| 8 ERROR tracebacks (192 lines) | 8 events | Benign race with VM deletion (Case C) | Within ~50 ms of the same instance's file deletion |
| `Unknown base file` WARNING | 3,059 | Periodic image-cache housekeeping | Constant rate, every split |
| `While synchronizing instance power states, found 1 instances in the database and 0 instances on the hypervisor` WARNING | 45 | VM being created or deleted during the sync | All "1 vs 0" |
| API latency spikes > 0.539 s (normal p99.9) | normal1 10 (1.56/h), normal2 51 (3.37/h), abnormal 1 (0.44/h) | Random tail noise, more at night. Not tied to the labels. No more likely to be near a DELETE or a metadata burst than a random call (4/61 vs 48/500). | Isolated single requests |
| servers/detail at 97 ms vs 265 ms | bimodal | Response size: 211 bytes (no VM in the list) vs ~1,892 bytes (1 VM). r(len, time) = 0.62 | Condition latency on `len` |
| **Slow VM boot (labeled)** | 4 (+1 borderline) | **Real anomaly** | Phase timing far beyond the normal max, compute silence, more polling |
| **06:25 identity 503 + workload stop** | 2 (unlabeled) | **Real incident** | CRITICAL + 503 + API volume collapse + stranded VM |

Statistical caution: with ~67k samples, the KS test calls `DELETE` (p = 3e-5) and `GET /servers/<uuid>` (p = 0.039) latencies "different" between the normal and abnormal files, yet the medians differ by only +4.2 ms and -2.1 ms. `GET /servers/detail` (D = 0.014, p = 0.18) and `POST /servers` (p = 0.38) are not different. The abnormal file's API latency is effectively the same as normal.

Per-endpoint API latency (medians; normal vs abnormal file): servers/detail 264.6 vs 264.5 ms (p95 ~0.365 s), POST /servers 503 vs 507 ms (p99 ~0.73-0.77 s), DELETE 261 vs 265 ms, GET /servers/<uuid> 196 vs 194 ms, os-server-external-events ~92 ms, metadata endpoints bimodal (~1 ms vs ~0.2-0.3 s).

![Fig 3](figures/os_api_latency.png)
*Fig. 3 - Left: response time per endpoint, normal vs abnormal file (log scale). Right: per-minute p95 in the abnormal file, with the labeled VMs shaded. Nothing stands out.*

---

## 9. Numeric signals: what exists and what does not

| Signal | Exists? | Notes |
|---|---|---|
| **Response time** | **Yes** | `time:` on every API access line (98,733 lines with an HTTP status). Real, per request, in seconds. |
| Response size, HTTP status | Yes | `len:` and `status:` (200: 90,633; 202: 2,065; 204: 2,064; 404: 3,969; 503: 2). len tracks how many VMs are listed. |
| **Operation durations** | **Yes (best signal)** | `Took X seconds to spawn/build/destroy/deallocate`, plus phase gaps derived from event timestamps |
| **CPU utilization** | **No** | There is no CPU usage metric anywhere. `vcpus` values are *allocations*: the claim is always 1, and the host total is 16. |
| **Memory utilization** | **No** | `used_ram` is *allocated* memory from the resource tracker (1,739 samples): always 512 MB (no VM) or 2,560 MB (one VM). The claim is always 2,048 MB. It is flat and does not show degradation. |
| Disk | Allocation only | used_disk 0 or 20 GB |
| Counters | Yes | instances in DB vs hypervisor (always 1 vs 0 when the warning fires), hourly "N instances" audit |

**"CPU/memory rising before degradation" cannot be demonstrated with this dataset.** "Response time" can, but in this data it does *not* rise before the labeled anomalies (the honest result). The right latency to watch is the **compute operation duration**, not the API `time:` field.

---

## 10. Cheap baselines (separability)

Evaluated on the 195 complete VM lifecycles in the abnormal file (4 positives). Models trained only on normal files (1,867 complete normal lifecycles).

| Detector | Unit | Result |
|---|---|---|
| Any WARNING/ERROR line for the VM | VM | 0 VMs flagged. **Misses all 4.** |
| Unseen event bigram (DeepLog-like, templates only) | VM | AUC 0.50. **Misses all 4.** |
| Per-minute template-count vectors + IsolationForest | minute | AUC 0.76 on only 7 positive minutes. Labeled minutes have slightly *fewer* lines (117 vs 130 per minute) because compute goes silent. |
| Rule: spawn time > normal max (22.56 s) | VM | TP 4, FP 1 (d7d68893), FN 0. AUC 1.00 |
| Rule: Creating image -> VM Started > normal max (15.30 s) | VM | TP 4, FP 1 (d7d68893), FN 0. Thresholds from normal1 give 0/1,313 false alarms in normal2 (spawn-time rule from normal1: 2/1,313) |
| Rule: client polls per VM > 30 (api only) | VM | TP 4, FP 1 (d7d68893), FN 0 |
| Rule: compute silent > 13.85 s | gap | 6 gaps, all inside labeled VMs or d7d68893. 0 in normal2 |
| Robust z-score over 10 timing/latency features, threshold = 99.5th pct of normal | VM | AUC 0.995. TP 4, FP 2 |
| IsolationForest over the same features | VM | AUC 1.00. Labeled VMs ranked 1-4 |

**The labeled anomalies are trivially separable once you extract timings, and invisible if you look only at levels, templates or counts.** With 4 positives (2 incidents), every metric above has huge uncertainty. Do not report precision/recall as if they meant much.

---

## 11. Verdict for LogPulse

| Capability / scenario | Fit | Why |
|---|---|---|
| (1) Understand logs | **Good** | Clean, fully parseable, 99 templates, rich structured fields (HTTP status, latency, sizes, durations). Good for teaching an "explain this log" agent. |
| (2) Detect anomalies | **Good for timing anomalies, poor as a benchmark** | Timings detect them perfectly. But there are only 4 labeled VMs (2 bursts), 1 likely unlabeled positive, and an unlabeled outage inside "normal". |
| (3) Correlate across services/time | **Good (api <-> compute)** | Request id and instance id give exact traces. No scheduler hop, single host, and Keystone/Neutron/libvirt are visible only indirectly. |
| Scenario: multiple service errors, root cause in one service | **Partial** | Not "multiple services erroring". The honest stories are: (A) compute slow -> API sees more polling; (B) Keystone 503 -> nova-api CRITICAL -> workload stops -> compute keeps a stranded VM; (C) delete in one path -> ERROR in a periodic task. |
| Scenario: increasing errors before failure | **No** | The abnormal file has zero errors. Errors in normal files are isolated benign events. |
| Scenario: CPU/memory rising before degradation | **No** | No utilization metrics exist (allocation only, flat). |
| Scenario: response-time spike before outage | **Weak / negative** | API latency does not move for the labeled anomalies. The 06:25 outage has its slowest calls *after* the failure, and its pre-failure spikes match the night-time base rate. Operation duration (spawn time) is the latency that works. |
| Scenario: normal spikes vs real anomalies | **Good** | Many benign "alarming" signals (404s, ERROR tracebacks, latency spikes, WARNING floods) next to real ones. See section 8. |
| (4) Predict before failure | **Weak** | Only in-flight early warning with 14-36 s lead time (stuck boot phase, compute silence). No multi-minute precursors. |
| (5) Recommend actions | **Some material** | Phase localisation ("image creation on host cp-1 is slow -> check hypervisor disk / image backend"). Identity outage at log-rotation time -> "check Keystone/Apache reload during logrotate; the workload client does not retry after a 503; clean up stranded VM 96c58299". |

**Pitfalls**
1. **Tiny label set:** 4 VMs = 2 incidents. Report per-incident results, show examples, and avoid headline F1 scores.
2. **"Normal" is not clean:** the 06:25 identity outage, plus 5.6 h of idle logs after it in normal2. Exclude normal2 after 06:25 when learning "normal behaviour", or label it as an incident.
3. **Lines vs events:** one traceback = 24 ERROR lines. Collapse multi-line events before counting.
4. **Severity is misleading:** every labeled anomaly is INFO, and most ERRORs are benign.
5. **Labels are per VM with no timestamps.** Derive anomaly windows from the VM's own lines (claim -> VM Stopped).
6. **The abnormal file is short (2.3 h) and was recorded on a different day.** VMs cut off at file boundaries have partial lifecycles (195 of 198 complete in the abnormal file).
7. **The loghub 2k sample has no anomalies.** Always use the full files.

**Recommended use in the demo:** use OpenStack as the **cross-service tracing + latency anomaly + "is this alarming log actually normal?"** dataset. Concretely: (a) build per-VM traces by request/instance id and show Fig. 4/5 (root cause = compute boot phase, symptom = API polling, API latency fine); (b) a "silence/stuck-phase" detector with in-flight alerts and zero false alarms on normal2; (c) the 06:25 identity incident as the cross-service outage story (external dependency -> API CRITICAL -> workload stops -> stranded VM); (d) a "benign noise" library (404s, image-cache race, WARNING floods). Do not use it for CPU/memory trends or for error-rate-ramp forecasting.

---

### Files
- Scripts: `scripts/parse_openstack.py` (raw -> parquet), `scripts/eda_openstack.py` (all numbers + figures), `scripts/plotstyle.py`.
- Data: `/home/sinha/code/bosch/data/processed/OpenStack.parquet`.
- Figures: `figures/os_volume_by_service.png`, `os_spawn_time_anomalies.png`, `os_api_latency.png`, `os_instance_timeline.png`, `os_cross_service_symptoms.png`, `os_incident_0625.png`.
