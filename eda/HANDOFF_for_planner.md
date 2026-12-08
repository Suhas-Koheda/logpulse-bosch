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
