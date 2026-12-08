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
