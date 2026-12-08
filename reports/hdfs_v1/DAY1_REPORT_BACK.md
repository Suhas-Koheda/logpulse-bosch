# LogPulse Day 1 report back from the building agent (HDFS_v1)

Status: Tasks 1–4 are done and every step re-runs from the raw log. Wall clock was 08:32–08:51 UTC; Task 3 ran in parallel.

```
logpulse build    # raw log -> contract tables, 51 s, deterministic
logpulse detect   # Anomaly Agent: fit, score, evidence, evaluation
logpulse signals  # early signals and charts
logpulse page     # reports/hdfs_v1/checkpoint.html
```

Checkpoint page: https://claude.ai/artifact/Yc6ZfF5iyASJKhBZeToiHZ (private until shared).

## Answers to the three report-back questions

1. **Row counts match the EDA exactly.**

   | Item | Count |
   |---|---|
   | Lines | 11,175,629 |
   | Blocks | 575,061 |
   | Anomalous blocks | 16,838 |
   | Rejected lines | 0 |
   | Lines without a block ID | 0 |
   | E22 allocations | exactly one per block |

   - Split sizes (blocks / anomalous): train 108,047 / 5,350; validation 178,016 / 4,759; test 288,998 / 6,729.
   - Two build runs produced byte-identical files: 9 of 9 sha256 hashes match.

2. **reveal_ts exists for all 16,838 anomalous blocks.**
   - 11,144 come from the block's first anomaly-only event.
   - 2,950 are trace end for incomplete writes.
   - 2,744 use the trace-end fallback: anomalies with no indicator event, mostly re-replication shapes. For these, reveal_ts is conservative (late).

3. **Time per task.**

   | Task | Time |
   |---|---|
   | Task 1 | ~13 min |
   | Task 2 | ~6 min (including a fix to the novelty detector) |
   | Task 3 | ~6 min (ran in parallel) |
   | Task 4 | ~3 min |

   The buffer was not used.

## Detection results (agent verdict = lifecycle rules OR lifecycle-shape novelty; no supervised model)

| Detector | Val P / R / F1 | Test P / R / F1 |
|---|---|---|
| Agent verdict | 0.962 / 0.921 / 0.941 | 0.790 / 0.944 / 0.861 |
| Lifecycle rules (R1 or R2 or R3) | 0.967 / 0.688 / 0.804 | 0.983 / 0.816 / 0.892 |
| Lifecycle-shape novelty | 0.974 / 0.614 / 0.753 | 0.730 / 0.659 / 0.692 |
| RandomForest (upper bound) | 0.979 / 0.998 / 0.989 | 0.801 / 0.984 / 0.883 |
| Any WARN (reference only) | 0.045 / 0.626 / 0.084 | 0.999 / 0.437 / 0.608 |

The WARN row looks precise on test only because there are no reads late in the log.

## Early signals

| Signal | Result |
|---|---|
| Incomplete write at 5 s (E7 present, or ≤1 E5) | Test recall: type 3 100%, type 31 86.5%. Precision 0.70 / 0.71 (val / test). |
| Node late-confirmation share, previous bin → node hot in next bin | AUC 0.60 (val) / 0.71 (test). Nodes with ≥20% late confirmations turn hot 8× more often. |
| 10.251.123.33 worked example | 35–79% late confirmations from 11:00 to 11:40, about 30–40 min before its blocks turned 46% then 100% anomalous. |
| Deletion burst → 15-minute window | Anomaly rate 4.3% vs 2.4% (val), 2.6% vs 2.2% (test). Holds 45% of type-0 anomalies. A workload signal. |
| Hot-node persistence | 75.8% stay hot vs 0.06% otherwise. Only 12 fresh onsets. |
| WARN volume (non-signal) | r = −0.33 at lag 0; at most −0.13 when WARN leads. |

Facts for the top of the page:
- WARN volume vs anomaly onsets: r = −0.33.
- Deletion-burst minutes hold 37% of anomaly-only events.
- 10.251.39.160 has a median confirmation lag of 77 s, against 37–39 s for the middle 90% of nodes.

## Deviations from the brief and decisions taken (please confirm)

1. **Novelty uses lifecycle templates only** (catalog phase write, replicate or delete; reads and verification ignored).
   - With all 29 counts, validation precision was 0.13. Train holds only 19% of blocks, so it saw just 127 normal count shapes, and normal read counts vary with the workload.
   - With lifecycle templates there are 9 normal shapes, and validation precision is 0.97.
2. **Test-period drift.** About 1,560 of the 1,686 test false positives are normal blocks that were re-replicated (E25/E18/E16/E6). The test labels call these normal, while similar blocks in train were type-0 anomalies. Both novelty and RandomForest drop to ~0.80 precision on test because of it.
3. **`node_windows` bins by event time** (causal: a bin is complete at its end). The late-confirmation AUC is therefore 0.60/0.71, against the EDA's 0.79, which used allocation-time bins and so peeks slightly ahead.
4. **The deletion-burst threshold is computed on train minutes only:** median + 5 MAD = 5,436 lines/min, plus a delete share of at least 0.5. That gives 52 burst minutes (17 bursts), against the EDA's whole-period threshold of 13,358.
5. **Lifecycle rule R2 grace period is 10 min** (normal p99 write latency is 236 s). R1 flagged 1 normal block in the whole dataset. R2 counts only events up to allocation + 600 s.
6. **Lead time for the incomplete-write signal.** Measured against `reveal_ts` it is about −4 s, because for types 3 and 31 the reveal event is the failure itself. Measured against a completion timeout (normal p99 is 111 s) the lead is about 106 s. On Day 2, define lead time against the timeout, or decide which reference to use.

## Ready for Day 2

- `session_so_far(horizon_s)` exists.
- `logpulse/evaluation/labels.py` has `known_by(labels, cutoff)` for the training-label rule.
- The models are saved with their split config and feature list in `artifacts/hdfs_v1/anomaly/models/`.
- `AnomalyAgent.explain(block_id)` returns the evidence JSON (rules fired, missing/extra events, log lines with event IDs, time window). It is ready to become a tool on Day 2.
