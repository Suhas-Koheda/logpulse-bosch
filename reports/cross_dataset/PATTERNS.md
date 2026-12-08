# LogPulse: which anomaly patterns hold across datasets, and which are dataset-specific

**Datasets:** HDFS_v1, BGL and OpenStack, all already on disk. Every test is run on every dataset with the same code, `logpulse/research/patterns.py`. The result tables are in `reports/cross_dataset/*.csv`.

**Working assumption (from the team):** every system arrives with its own labelled history before we predict its future. Under that assumption a dataset-specific pattern is fine **if the detector has the right kind of input to learn it**. So this study answers two questions:
1. Which patterns are universal? Those should be built into the architecture.
2. Which input types does each dataset need? A generic detector must include all of them, and let each dataset's own labels choose.

## How each dataset is made comparable

| | HDFS_v1 | BGL | OpenStack |
|---|---|---|---|
| Labelled unit | block (session id) | node × 10-min window (no session id exists, so the generic fallback is entity × time window) | VM (instance id) |
| Units / anomalous | 575,061 / 16,838 (2.9%) | 2,350,718 / 185,272 (7.9%) | 2,069 / 4 (0.2%) |
| Entity | DataNode (202) | node (69,252, hierarchical) | none (1 compute host) |
| Train → test | config split | first 60% of time → rest | normal files → abnormal file |

## 1. Consistent across datasets (build into the architecture)

| Pattern | HDFS_v1 | BGL | OpenStack | Verdict |
|---|---|---|---|---|
| **Severity is not a usable rule** | "has a WARN" gives precision 0.06; 52% of anomalies have no line above INFO | labels are *defined* from FATAL lines (recall 1.0), yet window precision is only 0.53 | 100% of anomalies are INFO; every ERROR is benign | Consistent: never alarm on level. (As a *learned* feature its value is dataset-specific; see section 2.) |
| **Anomalies come in bursts** | onset dispersion 146 (1 = random) | 3,742; the busiest 1% of windows hold 74% of onsets | 4 VMs in 2 bursts | Consistent: group into incidents; count incidents, not lines |
| **Recent anomalies predict the next ones; warnings don't** | next-window AUC: persistence 0.95, warn/error count 0.10 | persistence 0.69, warn/error count 0.51 | no warning ramp (EDA) | Consistent: recency features yes, warning ramps no |
| **Bad machines stay bad** | P(hot next \| hot now) 0.758 vs 0.0006; top 1% of nodes touch 20% of anomalies | 0.136 vs 0.035; top 1% of nodes touch 35% | n/a (1 host) | Consistent wherever an entity exists: per-entity history is a universal input |
| **Volume is a weak signal; spikes are usually routine** | Spearman(volume, anomaly rate) 0.22; biggest spikes are deletion storms | 0.26; 17 of the 20 busiest hours have no alert | the volume *drop* at 06:25 was the outage | Consistent: triage volume, never alarm on it. Silence can matter. |
| **Drift over time** | anomaly rate 4.95% → 2.46%; re-replication labels drift | 7.15% → 11.15%; 16 alert templates appear only later | abnormal file recorded on a different day | Consistent: chronological validation, retraining, drift monitoring |
| **Benign error-looking noise and multi-line events** | E4 WARN read noise | core dumps, user job errors, crash dumps | 404s, a benign traceback (24 lines = 1 event) | Consistent: count events, not lines |

## 2. Dataset-specific (each dataset's labels must decide)

**The most important result: each dataset relies on a different input type.** One generic supervised recipe (gradient boosting on five input families) was trained on each dataset's *own* past labels and tested on its future. Scores are PR-AUC (area under the precision-recall curve), which suits rare positives. "Only" means the model used that single family; "without" means it used every family except that one.

| Input family | HDFS_v1, only | HDFS_v1, without | BGL, only | BGL, without |
|---|---|---|---|---|
| template counts | **0.955** | 0.840 | 0.410 | 0.897 |
| rarity (rarest template, unseen template) | 0.328 | **0.975** (it improves) | 0.352 | 0.972 |
| timing (duration, number of lines) | 0.443 | **0.960** (it improves) | 0.154 | 0.966 |
| severity (highest level) | **0.019** (worse than the 0.025 base rate) | 0.869 | **0.547** | **0.464** |
| entity history (node's anomaly rate in train) | 0.354 | 0.852 | 0.219 | 0.967 |
| **all families** | 0.843 | | 0.964 | |

Reading the table:
- **HDFS** lives in event counts: missing or extra lifecycle events. Severity is useless. Adding rarity and timing *hurts*, because those features shift between train and test periods.
- **BGL** lives in **severity × template**, because its labels were written as rules over FATAL lines.
- **OpenStack** can't be trained at all: its reference period has **0 labelled anomalies**, and there are only 4 in total. Its signal is **timing**: unsupervised duration deviation scores AUC 0.99, while template rarity scores 0.505 and template-set novelty finds 0 of 4.

Other dataset-specific properties:

| Property | HDFS_v1 | BGL | OpenStack |
|---|---|---|---|
| Rare-template score (unsupervised AUC) | 0.866 | 0.644 | 0.505 |
| Vocabulary | **closed**: unseen templates in 0.5% of anomalous and 0% of normal test units | **open**: unseen templates in 79% of anomalous *and 56% of normal* windows (a machine-wide diagnostic dump, E12/E22, on 65,534 nodes, 1–3 Dec 2005) | closed: none |
| Normal template sets in train | 15, so set-novelty gives P 0.58 / R 0.87 | 345, so P 0.16 / R 1.0 | 8, so R 0 (anomalies look normal) |
| Session key | block id | none (entity × window) | instance and request id |
| Labels | hand-written rules over the same events (circular) | rules over message text (circular) | injected faults, only 4 (2 incidents) |
| Lead time of real precursors | seconds (write failures); ~30–40 min (one node) | hours, node-level (memory errors) | seconds (in-flight boot overrun) |

## 3. What this means for the new detector

**Make these generic and fixed:**
1. **Pipeline:** parse → template ids (drain3 for unseen formats) → sessionize (by id if present, else entity × time window) → feature families → **one model per dataset, trained on that dataset's labelled history**.
2. **Feature families:** offer all of them every time (template counts, rarity/novelty, timing, severity, entity history), plus cluster context (recent anomaly rate, volume, a dominant-template-spike flag). Pick families **per dataset on a chronological validation slice**. A family that helps one dataset can hurt another (HDFS rarity and timing).
3. **Universal priors:** recency and persistence features, per-entity history, incident grouping, volume triage, no severity rules.
4. **Evaluation:** chronological splits, scoring per incident, PR-AUC and precision at a fixed alert budget, drift monitoring.

**Stop hard-coding** (all HDFS-specific from Day 1):
- the lifecycle rules (E26 < E5, E9/E11/E26 < 3);
- symptom template lists;
- deletion-storm triage tied to E21/E23. Generalise it to "a spike dominated by one routine template".

**The OpenStack case breaks the "always labelled" assumption** as distributed (0 labels in the reference files, 4 overall). A generic detector needs a fallback for few or no labels: timing features plus a normal-only novelty or duration model.

**Caveats:**
- HDFS and BGL labels come from rules over the same events, so the supervised scores are partly circular.
- The *consistent* findings do not depend on that. Most are label-free (bursts, persistence, volume, drift), and the rest replicate across three differently-labelled datasets.

## Re-run

```bash
cd "$(git rev-parse --show-toplevel)"
.venv/bin/python -c "from logpulse.research import patterns as P; print(P.run_all())"     # T1–T11, about 15 s
.venv/bin/python -c "from logpulse.research import patterns as P; ds = P.build_bgl(); print(P.family_ablation(ds))"   # T12, BGL about 3 min
```
