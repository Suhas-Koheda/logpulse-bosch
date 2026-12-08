# LogPulse: build status handoff (from the building agent)

Date: 2026-12-07. The demo is over. This lists everything built so far, the current state, decisions that need confirming, and what is left. Project root: `/home/sinha/code/bosch`.

## 1. Everything done, in order

### A. EDA (before any build)
- Downloaded and explored the loghub datasets. Scope was narrowed to **HDFS_v1, BGL and OpenStack**. Each has a full EDA write-up (`eda/*/FINDINGS.md`).
- Wrote the planner handoff (`eda/HANDOFF_for_planner.md`) and a tutor pack (`eda/TUTOR_pack.md`).
- Answered the six HDFS prediction-design questions:
  - Trouble builds up per node for only about 21% of anomalies.
  - That led to the recommendation: block-outcome prediction as the main target, a per-node nowcast as a case study.

### B. Day 1 build (HDFS-specific, kept as the baseline)
- **Pipeline:** `logpulse build` turns the raw log into contract tables. 11,175,629 lines with 0 rejects; output is deterministic (identical file hashes on rebuild).
- **Anomaly Agent** (rules + lifecycle-shape novelty, with RandomForest as an upper bound):

  | Model | Validation F1 | Test F1 |
  |---|---|---|
  | Rules agent | 0.941 | 0.861 |
  | RandomForest | 0.989 | 0.883 |
- **Early signals:**
  - incomplete write at 5 s: test recall 100% for type 3, 87% for type 31;
  - node late-confirmation share: AUC 0.60 / 0.71;
  - deletion-burst risk window;
  - hot-node persistence (0.758 vs 0.0006);
  - WARN does not lead anomalies (r = −0.33).
- **Checkpoint page:** `reports/hdfs_v1/checkpoint.html`.
- **Notebook:** `notebooks/01_hdfs_day1_walkthrough.ipynb` (102 cells, explains everything). It runs on the "Python (logpulse)" kernel, served by JupyterLab on port 8888.

### C. Cross-dataset pattern study (`reports/cross_dataset/PATTERNS.md`, `logpulse/research/patterns.py`)
- **Consistent across datasets:**
  - severity is not a usable rule;
  - anomalies come in bursts;
  - recent anomalies predict the next ones, warnings don't;
  - bad entities stay bad;
  - volume is a weak signal;
  - drift exists everywhere.
- **Dataset-specific:** the input type that carries the signal. HDFS relies on template counts, BGL on severity × template, OpenStack on timing.

### D. Generic anomaly detector (the generic-detector brief): steps 1–7 done, first complete pass
- **Steps 1–2: canonical contract and profile-driven parser.**
  - Profiles: `profiles/hdfs_v1.json`, `profiles/bgl.json`, `profiles/bgl_nonalert.json`.
  - Masking, then Drain3 templates mined on the training period only; later lines that match none become `__unseen__`.
  - Grouping modes: session and window.
  - Labels are kept apart, behind a guard.
  - Label check: at least 50 positive entities per split.
- **Step 2: generic feature builder.**
  - Feature families: template counts (with workload templates clipped), first-occurrence times, gaps, out-of-range flags, Markov surprise with start/end states, nearest-normal missing/extra (computed on unique vectors).
  - The point-in-time guard is enforced in SQL; the label guard is enforced with a context variable.
- **Step 3: training.**
  - One LightGBM model per horizon plus one full-trace model.
  - Known-by-cut-off training labels; isotonic calibration; High/Medium/Low risk levels; a depth-3 tree.
  - Three consecutive validation periods.
  - Bundle under `bundles/<dataset>/<fingerprint>/`; test scored once after freezing.
- **Step 4: query path, `logpulse query`.**
  - Loads the bundle and never trains.
  - Returns probability, risk, top features (LightGBM contributions), tree branch and a templated reason.
- **Step 5: LLM** (Groq, `openai/gpt-oss-120b`, through `llm.py` only).
  - Template descriptions.
  - Explanations for Medium/High entities only: JSON schema, cited event ids verified, fallback to the templated reason. The LLM never overrides the model.
  - Cache, retries and a trace log; log text is treated as untrusted.
- **Step 6: drift check.** Unseen-template share plus JS divergence against a threshold **learned per batch size from training windows** (`drift_reference.json`). It flags "re-onboarding recommended" and never retrains.
- **Step 7: LLM-drafted profiles,** `logpulse draft-profile`. The LLM drafts once; deterministic validation follows, with one revision.
  - Works on **Zookeeper** and **OpenSSH** (never seen before) and the HDFS control: parse rate 100%, timestamps 100%.
- **Acceptance tests 1–7:** all pass. **37 tests pass in total** (core 10, explain 7, llm 12, profile_draft 8).

### E. Demo surfaces
- **Live console** (`logpulse/app/server.py` + `static/index.html`, standard library only) at http://127.0.0.1:8050/. Tabs:
  1. Analyze logs: input a time range or entity ids; output risk, features, tree, LLM explanation, drift, raw lines.
  2. Parse raw lines.
  3. Onboard / bundle.
  4. Model card.
  5. New log format (draft a profile).
- **Day 1 report:** `/day1`. **Templating explainer:** `/how-templating-works.html`, made by a forked session.
- **Guide:** `DEMO.md`.

## 2. Results of the generic detector (first pass; `reports/generic/REPORT.md`)

| Dataset | Model | Val F1 | Test F1 | Test PR-AUC |
|---|---|---|---|---|
| HDFS (block sessions) | h5 / h60 / h600 | 0.389 / 0.553 / 0.682 | 0.486 / 0.639 / 0.730 | 0.358 / 0.511 / 0.604 |
| HDFS | **full** | **0.985** | **0.888** | 0.807 |
| BGL (node-hour, lead 300 s) | h3600 / h21600 | 0.212 / 0.261 | 0.041 / 0.122 | 0.021 / 0.065 |
| BGL | full | 0.591 | 0.336 (0.722 on entities with known vocabulary) | 0.288 |
| BGL non-alert lines only | full | 0.727 | 0.027 | 0.132 |

- **HDFS:** the generic full model matches Day 1's best (RandomForest 0.989 / 0.883) without any HDFS-specific code.
- **The BGL collapse is diagnosed.** 73% of test entities contain `__unseen__` templates. Before the fix, 98.7% of test false positives were unseen-template entities, 132,747 of them from the 1 Dec 2005 diagnostic dump. The quick fix (unseen treated as neutral, `feature_version` 3) stops the collapse but costs recall.
- **LLM usage so far:** 113 calls, 121k prompt and 36k completion tokens, roughly USD 0.05 in total.
  - Explanations: 95% valid JSON on the first attempt; median latency 10.6 s, 95th percentile 40.8 s; about 1,600 tokens per call. A repeat query is 100% cached.

## 3. Deviations and decisions to confirm
1. **Events contract:** added `seq` (global line order) to keep ordering within the same second.
2. **Fingerprint:** also includes the **profile hash** and **`feature_version`**, so stale bundles re-onboard.
3. **Drain3:** similarity threshold **0.9** instead of the default 0.4, which merged distinct events (normal "terminating" with failure "Interrupted"). Templates are mined on train only.
4. **Training features are capped at the train cut-off,** to match the known-by-cut-off labels. Without this, full-model validation was broken.
5. **Workload templates** are detected from data: dispersion over 1 and present in at least 0.5% of normal entities. They are clipped and excluded from the nearest-normal and out-of-range features.
6. **`__unseen__`** is neutral in the learned features; the raw count is kept, and novelty is left to the drift check.
7. **The drift JS threshold** is learned per window size; the profile value is a floor.
8. **BGL settings:**
   - entity = node × 1 h; horizons 1 h and 6 h; lead margin 300 s;
   - split: train before 2005-09-01, validation before 2005-11-01;
   - a "bgl_nonalert" variant drops labelled lines from the events.
9. **Validation does three jobs** (early stopping, calibration, threshold), so validation metrics are optimistic.
10. **LightGBM** is linked into the venv from the system site-packages, so nothing was downloaded. Docker needs a real install.
11. **No severity features,** following the Day 1 rule, even though the cross-dataset study shows BGL needs severity. This is a team decision.

## 4. Known gaps (not built)
- **Pasting raw log lines to get a verdict.** The Parse tab only parses. The Analyze tab scores already-onboarded entities by id or time range.
- **The console doesn't show the true label, reveal time or lead time** next to predictions.
- **"Medium" risk is rarely used,** because calibration pushes probabilities to 0 and 1.
- **Explanations are generated one at a time,** about 10 s per risky entity.
- **Ingest can't read year-less timestamps,** so the OpenSSH and Linux drafts can't onboard yet. Drafts can't onboard without labels in any case; that's by design.
- **Out of scope by the brief:** correlation, recommendations, the Advisor, replay, Docker, unsupervised detection, OpenStack.
- **No git repository yet.** Nothing has been committed.

## 5. Backlog and suggested next steps
`OPTIMIZATIONS.md` has **73 items** with priority, evidence and a likely fix. The P1 items are:
- **B1:** BGL unseen templates. Fixes: approximate template matching; mining on train plus validation (a 0.7 mining fraction gave validation about 0.73); a "novel vocabulary" risk level.
- **C12:** BGL prediction models are weak. They need node history and recency (B3), cluster context (B4) and several window sizes (B7).
- **C1 and C2:** separate calibration data from model selection, and fix risk levels with sigmoid calibration or alert-budget thresholds.
- **C3:** HDFS test-period label drift (re-replication).
- **E9:** explanation latency: run calls in parallel and deduplicate by anomaly shape.
- **E16:** year-less timestamps in ingest.
- **F1 and F3:** a proper LightGBM install, and git with CI.

Requested features: "score pasted lines" and a true label / lead-time column in the console.

A separate lab copy (`/home/sinha/code/bosch_lab`, sharing the raw data read-only) exists, so further work can avoid breaking the live demo. It's unused so far.

## 6. Where things are
- **Code:**
  - `logpulse/core/`: the generic detector; names no dataset.
  - `logpulse/app/`: the console.
  - The Day 1 code is in `logpulse/{pipeline,agents,signals,report}`.
- **LLM prompts:**
  - `core/llm.py`: `SYSTEM_GUARD`, `untrusted()`.
  - `core/describe.py`: `INSTRUCTIONS`.
  - `core/explain.py`: `INSTRUCTIONS`, `SCHEMA`.
  - `core/profile_draft.py`: `INSTRUCTIONS`, `DRAFT_SCHEMA`.
- **Docs:** `DEMO.md`, `OPTIMIZATIONS.md`, `reports/generic/REPORT.md`, `reports/llm_eval/`, `reports/profile_drafts/`, `reports/cross_dataset/PATTERNS.md`.
- **Commands:**
  - `logpulse onboard <raw> --profile <p>`
  - `logpulse query <profile> --from .. --to .. [--no-llm]`
  - `logpulse draft-profile <raw> --dataset <name>`
  - `.venv/bin/python -m logpulse.app.server`
  - tests: `.venv/bin/python -m unittest tests.test_llm tests.test_explain tests.test_profile_draft tests.test_core`
