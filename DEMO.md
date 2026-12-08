# LogPulse: demo guide

## Start

```bash
cd /home/sinha/code/bosch
.venv/bin/python -m logpulse.app.server --port 8050      # then open http://127.0.0.1:8050/
```

Everything runs locally. The LLM (Groq) is used only if `GROQ_API_KEY` is set in `.env`.

## The console

The top bar has:
- a **dataset** picker: `hdfs_v1`, `bgl`, `bgl_nonalert`;
- status chips: bundle ready, grouping mode and entity type, the bundle fingerprint, the number of models;
- links to the **templating explainer** and the **Day 1 report**.

### 1 · Analyze logs (the main demo)

**Input:**
- **Time range** in log time (HDFS: 9–11 Nov 2008; BGL: Jun 2005–Jan 2006), or **Entity IDs** (an HDFS block id, or a BGL `node@window-start`).
- **Model:** all models, or one.
- **"Events seen so far up to" (optional):** pretend it's that moment. Features only use events up to then.
- **Show top N.**
- **LLM explanations** on or off.

**What happens when you press Run:**
1. Load the frozen bundle. Nothing is trained.
2. Pick the entities.
3. Build features from each entity's events up to its horizon.
4. Score them with every model, calibrate, and assign risk: **High** if p ≥ 0.5, **Medium** if p ≥ 0.1.
5. Compute each prediction's top contributing features and its decision-tree branch.
6. For Medium and High entities, ask the LLM for an explanation that must cite real event ids. If the LLM is off or fails, a templated reason is used instead.
7. Run the drift check on the whole batch.

**Output:**
- **Summary cards:** entities selected, time taken, "trained anything: no", and High/Medium/Low counts per model.
- **Drift banner:** the share of unseen templates and the template-mix divergence against a threshold learned for this batch size. It says "no drift" or "re-onboarding recommended".
- **Table:** the top N entities, with probability and risk per model.
- **Click a row** for:
  - the LLM explanation, with its cited event ids;
  - per-model cards: top features with ↑ or ↓ risk bars, the tree branch, the reason;
  - the entity's raw log lines. Hover a line for its template and description; cited lines are highlighted.

**How to read the models:**
- **HDFS:**
  - `h5`, `h60`, `h600`: what we know 5 s, 60 s and 10 min after the block was created (early warning).
  - `full`: the whole block's life (detection).
- **BGL:**
  - `h3600`, `h21600`: will this node raise an alert 5 min–1 h, or 5 min–6 h, after this hour?
  - `full`: is there an alert inside this hour?

### 2 · Parse raw lines

Paste raw lines and press Parse. For each line you see:
- the fields from the profile's regex;
- the timestamp;
- the message;
- the **masked key**;
- the **params** (the values that were masked);
- the **template**;
- the **entity**;
- for BGL, the label field, with the note that it never reaches features.

Things to try:
- Change a number: the template stays the same.
- Change a word: the template becomes `__unseen__`.
- Type garbage: the line is rejected, with the reason.

### 3 · Onboard / bundle

- **Onboard (reuse if unchanged):** instantly says the bundle is reused and nothing was trained. The fingerprint hasn't changed.
- **Force re-onboard:** the full pipeline with a live log. HDFS takes about 2.5 min, BGL about 5 min. Avoid it during a live demo: it uses every CPU core and creates a new bundle.
- **Metrics table:** validation and test P / R / F1 / PR-AUC, and the F1 spread over 3 consecutive validation periods.

### 4 · Model card

- The label check: positive entities per split, which must be at least 50.
- The learned drift thresholds.
- Feature statistics, including workload templates detected from the data.
- All templates with their LLM descriptions (searchable).
- The readable depth-3 trees.

### 5 · New log format

Pick a log the system has never seen (Zookeeper, OpenSSH, …) and press Draft:
1. The LLM drafts the profile once.
2. Deterministic checks validate it: parse rate, timestamps, key coverage, template count.
3. You see the drafted profile JSON.

A draft can't be onboarded until a person approves it and adds a label source. Unlabelled sources are a stated limit.

## A 5-minute demo script

1. **Parse** (HDFS): press "Load sample lines", then Parse. Show raw line → masked key → template → block entity.
2. **Analyze** (HDFS, 2008-11-11 05:00:00 → 05:10:00, LLM on; this range is cached, about 10 s):
   - point at "trained anything: no" and the drift banner;
   - click the top entity: the LLM explanation with cited lines, the top features, the tree branch, and the highlighted log lines.
3. Switch the dataset to **BGL**, analyze 2005-11-15 00:00:00 → 06:00:00 with the LLM off. The drift banner says **re-onboarding recommended**: 38% of events are templates never seen in training. Same code, different profile.
4. **Onboard / bundle:** press "Onboard (reuse if unchanged)". It finishes in about 1 s and trains nothing, because the fingerprint matched.
5. **New log format:** Zookeeper. The draft is cached, so it's instant: parse rate 100%, 74 templates.
6. **Model card:** the label check, the learned drift thresholds, the trees.

**Timing tips:**
- New time ranges with the LLM on take about 10 s per risky entity (calls are sequential). Keep "top N" at about 5, or untick LLM.
- Repeat queries are cached.

## Other demo material

| What | Command or location |
|---|---|
| Day 1 pipeline | `.venv/bin/logpulse build`, then `detect`, `signals`, `page` |
| Day 1 report | http://127.0.0.1:8050/day1 |
| Walkthrough notebook | `notebooks/01_hdfs_day1_walkthrough.ipynb` (JupyterLab on port 8888) |
| Cross-dataset study | `reports/cross_dataset/PATTERNS.md` |
| Generic-detector report | `reports/generic/REPORT.md` |
| What to optimize next | `OPTIMIZATIONS.md` |
| Onboarding from the command line | `.venv/bin/logpulse onboard data/raw/HDFS_v1/HDFS.log --profile profiles/hdfs_v1.json` |
| Query from the command line | `.venv/bin/logpulse query profiles/hdfs_v1.json --from "2008-11-11 05:00:00" --to "2008-11-11 05:10:00" --limit 10` |
| Draft a profile from the command line | `.venv/bin/logpulse draft-profile data/raw/Zookeeper/Zookeeper.log --dataset zookeeper` |
| Tests | `.venv/bin/python -m unittest tests.test_llm tests.test_explain tests.test_profile_draft tests.test_core` |
