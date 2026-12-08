# LogPulse

Predictive incident intelligence over system logs (Bosch hackathon). Day 1 covers HDFS_v1 only. The code is
adapter-based, so another log source can be added on Day 2 without touching the downstream modules.

The Day 2 advisor uses LangGraph (`logpulse/agents/graph.py`) with registered, read-only evidence tools. The LLM
selects prediction, event-sequence, correlation, and drift context before producing an explanation and recommendation.
Model probabilities remain from the frozen predictor; recommendations fall back to deterministic rules if the LLM is
unavailable. See `reports/day2/MILESTONE_3.md` for the architecture diagram.

For the advisor graph nodes, registered tools, provider fallback, and the live activity log format, see
[`reports/day2/LANGGRAPH_COMPONENTS.md`](reports/day2/LANGGRAPH_COMPONENTS.md). Configure Groq as the primary
provider and optionally set `OPENROUTER_API_KEY` for the OpenRouter fallback; credentials belong in the ignored
`.env` file and must never be committed.

## One command

```bash
.venv/bin/logpulse build            # raw HDFS.log -> every contract table, about 1 minute
```

After that, the remaining Day 1 steps:

```bash
.venv/bin/logpulse detect           # Anomaly Agent: detectors, evidence, evaluation (Task 2)
.venv/bin/logpulse signals          # early-signal detectors and charts (Task 3)
.venv/bin/logpulse page             # checkpoint page -> reports/hdfs_v1/checkpoint.html (Task 4)
```

Setup, done once: `uv venv .venv && uv pip install --python .venv/bin/python -e .`

The raw data goes in `data/raw/HDFS_v1/`:
- `HDFS.log`
- `preprocessed/anomaly_label.csv`
- `preprocessed/Event_traces.csv`

All three come from loghub (Zenodo record 8196385, file `HDFS_v1.zip`).

## Folder layout

```
config/logpulse.toml          single config: paths, split cut-offs, parameters (every module reads it)
logpulse/
  adapters/                   one adapter per log source (hdfs_v1.py); base.py defines the events schema
  catalog/hdfs_v1_templates.json   static template catalog (29 templates, E1-E29)
  pipeline/build.py           the build command; tables.py has the SQL for every contract table
  store.py                    read access to contract tables (DuckDB)
  evaluation/labels.py        the ONLY module that reads labels
  agents/anomaly.py           Anomaly Agent (Task 2)
  signals/early.py            early-signal detectors (Task 3)
  report/                     chart style and the checkpoint page (Task 4)
data/
  raw/                        original downloads (untouched)
  contract/hdfs_v1/           contract tables + rejects.csv + quality_report.{md,json} + build_log.json
  labels/hdfs_v1/labels.parquet   labels, kept apart from the contract tables
artifacts/hdfs_v1/            trained models (with their split config and feature list), detector outputs, charts
reports/hdfs_v1/              checkpoint page and evaluation reports
eda/                          exploratory analysis (FINDINGS.md per dataset); not used by the pipeline
```

## Data contracts (version 1)

These are Parquet files, queried with DuckDB. IDs are text, and times are epoch seconds: the naive log time,
treated as UTC.

| Table | Grain | Columns |
|---|---|---|
| `events` | log line | event_id (`hdfs_v1:HDFS.log:<line>`), ts, line_no, component, severity_raw, thread_id, body, template_id, params, block_ids |
| `template_catalog.json` | template | template_id, text, meaning, phase, actor, is_symptom (true only for E7, E20, E27, E28) |
| `block_sessions` | block | block_id, alloc_ts, first_ts, last_ts, n_events, template_sequence, count_vector (E1..E29 order), replica_nodes, confirm_lag_s (aligned with replica_nodes), split |
| `node_windows` | DataNode × 10-min bin | node, window_start, n_blocks, n_confirms, late_confirm_share, median_confirm_lag_s |
| `cluster_windows` | minute | minute, n_lines, n_blocks_allocated, delete_share, is_deletion_burst |
| `labels` (separate) | block | block_id, label, type (evaluation only), reveal_ts |

Definitions:

- **Node identity** comes from NameNode lines only: E26, plus E23 and E28. In E5 lines the IP is the upstream sender, not the receiving node.
- **"Session so far":** `logpulse.pipeline.tables.session_so_far(con, adapter, events_path, cfg, horizon_s)` returns block sessions built from events with `ts <= alloc_ts + horizon_s`.
- **`node_windows`** bins by event time, so a bin is fully known at its end:
  - `n_blocks`: distinct blocks with a NameNode line naming the node in the bin.
  - `n_confirms`: first confirmations of a replica on that node that arrived in the bin.
  - `late_confirm_share`: share of those confirmations with lag over 120 s.
  - Idle bins are emitted as rows of zeros.
- **`is_deletion_burst`:** the minute's line count is above the median plus 5 × 1.4826 × MAD of lines per minute, computed over **train minutes only**, and at least 50% of its lines are E21 or E23.
- **`reveal_ts`:** the time of the block's first anomaly-only event (E1, E7, E8, E10, E12–E15, E17, E19, E20, E24, E27–E29). If there is none, it falls back to trace end. Null for normal blocks.

## Split

The split is chronological, by block allocation time (E22). The cut-offs live in `config/logpulse.toml`:

- train: start → 2008-11-10 10:00
- validation: → 2008-11-11 01:00
- test: → end

## Rules

- Never use the log level as a symptom. WARN gives precision 0.06 on this dataset.
- Never use the `Type` or `Latency` columns from loghub as features. Type is used only for per-type evaluation.
- Only `logpulse/evaluation/labels.py` reads labels.

## Adding a source (Day 2)

1. Write `logpulse/adapters/<name>.py` subclassing `Adapter`, which defines the parser, session template, confirmation template and node regexes.
2. Register it in `adapters/__init__.py`.
3. Add `[sources.<name>]` to the config.

## Day 2 prototype

The generic console now has named EDA, model-training, prediction, correlation, and recommendation agents. A new
dataset folder can be browsed by the profile-drafting agent, which selects the raw log and relevant companion files;
review and approve a labeled profile, onboard it once, then query its frozen model. The Analyze screen shows prediction
scores, nearby event correlations, next actions, and live stage logs. See [the Milestone 3 demo guide](reports/day2/MILESTONE_3.md).

The supervised predictor needs a usable label source for a new format. A log-only profile can be drafted and inspected,
but it cannot train a supervised prediction model until labels are supplied.
