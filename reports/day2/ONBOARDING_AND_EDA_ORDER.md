# Onboarding and EDA: actual execution order

This note describes the isolated `logpulse-agnostic` copy. It does not describe
or alter the original app on port 8053.

## What the 8054 screen means

The screen shows fingerprint `2a9b434dad6c9e89`, `needs onboarding`, and the log
`training agent selected tool: train_and_freeze_bundle` followed by
`building contract tables`.

That is consistent with the current graph. A fingerprint is a short hash of the
resolved raw-file path, file size, modification time, parser version, feature
version, and profile content hash. It says which input/configuration version is
being onboarded. It does **not** mean the input has already been parsed, EDA has
run, or a model bundle exists.

The onboarding action routes directly to the training node. That node validates
the raw file and profile, then invokes the onboarding pipeline. Onboarding
builds or reuses the contract tables first, checks labels next, and only then
builds model features. In the current implementation, the EDA feature-selection
tool runs after each candidate feature matrix is built. Therefore EDA should not
be expected before `building contract tables`; for a failing input or label
check, the feature-selection EDA is never reached.

## Contract tables

Contract tables are the normalized, dataset-independent representation that
downstream features, models, and queries consume:

| File | One row represents | Main purpose |
| --- | --- | --- |
| `events.parquet` | One parsed log event | Timestamp, stable event ID/order, template ID, severity/component fields, parameters, and message body |
| `entities.parquet` | One session or configured time window | Entity ID/type, start/end times, and chronological split |
| `event_entity.parquet` | One event-to-entity link | Connects events to one or more entities |
| `templates.json` | One mined message template | Template text and associated metadata |

Labels are stored separately from canonical events. The generic parser and
contract builder use the selected profile for line format, timestamps, entity
keys, grouping, masks, and split settings. Template mining uses the configured
training period. These tables are written as Parquet so DuckDB and the feature
pipeline can read them efficiently.

## Onboarding sequence in code

```mermaid
flowchart TD
    A[UI: Onboard] --> B[LangGraph routes to Training node]
    B --> C[Validate profile and raw file]
    C --> D[Build or reuse contract tables]
    D --> E[Build labels and check positive counts]
    E -->|check passes| F[Build candidate point-in-time feature matrix]
    F --> G[EDA tool selects columns from train rows only]
    G --> H[Fit and calibrate models; evaluate test once]
    H --> I[Freeze fingerprinted bundle]
    E -->|check fails| X[Stop onboarding; no feature EDA/model fit]
```

The dedicated LangGraph `eda` node is a separate `action="eda"` route for
descriptive summaries on already-built canonical tables. The onboarding route
does **not** run that node first. During onboarding, feature selection is instead
called directly through the EDA agent's Python tool registry from
`core/onboard.py`:

1. `FeatureSpec` builds candidate features.
2. Only `X[train]` and feature names are passed to
   `training_feature_recommendations`.
3. The deterministic selector removes constant and highly correlated columns.
4. The chosen column indices are stored and reused for validation, test, and
   later queries.

So there are two different EDA operations: descriptive EDA over canonical
training events, and train-only feature selection during model onboarding.

## Tool names and responsibility

| Stage | Tool | What it does |
| --- | --- | --- |
| EDA | `describe_numeric_columns` | Pandas-style numeric summary statistics over a bounded training-event sample |
| EDA | `numeric_mode` | Most frequent observed numeric value per column |
| EDA | `numeric_correlation_matrix` | `df.corr()`-style correlation matrix over numeric columns |
| EDA | `categorical_column_profile` | Category cardinality and common values |
| EDA | `missingness_report` | Null counts for sampled canonical columns |
| EDA / onboarding | `training_feature_recommendations` | Deterministic selection of nonconstant, low-redundancy features using training rows only |
| Training | `validate_onboarding_inputs` | Check profile and raw-file existence before onboarding |
| Training | `train_and_freeze_bundle` | Build contracts, validate labels, fit/calibrate, score test once, and freeze a bundle |
| Prediction | `score_frozen_query` | Query already-trained models without training |
| Correlation | `inspect_correlation_candidates` | Read computed groups and their measured pairwise timing/template evidence |
| Recommendation | `inspect_recommendation_context` | Read model, correlation, and drift evidence for a recommendation |
| Agent output | `submit_agent_output` | Submit role output for schema validation |

The folder-selection tools are a separate profile-drafting workflow:
`shell_ls_directory` (list names/types/sizes),
`shell_read_context_file` (read bounded companion metadata files), and
`submit_file_choice` (submit a chosen log/context selection). They do not
read the raw log during directory listing; the profile sampler separately
selects bounded log examples after file choice.

## Dataset-agnostic boundary and current limitation

The generic pipeline consumes a profile rather than selecting a parser by
dataset name. Profiles describe the input schema and grouping; common ingestion,
templating, contract, feature, and training code processes them. The HDFS Day 1
adapter/catalog remains a separate legacy implementation.

The feature selection logic is generic and statistical, but the end-to-end
workflow is not a single LLM that autonomously chooses arbitrary operations.
`@tool` calls expose bounded computations to role models; parsers, table builds,
correlation calculations, feature selection, and model fitting remain explicit
Python tools. The LLM can interpret tool results; it does not rewrite or execute
generated parser code.

No onboarding, full-data processing, or test suite was run to prepare this
write-up. The 8054 screen's shown log reaches contract-table construction; it
does not yet establish whether labels pass or whether feature-selection EDA will
run for this dataset.

Onboarding activity is appended to `.cache/job_logs/<job-id>.jsonl` (ignored by
Git), including agent messages, tool calls, build progress, errors, and captured
pipeline stdout. `GET /api/job-logs/<job-id>` retrieves a trace after a page
refresh or app restart; the Onboard panel links to it. Tool previews are bounded
in the live activity UI. These traces can contain dataset-derived output, but
provider credentials are not written to them.

## Full product flow

There are two user journeys: preparing a new source and analyzing a source that
already has a frozen bundle. They share profiles and canonical tables, but
analysis never silently starts onboarding.

### A. New source: directory to approved profile

1. The user gives a file or directory in **New log format**.
2. If given a directory, the file-inspector agent can call
   `shell_ls_directory` to list child names/types/sizes and
   `shell_read_context_file` to inspect bounded companion metadata (for example
   CSV headers or documentation). Raw `.log` and `.txt` contents are blocked
   from these file-selection tools. It submits a choice via
   `submit_file_choice`.
3. The profile-drafting LLM receives bounded samples from the chosen log and
   relevant companion context as untrusted data. It drafts declarative parsing
   fields: line regex, named groups, timestamp format, entity grouping/key,
   masks, and optional label source.
4. Deterministic validation parses a bounded sample and checks timestamps,
   entity keys, ordering, and template coverage. The draft remains a draft for
   human review; it is not executable model-written parser code.
5. The user approves/edits the profile and starts **Onboard / bundle**.

### B. Onboard: approved profile to frozen bundle

```mermaid
flowchart TD
  A[Approved profile + raw log] --> B[Training node: validate inputs]
  B --> C[Fingerprint input/profile versions]
  C -->|matching frozen bundle| R[Reuse bundle; no training]
  C -->|new/forced onboarding| D[Parse lines using profile]
  D --> E[Mask variable values; mine templates from training period]
  E --> F[Write canonical Parquet tables and quality/reject report]
  F --> G[Load labels separately; check positive counts by split]
  G -->|too few positives or parse guard fails| X[Stop and report reason]
  G -->|passes| H[Build point-in-time candidate feature matrices]
  H --> I[EDA selects columns from training rows only]
  I --> J[Fit horizon and full-trace models]
  J --> K[Calibrate, choose validation threshold, build readable tree]
  K --> L[Score test once; save metrics and drift reference]
  L --> M[Freeze bundle with manifest and hashes]
```

The fingerprint is a cache/version key (raw path, size, modification time,
parser version, feature version, profile hash). It is not a successful-ingestion
or model-ready flag. Contract building has a parse-rate guard; labels have a
minimum-positive-count guard. Either may stop before feature EDA. A successful
bundle is stored under `bundles/<dataset>/<fingerprint>/` and includes the
profile, templates, feature specifications, selected feature columns, models,
calibrators, trees, metrics, and manifest. Query-time prediction only loads this
bundle.

### C. Analyze: request to evidence-backed result

1. **Input.** The UI sends either entity IDs/time range or a pasted group of
   lines. Pasted lines are parsed with the selected approved profile to find
   entity IDs. The existing query path scores entities that are present in the
   canonical dataset; pasted text is not appended to canonical tables and does
   not by itself create a newly trained model.
2. **Prediction.** The Prediction Agent loads the frozen bundle, builds the
   applicable point-in-time feature rows, scores each configured horizon and
   full trace, applies calibration/risk thresholds, and attaches feature
   contributions and a readable tree branch. It also runs a drift check. It
   never trains.
3. **Correlation.** The Correlation Agent receives scored entities plus nearby
   canonical entity/event evidence. Deterministic pair matching uses the
   configured time window and shared uncommon templates to produce candidate
   groups, links, and a confidence heuristic. This is association evidence,
   not causal proof. It does not alter model probabilities.
4. **Optional LLM explanation.** If enabled, the advisor graph receives bounded
   snapshots from the prediction, event-sequence, correlation, and drift
   context tools. The model calls required tools and submits structured output.
   The UI shows tool names, bounded tool output previews, and whether output
   passed schema validation.
5. **Recommendation.** The Recommendation Agent uses the model evidence,
   correlation evidence, and drift to produce a cautious action, reason,
   confidence, and qualitative expected impact. The UI labels LLM output versus
   deterministic fallback. The advisor has no write, training, remediation, or
   arbitrary shell tools.
6. **Display.** The analysis page shows risk-count summaries, ranked entities,
   plain-language explanation, correlation rationale, recommendation, raw
   evidence/citations, and expandable technical details (features/tree path).
   Disabling the LLM leaves numeric scores unchanged and shows the tree and
   deterministic correlation/recommendation reasons.

### Graph routing and agent boundaries

`logpulse/agents/workflow_graph.py` compiles the top-level LangGraph. It routes
`action="eda"` to the descriptive EDA node, `action="onboard"` directly to the
training node, and `action="analysis"` to prediction → correlation →
recommendation. The EDA node does not precede onboarding in this implementation.
Training runs the EDA feature-selection tool internally after candidate
features are built. Role-scoped LangChain `@tool`s expose calculations/context
to the LLM; `ToolRegistry` Python tools implement deterministic operations.
They are two connected but distinct tool layers.

In the interactive analysis path, `run_query` performs model scoring, evidence
attachment, drift, and deterministic correlation/recommendation setup. The
LangGraph workflow then provides the specialist LLM interpretation over those
results. Exact tool registration and routing can be inspected in
`logpulse/agents/workflow_graph.py`, `logpulse/agents/day2.py`, and
`logpulse/agents/tool_registry.py`.

## Failure and fallback behavior

| Failure point | Expected result |
| --- | --- |
| Raw path missing or points to a directory | Input validation stops before contract building; fix the profile path. |
| Profile regex does not match enough lines | Contract build writes a bounded rejects report and stops at the parse-rate guard. |
| Contract tables absent for standalone EDA | EDA reports that the dataset must be onboarded first. |
| Label source missing/invalid or positives below minimum | Onboarding stops before model feature creation and records the label check. |
| New/changed fingerprint | Rebuild canonical tables and proceed through onboarding; existing bundle may not be reused. |
| No LLM key/provider or invalid LLM response | Deterministic pipeline result remains; analysis uses tree/rules fallback. |
| Query asks for an entity not present in canonical data | It cannot be scored from the frozen dataset; onboard the source or query known entities. |

## Quick explanation for a milestone demo

“A profile describes how a log line is parsed and how events are grouped. The
parser turns the source into canonical event, entity, and link tables. The
training action then checks labels, builds point-in-time features, uses
train-only EDA to remove constant/redundant columns, trains and calibrates
horizon models, evaluates the held-out test split once, and freezes a
fingerprinted bundle. For analysis, the prediction agent loads that bundle,
correlation finds nearby entities with matching event patterns, and the
optional LangGraph advisor calls evidence tools to explain the result and
recommend a next step. Scores stay from the frozen model; the LLM supplies
grounded prose and never executes remediation.”
