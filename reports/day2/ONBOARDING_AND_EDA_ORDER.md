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
