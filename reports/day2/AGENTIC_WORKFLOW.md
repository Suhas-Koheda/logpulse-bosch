# LogPulse agent workflow (isolated dataset-agnostic copy)

This document describes the implementation in `logpulse-agnostic`. It does not
change or describe the currently running `logpulse` checkout.

## Flow

```mermaid
flowchart TD
    A[Input: dataset profile + canonical tables] --> B[EDA specialist]
    B -->|training split only: describe, corr, missingness, categories| C[Training specialist]
    C -->|profile + raw log| D[Generic deterministic parser]
    D --> E[Canonical events, entities, event links]
    E --> F[Training feature matrix]
    F --> G[EDA feature selector: train rows only]
    G --> H[Train, calibrate, evaluate, freeze bundle]
    H --> I[Prediction specialist: frozen bundle]
    I --> J[Correlation specialist]
    J --> K[Recommendation specialist]
    K --> L[UI: scores, evidence, correlation reason, next step]
```

The compiled `StateGraph` lives in `logpulse/agents/workflow_graph.py`. Its nodes
are `eda`, `training`, `prediction`, `correlation`, and `recommendation`. EDA can
run alone, onboarding runs the training node, and analysis runs prediction →
correlation → recommendation. Each LLM node gets only its own LangChain
`@tool`s. Groq is tried first when configured; OpenRouter is the shared fallback.
The fallback and trace configuration are read from `logpulse/core/llm.py`.

## Scoped tools

### LLM file-selection tools

When the user supplies a directory, a separate LangGraph file-selection agent gets:

| Tool | Description |
| --- | --- |
| `shell_ls_directory` | List entries, file types, and sizes under only the user-supplied directory. It accepts no arbitrary shell command or path. |
| `shell_read_context_file` | Read a bounded CSV/Markdown/JSON/YAML/XML companion file; `.log` and `.txt` raw logs are blocked. |
| `submit_file_choice` | Submit one selected log path and bounded companion-file paths for deterministic validation. |

After selection, the ordinary profile-drafting sampler provides bounded log examples to the profile LLM. The folder tools do not read the raw log.

| Specialist | LLM-callable tools | What the tool returns |
| --- | --- | --- |
| EDA | `describe_numeric_columns`, `numeric_correlation_matrix`, `categorical_column_profile`, `missingness_report` | Descriptive summaries of a bounded sample from canonical training events |
| Training | `train_and_freeze_bundle` | Explicit onboarding result; core onboarding creates candidate features and invokes `training_feature_recommendations` on train-only rows |
| Prediction | `score_frozen_entities` | Existing query output from a frozen bundle; no query-time training |
| Correlation | `inspect_correlation_candidates` | Existing groups and measured pairwise timing/template evidence |
| Recommendation | `inspect_recommendation_context` | Model scores, correlation context, current recommendation, and drift evidence |

Each model submits a schema-checked JSON result through the internal
`submit_agent_output` tool. Tool inputs are scoped to the relevant stage; log and
tool content is marked as untrusted data. Deterministic core functions still do
parsing, statistics, feature construction, scoring, and pair matching. The LLM
interprets the outputs and cannot change a frozen model probability.

## Dataset-agnostic parsing boundary

For a new source, `logpulse/core/profile_draft.py` asks the LLM to draft a
*declarative profile*: a line regex with named fields, timestamp format and
optional year, entity grouping/key expression, masks, and label source. The
draft is checked on a bounded sample and needs human approval. The generic
`logpulse/core/ingest.py` parser interprets the approved profile with ordinary
regex and timestamp code. No LLM-generated Python is executed, and no new
source-specific parser is added by this workflow. Generic template mining stays
in `logpulse/core/templating.py` (Drain3, trained on the configured training
period). The older HDFS Day 1 adapter/template catalog remains a separate legacy
path and is not the generic parser architecture.

## EDA → training feature selection

`EDAAgent._training_frame()` reads the canonical `events.parquet`, joins
`event_entity.parquet` and `entities.parquet`, and filters `entities.split =
'train'` before sampling. It does not read raw files or labels. It reports
numeric `describe` statistics, numeric correlations, category cardinality and
frequencies, and null counts. These general EDA summaries are descriptive and
are not themselves the feature matrix.

During onboarding, `core/onboard.py` creates each model's candidate feature
matrix with the existing point-in-time feature builder. It passes only `X[train]`
and feature names to `core/eda.py::select_training_features`. The selector
drops constant columns and redundant columns above the configured absolute
correlation threshold, using only feature values and no labels. The persisted
`feature_selection.json` and model metadata record selected columns and the
reason. Validation and test matrices are transformed with those frozen column
indices. This ensures EDA informs actual training inputs without using
validation/test outcomes or labels to select features.

Limit: the LLM EDA summary does not directly author feature names or modify the
selection algorithm. Selection is a deterministic statistics-based tool so the
same training data and configuration produce the same selected columns.

## Boundaries and limitations

- The prediction graph node wraps the established `run_query`; it does not
  duplicate feature building, model loading, calibration, or scoring.
- Existing deterministic correlation and recommendation data are produced by
  core query logic. The later graph nodes add evidence-based LLM reasoning and
  display reasons; they do not prove causality.
- The training node can run onboarding only when called by the onboarding UI
  action. It may take substantial time for a full raw dataset.
- The LangGraph role models are optional. If no provider is configured or calls
  fail validation, the core deterministic result remains available.
- No full data run, training job, or test suite was run while preparing this
  copy. Only syntax/import checks are intended for this change.
