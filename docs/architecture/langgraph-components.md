# LangGraph agents and tools

## Graphs

- `agents/workflow_graph.py`: `run_workflow`, action routing for `eda`, `onboard`, `analysis`; specialist nodes for EDA, training, prediction, correlation, recommendation. Optional LLM interpretation never repeats scoring or training.
- `agents/graph.py`: `run_advisor_graph`, per-entity evidence advisor with bounded read-only tools and schema validation, one repair attempt, provider fallback.
- `agents/day2.py`: `EDAAgent`, `ModelTrainingAgent`, `PredictionAgent`, `CorrelationAgent`, `RecommendationAgent`, `DatasetAdvisorAgent`, and per-agent `ToolRegistry` wiring.
- `agents/dataset_advisor.py`: read-only dataset profile, template, canonical event, timeline, frozen-prediction tools.
- `agents/file_inspector.py`: bounded file/directory inspection for profile drafting; raw logs are sampled separately; no arbitrary shell or arbitrary path reads.
- `agents/tool_registry.py`: small named `AgentTool` + `ToolRegistry`, not a general plugin framework.

## Main workflow routes

| Action | Route | Result |
| --- | --- | --- |
| `eda` | `START → eda → END` | Canonical event summaries + train-only feature analysis on an onboarded dataset |
| `onboard` | `START → training → END` | Validate, contract build, labels, features, train-only selection, calibration, test score, freeze |
| `analysis` | `START → prediction → correlation → recommendation → END` | Frozen scores + event/correlation/drift evidence + recommendation + optional explanation |

## EDA tools

Registered in `EDAAgent`:

- `describe_numeric_columns`
- `numeric_mode`
- `numeric_correlation_matrix`
- `categorical_column_profile`
- `missingness_report`
- `training_feature_recommendations`

Standalone EDA reads canonical events. Feature selection receives only training rows from each candidate matrix and no labels.

## Training tools

- `validate_onboarding_inputs`: selected profile and raw file exist and profile loads.
- `train_and_freeze_bundle`: run `core.onboard.onboard`, reusing a matching frozen bundle unless forced.

Training is one explicit deterministic tool call outside provider retries. Provider failures cannot repeat writing or resource-heavy onboarding.

## Prediction, correlation, recommendation

- `PredictionAgent.score_frozen_query`: score known entities or time range with frozen models; no query-time training.
- `CorrelationAgent.group_related_entities`: time proximity + shared uncommon-template evidence.
- `RecommendationAgent.recommend_next_step`: cautious recommendation from score, correlation, drift, optional advisor output.

Scoring runs once. Provider retries apply to explanation generation only.

## Per-entity advisor tools

- `inspect_prediction`: frozen probability/risk, top features, readable tree branch.
- `inspect_event_sequence`: selected entity events, template descriptions, timestamps, IDs, nearest context passed to the advisor.
- `inspect_correlations`: bounded correlation group + pair evidence.
- `inspect_drift`: batch drift + reasons + thresholds.
- `submit_advisor_answer`: structured verdict, explanation, cited event IDs, correlation reason, recommended action, reason, confidence, expected impact.

Cited event IDs must exist in the entity's events. Required evidence tools must be called before final submission. No shell, arbitrary file access, model writes, training, score changes, remediation, or arbitrary tools are exposed.

## Profile-drafting tools

- `shell_ls_directory`: bounded names/types/sizes under supplied directory.
- `shell_read_context_file`: bounded companion CSV/README/JSON/YAML/XML reads; raw logs blocked.
- `submit_file_choice`: selected log + companion paths, checked against actual listing and allowed types.

Names retain `shell_` prefixes for LangChain tooling; no shell execution exists.

## Dataset advisor

`DatasetAdvisorAgent` accepts one approved dataset name, searches generated templates and canonical events, inspects exact entity timelines, reads profile/model context, and requests frozen prediction. It returns evidence + uncertainty + used tool outputs; deterministic evidence search is the fallback. It does not read labels or invent root causes.

## Runtime trace

Jobs are in-memory per process; persistent JSON-lines logs are under `.cache/job_logs/`. `GET /api/job-logs/<id>` returns them. LLM calls use `core.llm` cache + trace when provider calls occur. Provider credentials are not written to job traces.

## Code map

- `core/query.py`: frozen scoring, context gathering, evidence, correlation, recommendation, output.
- `core/onboard.py`: contracts, labels, feature EDA, training, freezing, test scoring.
- `core/profile_draft.py`: LLM draft + deterministic validation + one revision; draft requires human approval.
- `app/server.py` + `app/static/index.html`: local HTTP API + console.
