# LangGraph agents and tools

The workflow graph is `logpulse/agents/workflow_graph.py`; the per-entity
evidence advisor graph is `logpulse/agents/graph.py`. Deterministic Python
operations are registered in `logpulse/agents/day2.py` and
`logpulse/agents/tool_registry.py`. LLM-callable tools are scoped to the
specialist that needs them.

## Main workflow routes

| User action | Graph route | Result |
| --- | --- | --- |
| Model Card EDA | `START → eda → END` | Descriptive statistics over canonical training-split events |
| Onboard / bundle | `START → training → END` | Validates then invokes onboarding once; contract build, label check, train-only feature selection, training, calibration, test score, frozen bundle |
| Analyze logs | `START → prediction → correlation → recommendation → END` | Frozen-bundle scores, nearby-entity correlation, optional evidence-grounded explanation/advice |

Onboarding intentionally does not enter the descriptive EDA route first. Its
feature-selection statistics are computed inside `core/onboard.py` after the
candidate feature matrices are created. The training operation is an explicit
Python tool call outside LLM provider retries, so a provider failure cannot
repeat a resource-heavy write operation.

## Tool inventory

### EDA agent

Registered in `EDAAgent` (`logpulse/agents/day2.py`):

| Tool | Description |
| --- | --- |
| `describe_numeric_columns` | Pandas-style count, mean, standard deviation, quartiles, minimum, and maximum for numeric columns |
| `numeric_mode` | Most frequent observed numeric value per column |
| `numeric_correlation_matrix` | `DataFrame.corr()`-style numeric correlation matrix |
| `categorical_column_profile` | Cardinality, category mode, and common values |
| `missingness_report` | Missing-value counts by column |
| `training_feature_recommendations` | Train-only mean/variance/correlation analysis; removes constant and redundant columns |

Descriptive EDA reads canonical training events. Feature selection receives
only training rows from each candidate model matrix and receives no labels.

### Training agent

| Tool | Description |
| --- | --- |
| `validate_onboarding_inputs` | Check selected profile and raw-file paths before starting work |
| `train_and_freeze_bundle` | Build/reuse canonical data, validate labels, train/calibrate, score test once, save frozen bundle |

Both are registered Python tools. The app invokes validation and training in a
single controlled onboarding route; the LLM cannot repeat training during a
provider retry.

### Prediction, correlation, recommendation agents

| Agent | Python tool | Description |
| --- | --- | --- |
| Prediction | `score_frozen_query` | Score selected known entities or a time range with a frozen bundle; never trains |
| Correlation | `group_related_entities` | Group candidate entities by time proximity and shared uncommon-template evidence |
| Recommendation | `recommend_next_step` | Build a cautious next step from score, correlation, and drift evidence |

When LLM explanations are enabled, `run_query` invokes the per-entity advisor
graph with read-only context tools below. Scoring occurs once before any LLM
provider retry.

### Per-entity advisor tools

Defined in `logpulse/agents/graph.py`; they read only the current query context.

| Tool | Context returned |
| --- | --- |
| `inspect_prediction` | Frozen probabilities/risk, top feature evidence, and readable tree branch |
| `inspect_event_sequence` | Selected entity's event sequence, template descriptions, timestamps, and IDs |
| `inspect_correlations` | Bounded correlation groups, pairwise timing, and shared-template evidence |
| `inspect_drift` | Query-batch drift values, thresholds, and recommendation status |
| `submit_advisor_answer` | Structured explanation, cited IDs, correlation reason, and recommendation for schema validation |

The advisor cannot train, write files, execute shell commands, alter a model
score, or perform remediation. Groq is attempted first when configured;
OpenRouter can be the fallback. If providers fail or the output is invalid, the
UI labels and shows deterministic tree/rules fallback text.

### Profile-drafting file tools

`logpulse/agents/file_inspector.py` implements the bounded directory workflow:

| Tool | Description |
| --- | --- |
| `shell_ls_directory` | List entry names, types, and sizes beneath the user-supplied directory |
| `shell_read_context_file` | Read bounded companion metadata files; blocks raw `.log` and `.txt` files |
| `submit_file_choice` | Submit a selected log and companion paths for deterministic validation |

Raw log examples are sampled separately by the profile-drafting flow. These
tools do not expose arbitrary shell execution.

## Runtime trace

The analysis UI's **Agent activity** panel displays selected tool names, bounded
tool-result previews, provider switches, schema validation, and whether the
LLM or fallback produced the displayed text. Onboarding jobs persist their
progress and tool calls as JSON Lines under `.cache/job_logs/`; the API exposes
the trace by job ID. Credentials are not written to the job trace.

## Code map

- `logpulse/agents/workflow_graph.py` — top-level StateGraph and action routing
- `logpulse/agents/graph.py` — per-entity advisor and evidence-tool graph
- `logpulse/agents/day2.py` — specialist classes and Python tool registrations
- `logpulse/agents/tool_registry.py` — small inspectable Python registry
- `logpulse/core/query.py` — frozen scoring, context gathering, explanation call
- `logpulse/core/onboard.py` — contract, labels, feature EDA, training, freeze
- `logpulse/app/server.py` and `logpulse/app/static/index.html` — API, job logs, UI
