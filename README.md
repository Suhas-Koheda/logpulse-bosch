# LogPulse

Predictive incident intelligence over system logs. LogPulse turns a profiled log
source into canonical event/entity tables, analyzes training data, trains
chronological calibrated risk models, and serves evidence-grounded predictions
with correlation context and optional LLM explanations.

This repository contains two related implementations:

- **Generic core and Day 2 console:** profile-driven parsing, template mining,
  EDA, feature selection, frozen model bundles, prediction, correlation, and
  recommendations.
- **HDFS Day 1 pipeline:** the original HDFS-specific adapter, template catalog,
  anomaly rules, early signals, and checkpoint report.

The [documentation index](docs/README.md) links the setup guide, architecture,
tool inventory, milestone demo, and research reports. The generic implementation is described in
[`docs/architecture/onboarding-and-eda.md`](docs/architecture/onboarding-and-eda.md).
The named agents and their registered tools are described in
[`docs/architecture/langgraph-components.md`](docs/architecture/langgraph-components.md).
See [`docs/demo/console-guide.md`](docs/demo/console-guide.md) for local setup
and the current console workflow.

## Start the local console

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m logpulse.app.server --port 8054
```

Open <http://127.0.0.1:8054/>. Optional LLM explanations need provider
credentials in the ignored `.env` file; see [`.env.example`](.env.example).
The app can serve without an LLM provider and uses deterministic explanations
and recommendations as fallback.

## Generic workflow

1. Choose an existing profile or draft and review one for a new log format.
2. Onboard once to parse the source, build canonical tables, check labels, run
   train-only feature analysis, fit/calibrate models, score test once, and freeze
   the fingerprinted bundle.
3. Analyze selected entities or a time range with the frozen bundle. Queries do
   not train models.

CLI commands are available through `logpulse --help`; examples and limitations
are in the demo guide and Day 2 architecture notes.

## Repository map

| Path | Contents |
| --- | --- |
| `logpulse/core/` | Generic ingestion, profiles, templates, canonical tables, features, EDA, training, query, drift, and LLM support |
| `logpulse/agents/` | Agent classes, Python tool registries, file inspection, and LangGraph workflow/advisor graphs |
| `logpulse/app/` | Local HTTP console and static UI |
| `logpulse/{adapters,pipeline,signals,report,evaluation}/` | HDFS Day 1 implementation |
| `profiles/` | Dataset profiles and reviewed profile drafts |
| `docs/` | Architecture, agent/tool inventory, onboarding guide, and demo notes |
| `reports/`, `eda/`, `notebooks/` | Published results and exploratory research artifacts |
| `tests/` | Unit and integration tests (not run as part of this cleanup) |

Raw datasets, bundles, caches, environment files, and runtime traces are local
or ignored; do not commit them.
