# LogPulse

LogPulse helps operators find unusual patterns in system logs. It turns log lines into structured events, scores risk, connects related events, and explains the evidence.

## Run the web app

You need Python 3.11 or newer and `uv`.

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e .
uv pip install --python .venv/bin/python lightgbm drain3 scipy
.venv/bin/python -m logpulse.app.server --port 8054
```

Open <http://127.0.0.1:8054/>. Log data and model bundles are not included in the repository; add a dataset and profile before onboarding it. LLM explanations are optional. Without an LLM key, the app uses its built-in explanations and recommendations.

## How it works

1. A dataset profile describes the log format, entity IDs, time splits, and labels.
2. Onboarding parses the logs into canonical tables, analyzes features, trains and saves models.
3. Analysis uses the saved models to score entities and check for drift. It does not train again.
4. Correlation and recommendation agents add related-event evidence and suggested next steps.

The main workflow has five agents: EDA, model training, prediction, correlation, and recommendation. Separate advisors answer dataset questions and explain predictions. Their tools and limits are documented below.

## Read more

- [Agent and tool list](docs/architecture/langgraph-components.md)
- [Workflow diagram](docs/architecture/agent-workflow.md)
- [Data, onboarding, and EDA guide](docs/architecture/onboarding-and-eda.md)
- [Console guide](docs/demo/console-guide.md)
- [Day 2 presentation](reports/day2/8054_PRESENTATION.html)

The repository includes a profile-driven generic pipeline and an HDFS-specific Day 1 pipeline. Raw logs, generated tables, model bundles, caches, and API keys stay local and should not be committed.
