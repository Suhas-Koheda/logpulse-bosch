# LogPulse

LogPulse reads logs described by a JSON profile, mines event templates, trains frozen anomaly models, scores entities, correlates related events, explains evidence, and recommends cautious next steps. It has no source-specific log format requirement; profiles describe regex, timestamps, entity grouping, labels, splits, and horizons.

## Requirements

- Python 3.11 or newer
- `uv`

## Install

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e .
cp .env.example .env  # optional; add provider keys only for LLM explanations
```

LLM features are optional. With `LLM_PROVIDER=none`, scoring, correlation, drift checks, recommendations, and deterministic explanations still work.

## Run the Day 2 app

```bash
.venv/bin/python -m logpulse.app.server --port 8054
```

Open <http://127.0.0.1:8054/>. The server binds to localhost. An equivalent installed command is `.venv/bin/logpulse-app --port 8054`.

The app provides:

1. Analyze logs: select known entities or a time range, inspect probabilities, evidence, correlation, drift, explanation, and recommendation; optional LLM explanations never change model scores.
2. Parse raw lines: preview profile fields, masking, templates, and entity keys without adding events.
3. Onboard / bundle: validate a profile and raw log, build canonical tables, check labels, select features using train rows only, train and calibrate models, score test once, and freeze a fingerprinted bundle. Analysis never trains.
4. Model card: inspect split, metrics, feature selection, templates, trees, EDA, and drift reference.
5. New log format: draft a profile for a file or directory, validate it deterministically, review it, and approve onboarding. LLM drafting needs a configured provider.

## CLI

```bash
# LLM-assisted profile draft for human review
.venv/bin/logpulse draft-profile data/raw/app.log \
  --dataset app --out profiles/drafts/app.json

# Onboard once; unchanged fingerprint reuses the bundle
.venv/bin/logpulse onboard data/raw/app.log --profile profiles/app.json

# Score existing entities without training
.venv/bin/logpulse query profiles/app.json \
  --from "2024-03-03 00:00:00" --to "2024-03-03 12:00:00" \
  --model full --limit 20 --no-llm

# Describe templates in an existing frozen bundle
.venv/bin/logpulse describe profiles/app.json
```

`onboard` accepts `--force`. `query` accepts `--entities ID[,ID...]` or `--from`/`--to`, `--model`, `--now`, `--json`, `--limit`, `--no-llm`, and `--raw`. `draft-profile` accepts `--label-file`, `--seed`, and `--out`. `python -m logpulse` uses the same commands. `logpulse --help`, `logpulse query --help`, and the other subcommand `--help` output list current options.

## Layout

```text
logpulse/
  app/          local HTTP API + static console
  agents/       Day 2 agents, evidence tools, LangGraph workflows
  core/         profiles, ingestion, templates, contracts, features,
                training, query, explanation, LLM, storage boundary
  catalog/      packaged source templates
config/         default runtime configuration
profiles/       approved profiles + reviewable drafts
tests/          pytest acceptance and regression tests
docs/           current architecture and operating guides
eda/            standalone research scripts + retained research outputs
reports/        retained generated reports
artifacts/      generated evaluation outputs
```

Runtime data, canonical tables, frozen bundles, caches, traces, generated dashboards, and secrets are not source. `.env`, `data/`, `bundles/`, `.cache/`, `traces/`, `artifacts/`, `reports/`, and `eda/` outputs must not be committed unless a separate artifact-retention decision says so. Currently some retained research outputs are tracked; no output is removed by this refactor.

Canonical tables are `events`, `entities`, `event_entity`, `templates`, and separate label data. Frozen bundles contain profile, templates, feature specs, selected columns, LightGBM models, calibrators, trees, metrics, drift reference, and manifest. Fingerprints include raw path, file size, modification time in nanoseconds, parser version, feature version, and profile content hash. Labels are not feature inputs.

## Database boundary

No application module imports DuckDB. `logpulse.core.storage` owns backend connections, SQL-string quoting, and scan expressions. The shipped backend is DuckDB with Parquet canonical tables. SQL dialect used by feature, label, contract, drift, query, and agentic SQL is DuckDB SQL; this boundary does not by itself make every query portable to another database. Source-log formats are independent of which database backend stores canonical tables only insofar as a backend implements the storage contract and SQL dialect; no second backend is shipped.

## Checks

```bash
.venv/bin/ruff check logpulse tests
.venv/bin/ruff format --check logpulse tests
.venv/bin/pytest
.venv/bin/mypy logpulse tests
```

Ruff, pytest, and Mypy are development dependencies. Lint, format, type checking, tests, and packaging checks are separate; Ruff does not check types. Type checking uses a ratchet: remaining legacy inference findings must not increase.

## Configuration

`config/logpulse.toml` contains defaults. `.env.example` documents LLM provider keys and options; real `.env` values are loaded when present, while real environment variables win. `LLM_PROVIDER=none` or `off` disables all LLM calls.

## Documentation

- [Documentation index](docs/README.md)
- [Architecture](docs/architecture/langgraph-components.md)
- [Onboarding and EDA](docs/architecture/onboarding-and-eda.md)
- [Console guide](docs/demo/console-guide.md)
- [Day 2 workflow](docs/demo/milestone-3.md)
