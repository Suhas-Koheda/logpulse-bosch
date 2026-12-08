# LogPulse local demo guide

## Start

From the repository root:

```bash
.venv/bin/python -m logpulse.app.server --port 8054
```

Open <http://127.0.0.1:8054/>. The server binds to localhost. LLM-assisted
explanations are optional and require configured provider credentials; the
predictor and deterministic fallback work independently of the LLM.

## Console tabs

### Analyze logs

Select **Predict a raw log** or **Analyze a time gap**. The raw-log panel parses
the supplied lines with the selected profile and scores entity IDs that already
exist in the onboarded canonical tables. For new data, draft/review a profile
and onboard it first. The time-range panel queries known entities by start time.

The query loads the frozen bundle and scores its configured horizons plus the
full-trace model. Each summary card is a count of entities in each risk band;
open a row for its probability, feature evidence, readable tree branch, event
sequence, correlation reason, and recommended next action. Enable the LLM
checkbox for plain-language explanation, correlation reasoning, and a
recommendation. The LLM does not change model probabilities. If it is disabled
or unavailable, the UI labels the decision-tree and rules-based fallback.

### Parse raw lines

Inspect how the selected profile extracts timestamp, fields, masked values,
templates, and entity keys. Parsing here is a preview; it does not add lines to
the canonical dataset or train a model.

### Onboard / bundle

Onboarding is explicit. It validates the raw file and profile, builds or reuses
contract tables, checks labels, creates point-in-time features, applies
train-only statistical feature selection, fits/calibrates models, scores test
once, and freezes a fingerprinted bundle. Progress and tool calls appear in the
job log; a persistent trace is saved under `.cache/job_logs/` and linked in the
panel. Re-onboarding may take several minutes and requires additional memory.

### Model card

Review the chronological split, bundle fingerprint, validation/test metrics,
numeric `describe()` and `mode()` statistics, correlations, category profiles,
missingness, train-only feature selection statistics, drift reference, template
catalog, and readable trees.

### New log format

Provide a file or directory. For directories, the file-selection tools list
names and inspect bounded companion metadata; raw log files are sampled
separately for declarative LLM profile drafting. The resulting profile is
validated deterministically and must be reviewed before onboarding.

## Architecture and evidence

- [`../architecture/onboarding-and-eda.md`](../architecture/onboarding-and-eda.md): complete product flow, data contracts, EDA order, and failure paths.
- [`../architecture/langgraph-components.md`](../architecture/langgraph-components.md): graph boundaries and registered tool inventory.
- [`milestone-3.md`](milestone-3.md): concise milestone walkthrough.

No fixed demo dates or host-specific filesystem paths are required; use the
date range shown by the selected dataset in the UI.
