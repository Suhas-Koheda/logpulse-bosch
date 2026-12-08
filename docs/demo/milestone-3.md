# Day 2 · Milestone 3: predict and recommend

## Five cooperating roles

| Agent | Responsibility | Evidence shown |
| --- | --- | --- |
| EDA | Describe canonical training data and analyze candidate feature columns | Split-scoped counts, mean/mode/variance, correlations, missingness, feature selection |
| Model Training | Build a source-specific frozen bundle from an approved profile | Parse quality, label checks, split metrics, calibration, selected features, trees |
| Prediction | Score known entities with frozen horizon and full-trace models | Probability, risk band, feature contributions, tree branch |
| Correlation | Group nearby entities with shared uncommon event patterns | Pairwise time/template matches and confidence heuristic |
| Recommendation | Suggest a cautious next step from prediction, correlation, and drift evidence | Action, reason, evidence confidence, expected impact |

## Workflow

Onboarding runs only when the user selects **Onboard**: validate profile/raw
input → parse and build canonical tables → check labels → build point-in-time
features → use train-only EDA to select features → fit/calibrate → evaluate
test once → freeze the bundle.

Analysis loads that bundle and scores once. Correlation adds nearby entity
evidence. If enabled, the LangGraph advisor uses read-only prediction, event,
correlation, and drift tools to produce plain-language explanation and
recommendation text. The LLM cannot alter probabilities or execute an action.
With LLM off/unavailable, the UI labels and shows tree/rules fallback output.

## Demo path

1. Start the isolated console on port 8054 with
   `.venv/bin/python -m logpulse.app.server --port 8054`.
2. Open <http://127.0.0.1:8054/> and select a dataset with a ready bundle.
3. Analyze a time range or paste a small related group of lines whose entities
   exist in that dataset's canonical tables.
4. Show risk probabilities, select an entity to review feature/tree evidence,
   then open its correlation reason and recommendation.
5. Toggle LLM explanations to compare generated text with deterministic
   fallback. Open **Model Card** for EDA and **Onboard / bundle** for split
   metrics and feature-selection details.

## Architecture references

- [`../architecture/agent-workflow.md`](../architecture/agent-workflow.md): compact flow diagram
- [`../architecture/langgraph-components.md`](../architecture/langgraph-components.md): nodes and all tool names
- [`../architecture/langgraph-advisor.svg`](../architecture/langgraph-advisor.svg): per-entity evidence advisor graph
- [`../architecture/onboarding-and-eda.md`](../architecture/onboarding-and-eda.md): full data and onboarding flow

Correlation is an association heuristic, not proof of shared root cause. The
LLM's recommendation confidence is not a calibrated probability, and expected
impact is qualitative. Correlation context does not alter the frozen model score.
