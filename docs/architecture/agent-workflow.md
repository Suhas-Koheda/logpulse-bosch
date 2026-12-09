# Agent workflow

`logpulse/agents/workflow_graph.py` routes explicit user actions through a LangGraph `StateGraph`. Deterministic Python does scoring, feature building, contract construction, correlation calculations, feature selection, training, and persistence. LLM agents interpret evidence; they do not change frozen probabilities or execute remediation.

```text
Approved profile + raw log
          │
          ├── EDA ──> EDAAgent ──> canonical event summaries
          │
          ├── Onboard ──> ModelTrainingAgent ──> validate
          │                                      ├── canonical tables
          │                                      ├── labels + chronological splits
          │                                      ├── point-in-time features
          │                                      ├── train-only feature selection
          │                                      ├── train + calibrate
          │                                      ├── score test once
          │                                      └── freeze fingerprint bundle
          │
          └── Analyze ──> PredictionAgent ──> frozen scores + evidence
                              └──> CorrelationAgent ──> related-event groups
                                      └──> RecommendationAgent ──> cautious next step
                                              └──> optional per-entity LangGraph advisor
```

Onboarding routes directly to training; it does not run descriptive EDA first. During onboarding, feature selection receives training rows only and no labels. Standalone EDA runs on already-built canonical tables. Analysis loads a matching frozen bundle and never trains.

With an LLM enabled, the per-entity advisor can call read-only `inspect_prediction`, `inspect_event_sequence`, `inspect_correlations`, `inspect_drift`, then `submit_advisor_answer`. Output must match the schema; invalid output or provider failure falls back to tree/rules output. Correlation is association, not proof of shared root cause. See [LangGraph components](langgraph-components.md).
