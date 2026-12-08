# Agent workflow at a glance

The app uses explicit user actions to route work through the LangGraph in
`logpulse/agents/workflow_graph.py`.

```mermaid
flowchart TD
  A[Profile and raw log] --> B{User action}
  B -->|EDA view| C[EDA agent: canonical training rows]
  B -->|Onboard| D[Training agent: validate input]
  D --> E[Build canonical tables]
  E --> F[Check labels and chronological splits]
  F --> G[Build point-in-time features]
  G --> H[EDA feature selection: train rows only]
  H --> I[Train, calibrate, score test once, freeze]
  I --> J[(Fingerprint bundle)]
  B -->|Analyze| K[Prediction agent: load frozen bundle]
  J --> K
  K --> L[Correlation: time and shared-template evidence]
  L --> M[Optional LangGraph advisor]
  M --> N[Recommendation and evidence UI]
  L -->|LLM off/unavailable| N
```

Onboarding routes directly to the training node. The descriptive EDA tab is a
separate route over existing canonical tables; it does not run before parsing.
Train-only statistical feature selection runs during onboarding after candidate
features exist. If parsing or label validation fails, that selection stage is
not reached.

Prediction runs once in deterministic Python and never trains. With the LLM
option enabled, the advisor receives that result plus event, correlation, and
drift evidence. Provider retries apply to explanation generation, not scoring.
LLM output is schema checked and displayed with its source; deterministic tree
and rules output remains the fallback. Neither explanations nor correlation
change a frozen model probability.

For the authoritative node/tool list see
[`langgraph-components.md`](langgraph-components.md). For detailed data and
failure paths see [`onboarding-and-eda.md`](onboarding-and-eda.md).
