# Day 2 · Milestone 3: Predict & Recommend

## Five named agents

| Agent | Job | Evidence/output |
|---|---|---|
| EDA | Summarize existing canonical tables; never rereads raw data or labels | Event/template counts, time range, entity split counts, frequent templates |
| Model Training | Onboard a source once and freeze a fingerprinted bundle | Label checks, trained models, calibration, readable trees, test metrics |
| Prediction | Score a selected time range or entity IDs with a frozen bundle | Per-horizon probability, risk, feature contributions, decision-tree branch |
| Correlation | Group displayed predictions within ten minutes when they share an uncommon template | Incident candidate, confidence, time distance, shared-template evidence; LLM gives a plain-language reason when enabled |
| Recommendation | Turn model, correlation, and drift context into a next step | LLM action, reasoning, evidence confidence, expected impact; deterministic fallback when LLM is off/unavailable |

The web app coordinates prediction, correlation, reasoning, and recommendation for each query. EDA is shown in **Model Card**. Model training is started from **Onboard / bundle**. When the LLM option is enabled, the **LangGraph advisor** runs a bounded tool-calling loop for each displayed entity. Its registered read-only tools are `inspect_prediction`, `inspect_event_sequence`, `inspect_correlations`, and `inspect_drift`; the LLM selects/calls these tools, then returns a schema-checked explanation, correlation reason, and recommended next step. Groq is the configured primary provider, with optional OpenRouter fallback (`openrouter/free` by default). The activity panel records selected tools, bounded tool outputs, schema validation, provider switches, and the final result. The Recommendation Agent presents the generated suggestion. If all providers or graph dependencies are unavailable, the UI shows the decision-tree branch and deterministic recommendation fallback. No shell, training, write, or remediation tools are exposed to the advisor. See [`LANGGRAPH_COMPONENTS.md`](LANGGRAPH_COMPONENTS.md) for the node-by-node details.

## Current architecture

![LangGraph evidence advisor with registered tools](langgraph_advisor.svg)

The diagram above shows the real tool-calling graph implemented in `logpulse/agents/graph.py`.

```mermaid
flowchart LR
  U[User dataset folder] --> FI[File inspector tools: list and sample]
  FI --> PD[Profile drafting agent]
  PD --> AP[Human review and approval]
  AP --> MT[Model training agent]
  MT --> FB[(Frozen, fingerprinted bundle)]
  U2[Raw log lines or time range] --> PA[Prediction agent]
  FB --> PA
  PA --> CA[Correlation agent: rules + time/template evidence]
  CT[(Nearby canonical events)] --> CA
  PA --> LR[LangGraph advisor: LLM selects registered evidence tools]
  CA --> LR
  PA --> LR
  LR -.-> T1[inspect_prediction]
  LR -.-> T2[inspect_event_sequence]
  LR -.-> T3[inspect_correlations]
  LR -.-> T4[inspect_drift]
  T1 --> LR
  T2 --> LR
  T3 --> LR
  T4 --> LR
  LR --> RA[Recommendation agent: present LLM advice or deterministic fallback]
  CT --> UI[Dashboard: scores, reasons, recommendations]
  PA --> UI
  CA --> UI
  RA --> UI
  LR --> UI
  CT --> EA[EDA agent]
  EA --> UI
```

## Demo path

1. Start `python -m logpulse.app.server --port 8053` and open `http://127.0.0.1:8053/`.
2. Select `hdfs_v1`, choose a ten-minute range, and set top N to 3.
3. Run once with LLM explanations enabled, then once with them disabled to show the tree branch.
4. Point out correlated incident candidates, shared-template/time evidence, and the recommended action with its confidence and expected impact.
5. Open **Model Card** for EDA summary and **Onboard / bundle** for the training agent.

For this checkout the canonical HDFS tables and frozen HDFS bundle are present. Querying loads that bundle and does not retrain.

## Scope and limits

Correlation is computed over the displayed top-N predictions and nearby entities, using a ten-minute window and shared event templates. It does not prove a shared root cause, and the LLM is told that groups may be transitively connected. Correlation is reasoning context only; it does not change the frozen model's numeric risk score. LLM recommendation confidence describes evidence strength, not a calibrated probability. Expected impact is qualitative because these logs contain no recovery-time or resource telemetry. Use the HDFS source for the demo; the current BGL file contains binary bytes after line 309,537, so BGL onboarding is stopped by the parse-quality guard.
