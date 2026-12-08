# Day 2 · Milestone 3: Predict & Recommend

## Five named agents

| Agent | Job | Evidence/output |
|---|---|---|
| EDA | Summarize existing canonical tables; never rereads raw data or labels | Event/template counts, time range, entity split counts, frequent templates |
| Model Training | Onboard a source once and freeze a fingerprinted bundle | Label checks, trained models, calibration, readable trees, test metrics |
| Prediction | Score a selected time range or entity IDs with a frozen bundle | Per-horizon probability, risk, feature contributions, decision-tree branch |
| Correlation | Group displayed predictions within ten minutes when they share an uncommon template | Incident candidate, confidence, time distance, shared-template evidence |
| Recommendation | Turn risk, drift, and correlation evidence into a next step | Action, confidence basis, expected impact, evidence |

The web app coordinates prediction, correlation, and recommendation for each query. EDA is shown in **Model Card**. Model training is started from **Onboard / bundle**. LLM explanations are optional; when disabled, the UI shows the decision-tree branch. Recommendations are deterministic and do not run remediation actions.

## Current architecture

```mermaid
flowchart LR
  U[User dataset folder] --> FI[File inspector tools: list and sample]
  FI --> PD[Profile drafting agent]
  PD --> AP[Human review and approval]
  AP --> MT[Model training agent]
  MT --> FB[(Frozen, fingerprinted bundle)]
  U2[Raw log lines or time range] --> PA[Prediction agent]
  FB --> PA
  PA --> CA[Correlation agent]
  CT[(Nearby canonical events)] --> CA
  CA --> RA[Recommendation agent]
  PA --> UI[Dashboard: scores and explanation]
  CA --> UI
  RA --> UI
  CT --> EA[EDA agent]
  EA --> UI
```

## Demo path

1. Start `python -m logpulse.app.server --port 8053` and open `http://127.0.0.1:8053/`.
2. Select `hdfs_v1`, choose a ten-minute range, and set top N to 3.
3. Run once with LLM explanations enabled, then once with them disabled to show the tree branch.
4. Point out correlated incident candidates, shared-template/time evidence, and the recommended action with its confidence and expected impact.
5. Open **Model Card** for EDA summary and **Onboard / bundle** for the training agent.

For this checkout the canonical HDFS tables are present, but the local frozen model bundle is not present after the server restart. Run HDFS onboarding once from the UI before querying; contract tables should be reused. The query flow does not retrain.

## Scope and limits

Correlation is computed over the displayed top-N predictions, using a ten-minute window and uncommon shared templates. It does not prove a shared root cause. Recommendation confidence is a rule score with an explicit basis, not a calibrated probability. Expected impact is qualitative because these logs contain no recovery-time or resource telemetry. Use the HDFS source for the demo; the current BGL file contains binary bytes after line 309,537, so BGL onboarding is stopped by the parse-quality guard.
