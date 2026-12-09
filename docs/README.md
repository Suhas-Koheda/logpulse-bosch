# Documentation

## Current Day 2 workflow

- [Console guide](demo/console-guide.md): run the app, onboarding, analysis, EDA, profile drafting, jobs, fallbacks.
- [Day 2 workflow](demo/milestone-3.md): prediction, correlation, recommendation, evidence.
- [LangGraph agents and tools](architecture/langgraph-components.md): routes, agent responsibilities, model-callable tools, boundaries.
- [Agent workflow](architecture/agent-workflow.md): short route diagram.
- [Onboarding and EDA](architecture/onboarding-and-eda.md): profiles, canonical tables, feature selection, execution order, failures.

## Research

Retained historical exploration lives under `eda/` and `reports/`. The production `logpulse/` package does not import `eda/`. Historical Day 1 material is not a supported alternate runtime.

## Scope

These docs describe current behavior. Findings under `docs/engineering/optimization-backlog.md`, when present, are backlog items, not implemented features.
