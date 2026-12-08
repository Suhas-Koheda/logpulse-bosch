# LogPulse agents

## Runtime layout

- `day2.py` exposes EDA, training, prediction, correlation, and recommendation agents. Each agent owns a
  `ToolRegistry`; inspect `agent.tools` for names/descriptions. Its `run()` method dispatches through those tools.
- `tool_registry.py` defines the small Python registry and `AgentTool` metadata type.
- `workflow_graph.py` routes EDA, explicit onboarding, and analysis actions between specialist agents.
- `graph.py` builds the per-entity LangGraph advisor. Its model-callable evidence tools are
  `inspect_prediction`, `inspect_event_sequence`, `inspect_correlations`, and `inspect_drift`; the final answer is
  submitted as `submit_advisor_answer` and schema-validated.
- `file_inspector.py` provides bounded listing and sampling for user-supplied dataset folders during profile drafting.
- `../core/query.py` coordinates scoring, context gathering, correlation, drift, and advice for an analysis request.

The advisor uses LangGraph `StateGraph` and `ToolNode`. The LLM selects and calls read-only evidence tools, then its JSON
answer is schema-checked before the UI shows it. The advisor cannot run shell commands, read arbitrary paths, train models,
change a score, or execute a recommendation. If the provider or graph fails, the query falls back to the frozen model's
decision-tree explanation and deterministic recommendation rules.

## Analysis flow

`PredictionAgent` scores with the frozen bundle → `CorrelationAgent` builds time/template groups → LangGraph advisor
reads prediction, event, correlation, and drift context through the registered tools → `RecommendationAgent` validates
and presents the LLM suggestion or deterministic fallback. Correlation explains context; it does not modify numeric model
probabilities. Training remains an explicit separate action in the onboarding screen.

The full tool inventory, grouped by owning agent, is in [`../../docs/architecture/langgraph-components.md`](../../docs/architecture/langgraph-components.md).
