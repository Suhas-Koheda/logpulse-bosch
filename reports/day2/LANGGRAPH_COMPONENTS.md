# LogPulse LangGraph advisor: implementation notes

The prediction models own the numeric risk scores. The advisor graph explains those scores and reasons about event correlation and next actions from the evidence already collected for the current query. Correlation is context for the explanation; it does not modify a frozen bundle's probability.

## Request flow

```mermaid
flowchart TD
    A[Raw log or time-range query] --> B[Profile-based parsing and entity selection]
    B --> C[(Canonical events, entities, and event links)]
    C --> D[Prediction Agent<br/>point-in-time features + frozen horizon models]
    D --> E[Risk scores, feature evidence, and tree paths]
    C --> F[Correlation Agent<br/>nearby entities + shared-template links]
    C --> G[Drift check<br/>unseen share + template-mix shift]
    E --> H[LangGraph advisor]
    F --> H
    G --> H
    C --> H
    H --> I[inspect_prediction]
    H --> J[inspect_event_sequence]
    H --> K[inspect_correlations]
    H --> L[inspect_drift]
    I --> H
    J --> H
    K --> H
    L --> H
    H --> M[submit_advisor_answer]
    M --> N{Schema and citation checks pass?}
    N -->|Yes| O[LLM explanation + correlation reason + recommendation]
    N -->|No / provider failure| P[Decision-tree explanation + rules recommendation]
    O --> Q[Dashboard: scores, evidence, advice, agent activity]
    P --> Q

    R[User starts onboarding] --> S[Model Training Agent]
    S --> T[Profile validation + contract build + chronological split]
    T --> U[Train, calibrate, evaluate, freeze bundle]
    U --> D
    V[Canonical data] --> W[EDA Agent tools]
    W --> Q
    E --> X[Recommendation Agent]
    F --> X
    G --> X
    O --> X
    X --> Q
```

1. The UI submits a time range or pasted event group to the Prediction Agent.
2. The Prediction Agent parses/selects known entities, loads the frozen bundle, builds point-in-time features, scores each requested horizon and full-trace model, checks drift, and attaches nearby canonical events. It never trains during a query.
3. The Correlation Agent compares scored entities and nearby entities using start-time proximity and shared uncommon templates. It returns candidate groups, pairwise evidence, and a confidence heuristic. A group is an association candidate, not proof of a common root cause.
4. For each displayed entity, the LangGraph advisor gets a prompt plus immutable snapshots of prediction, event, correlation, and drift context. It must call the registered evidence tools before returning a final answer.
5. The graph validates the returned JSON against the caller's schema. It allows one repair attempt. The Recommendation Agent displays the LLM's plain-language correlation reason and recommendation. If the graph cannot produce valid output, the UI displays the decision-tree explanation and deterministic recommendation.

## Graph nodes and edges

Implemented in [`logpulse/agents/graph.py`](../../logpulse/agents/graph.py):

- **`advisor`** invokes the configured chat model. It may return tool calls or a final JSON answer.
- **`tools`** executes the model's registered read-only calls through LangGraph `ToolNode`.
- **`validate`** checks that all four required tools were called, parses the final JSON, and applies the caller-provided schema.
- **`repair`** gives the model one concise correction request after invalid output.
- **`failed`** ends the graph without a result, allowing the application fallback to take over.

Edges: `START → advisor`; tool calls route `advisor → tools → advisor`; a final answer routes `advisor → validate`; valid output ends; invalid output routes through `repair → advisor` once, then `failed → END` if still invalid. A recursion limit bounds the graph.

## Agent tool inventory

The five workflow agents also expose named Python tools through `ToolRegistry`, defined in
[`logpulse/agents/day2.py`](../../logpulse/agents/day2.py) and [`tool_registry.py`](../../logpulse/agents/tool_registry.py).
For example, `EDAAgent().tools` lists EDA operations and `EDAAgent().run(dataset)` invokes them. Each agent's
`agent.tools` property returns tool names and descriptions; its `run()` dispatches through that
registry. These tools are deterministic application operations. They are not all given to an LLM: onboarding/training
is kept behind the explicit UI action. The advisor's separate LangGraph tools are listed below.

| Agent | Registered Python tools | What they do |
|---|---|---|
| EDA | `summarize_dataset`, `rank_templates` | Read canonical event/entity tables for counts, split coverage, time span, severity descriptions, and frequent templates. |
| Model Training | `validate_onboarding_inputs`, `train_and_freeze_bundle` | Check the chosen raw file/profile, then onboard and freeze a bundle only after the user starts onboarding. |
| Prediction | `score_frozen_query` | Score entity IDs or a time range using an existing frozen bundle; never trains. |
| Correlation | `group_related_entities` | Group nearby entities using shared-template and pairwise evidence. |
| Recommendation | `recommend_next_step` | Create a safe next step from prediction, correlation, drift, and optional advisor output. |

## LangGraph advisor tools

The four evidence tools are defined in `run_advisor_graph`; `submit_advisor_answer` is a schema-shaped final response tool, not an action tool. They receive only query-scoped context passed by the application. No tool can run shell commands, read arbitrary files, mutate a database, train a model, or perform remediation.

| Tool | Read-only input | What the model uses it for |
|---|---|---|
| `inspect_prediction` | Frozen-model probabilities, risk labels, feature evidence, and tree path | Explain what the model found and distinguish model evidence from prose |
| `inspect_event_sequence` | Selected entity's event sequence, descriptions, timestamps, and event IDs | Explain the observed log events in plain language and ground citations |
| `inspect_correlations` | Candidate group, time/template evidence, confidence, and a bounded set of examples | Explain why entities were grouped and state uncertainty accurately |
| `inspect_drift` | Query-batch drift summary and thresholds | Qualify the advice if the current data differs from training data |
| `submit_advisor_answer` | The model's final structured fields | Submit the explanation, citations, correlation reason, and recommendation for schema validation |

The tool node returns actual tool messages to the graph. The UI's **Agent activity** log records each selected tool, a bounded preview of each tool result (up to 1,800 characters), schema validation, provider fallback, and workflow completion. These are local in-memory job logs; credentials are not included. The preview is deliberately bounded to keep the page readable.

## Provider routing

Shared provider configuration and structured JSON requests live in [`logpulse/core/llm.py`](../../logpulse/core/llm.py). Set `LLM_PROVIDER=groq` and `GROQ_API_KEY` for the primary provider. Set `OPENROUTER_API_KEY` for fallback; `LLM_FALLBACK_PROVIDER=openrouter` and `OPENROUTER_MODEL=openrouter/free` are the defaults. The LangGraph adapter uses `ChatGroq` for Groq and `ChatOpenAI` with OpenRouter's compatible endpoint for OpenRouter.

If the primary graph call fails or returns schema-invalid output, the graph retries with the next configured provider. The ordinary `complete_json` path uses the same primary-then-fallback order. `LLM_PROVIDER=none` disables all providers. Keep keys in the ignored local `.env` or environment; use `.env.example` as the placeholder-only template.

## Where to inspect behavior

- Graph, tool registrations, routing, validation, retry: `logpulse/agents/graph.py`
- Provider selection, OpenAI-compatible transports, cache, and trace records: `logpulse/core/llm.py`
- Prediction/correlation/recommendation orchestration: `logpulse/agents/day2.py` and `logpulse/app/server.py`
- UI job activity: the **Agent activity** section in the analysis result
- Architecture image: [`langgraph_advisor.svg`](langgraph_advisor.svg)

The advisor's correlation and recommendation text is generated from model, event, correlation, and drift evidence when the LLM succeeds. It does not change the model probability. When every configured LLM provider is unavailable, the UI visibly labels the deterministic explanation/recommendation fallback.
