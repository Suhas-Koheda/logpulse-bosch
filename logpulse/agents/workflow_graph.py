"""LangGraph coordinator for the Day 2 specialists.

Each role is a StateGraph node with a narrowly scoped LangChain @tool set. Core
analytics remain deterministic Python tools; the role model interprets their outputs.
"""

from __future__ import annotations

import json
import time
from typing import TypedDict


class WorkflowState(TypedDict, total=False):
    action: str
    dataset: str
    raw_path: str
    profile_path: str
    force: bool
    use_llm: bool
    query_args: dict
    query_result: dict
    eda_result: dict
    training_result: dict
    agent_outputs: dict
    tool_outputs: dict
    progress: object


class AgentToolExecutionError(RuntimeError):
    """A registered tool failed; do not rerun side-effecting tools via provider fallback."""


def _say(progress, text):
    if progress:
        progress(text)


def _model_for(cfg, tools):
    if cfg["provider"] == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=cfg["model"], api_key=cfg["key"], temperature=0, max_tokens=2200).bind_tools(tools)
    if cfg["provider"] == "openrouter":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=cfg["model"],
            api_key=cfg["key"],
            base_url="https://openrouter.ai/api/v1",
            temperature=0,
            max_completion_tokens=2200,
        ).bind_tools(tools)
    raise ValueError(f"unsupported provider {cfg['provider']}")


def _tool_agent(role, system, prompt, tools, required, schema, progress=None):
    """Call role-scoped LangChain tools and require a schema-checked final-tool response."""
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
    from langchain_core.tools import tool

    from logpulse.core import llm

    @tool
    def submit_agent_output(output_json: str) -> str:
        """Submit this role's final JSON output after using its required tools."""
        return "Output received for schema validation."

    registered = [*list(tools), submit_agent_output]
    by_name = {t.name: t for t in tools}
    configs = llm._provider_configs()
    if not configs:
        _say(progress, f"{role} agent: no LLM provider configured; deterministic result retained")
        return None, []
    last_error = None
    for provider_index, cfg in enumerate(configs):
        outputs, called = [], set()
        started = time.monotonic()
        try:
            model = _model_for(cfg, registered)
            messages = [SystemMessage(content=llm.SYSTEM_GUARD + "\n\n" + system), HumanMessage(content=prompt)]
            for _ in range(8):
                ai = model.invoke(messages)
                calls = getattr(ai, "tool_calls", []) or []
                if not calls:
                    messages.extend(
                        [
                            ai,
                            HumanMessage(
                                content="Use the required tools, then call submit_agent_output with one JSON object matching the requested schema."
                            ),
                        ]
                    )
                    continue
                messages.append(ai)
                final = None
                final_call_id = None
                for call in calls:
                    name = call.get("name", "")
                    args = call.get("args", {})
                    if name == "submit_agent_output":
                        final = args.get("output_json", "")
                        final_call_id = call.get("id")
                        continue
                    if name not in by_name:
                        raise ValueError(f"tool outside {role} scope: {name}")
                    called.add(name)
                    _say(progress, f"{role} agent selected tool: {name}")
                    try:
                        value = by_name[name].invoke(args)
                    except Exception as tool_error:
                        raise AgentToolExecutionError(f"{name} failed ({type(tool_error).__name__})") from None
                    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
                    # Keep the complete result for downstream workflow nodes. The
                    # activity panel and model context are bounded separately;
                    # truncating here can turn JSON into invalid text before the
                    # prediction node decodes it.
                    outputs.append({"tool": name, "output": text})
                    _say(
                        progress,
                        f"Tool output [{name}]: {text[:1200]}" + (" … [truncated]" if len(text) > 1200 else ""),
                    )
                    messages.append(
                        ToolMessage(tool_call_id=call["id"], content=llm.untrusted(text[:12000], f"{role}_tool_result"))
                    )
                missing = sorted(set(required) - called)
                if final is not None:
                    messages.append(ToolMessage(tool_call_id=final_call_id, content="Submission received."))
                    if missing:
                        messages.append(
                            HumanMessage(
                                content=f"Still required: {', '.join(missing)}. Inspect them, then submit the final JSON."
                            )
                        )
                    else:
                        try:
                            result = llm._parse_json_text(final)
                            errors = llm.validate(result, schema)
                        except (ValueError, TypeError) as exc:
                            errors = [f"invalid output: {type(exc).__name__}"]
                        if not errors:
                            _say(progress, f"{role} agent output validated ({cfg['provider']})")
                            _say(
                                progress,
                                f"{role} agent submitted output: {json.dumps(result, ensure_ascii=False, default=str)[:2400]}",
                            )
                            llm._trace(
                                {
                                    "purpose": f"day2_{role}",
                                    "provider": cfg["provider"],
                                    "model": cfg["model"],
                                    "prompt_hash": f"workflow-{role}",
                                    "cache_hit": False,
                                    "latency_ms": round(1000 * (time.monotonic() - started)),
                                    "prompt_tokens": 0,
                                    "completion_tokens": 0,
                                    "attempts": 1,
                                    "ok": True,
                                    "error": None,
                                }
                            )
                            return result, outputs
                        messages.append(
                            HumanMessage(
                                content="The submitted JSON failed validation: "
                                + "; ".join(errors[:5])
                                + ". Submit corrected JSON using submit_agent_output."
                            )
                        )
            raise ValueError("role agent did not submit schema-valid JSON")
        except AgentToolExecutionError as exc:
            last_error = exc
            _say(progress, f"{role} agent tool failed: {exc}")
            raise
        except Exception as exc:
            last_error = exc
            _say(progress, f"{role} agent provider {cfg['provider']} failed ({type(exc).__name__})")
            if provider_index + 1 < len(configs):
                _say(progress, f"{role} agent switching to {configs[provider_index + 1]['provider']}")
    _say(progress, f"{role} agent fallback: {type(last_error).__name__ if last_error else 'LLMUnavailable'}")
    return None, outputs if "outputs" in locals() else []


def run_workflow(
    *,
    action: str,
    dataset: str,
    raw_path=None,
    profile_path=None,
    force=False,
    use_llm=False,
    query_args=None,
    progress=None,
) -> dict:
    """Run EDA, onboarding, or analysis through explicit specialist graph nodes."""
    from langchain_core.tools import tool
    from langgraph.graph import END, START, StateGraph

    from logpulse.agents.day2 import EDAAgent, ModelTrainingAgent, PredictionAgent

    initial = {
        "action": action,
        "dataset": dataset,
        "raw_path": str(raw_path or ""),
        "profile_path": str(profile_path or ""),
        "force": bool(force),
        "use_llm": bool(use_llm),
        "query_args": dict(query_args or {}),
        "progress": progress,
        "agent_outputs": {},
        "tool_outputs": {},
    }

    def eda_node(state):
        agent = EDAAgent()
        base = agent.run(state["dataset"])
        # Role-scoped LangChain tools provide different descriptive views over the
        # full canonical event table; model feature selection remains train-only.
        frame = agent._training_frame(state["dataset"])
        tools = []

        def make_eda_tool(name):
            spec = agent.registry._tools[name]
            handler = spec.handler

            @tool(name, description=spec.description)
            def inspect():
                return json.dumps(handler(frame), ensure_ascii=False, default=str)

            return inspect

        for name in (
            "describe_numeric_columns",
            "numeric_mode",
            "numeric_correlation_matrix",
            "categorical_column_profile",
            "missingness_report",
        ):
            tools.append(make_eda_tool(name))
        schema = {
            "type": "object",
            "required": ["summary", "findings"],
            "additionalProperties": False,
            "properties": {
                "summary": {"type": "string", "minLength": 8},
                "findings": {"type": "array", "items": {"type": "string"}},
            },
        }
        result, outs = _tool_agent(
            "eda",
            "Summarize only observed dataset statistics. Do not guess what fields mean. "
            "Use all five descriptive tools, then submit JSON with summary and findings.",
            f"Describe all canonical event rows for dataset {state['dataset']}.",
            tools,
            [t.name for t in tools],
            schema,
            state.get("progress"),
        )
        base["agent_summary"] = result
        return {
            "eda_result": base,
            "tool_outputs": {**state["tool_outputs"], "eda": outs},
            "agent_outputs": {**state["agent_outputs"], "eda": result},
        }

    def training_node(state):
        agent = ModelTrainingAgent()
        # Validate before asking a model to invoke the write-producing onboarding tool.
        # A missing path should fail once, without trying the same action on fallback providers.
        _say(state.get("progress"), "Training agent calling tool: validate_onboarding_inputs")
        agent.registry.invoke("validate_onboarding_inputs", state["raw_path"], state["profile_path"])
        # Training mutates artifacts and can consume substantial resources. Keep
        # it as a single explicit deterministic tool call outside provider retry.
        _say(state.get("progress"), "Training agent calling tool: train_and_freeze_bundle")
        trained = agent.registry.invoke(
            "train_and_freeze_bundle",
            state["raw_path"],
            state["profile_path"],
            force=state["force"],
            log=state.get("progress") or print,
        )
        _say(
            state.get("progress"),
            f"Training tool result: {json.dumps(trained, ensure_ascii=False, default=str)[:2400]}",
        )
        return {
            "training_result": trained,
            "tool_outputs": state["tool_outputs"],
            "agent_outputs": state["agent_outputs"],
        }

    def prediction_node(state):
        agent = PredictionAgent()
        qargs = dict(state["query_args"])
        # Scoring is deterministic and must happen exactly once. Provider retries
        # must never re-run the model query. The query's own explanation agent
        # consumes these scores and the selected correlation/drift evidence.
        qargs["use_llm"] = bool(state.get("use_llm"))
        _say(state.get("progress"), "Prediction agent calling tool: score_frozen_query (one execution)")
        query_result = agent.run(state["profile_path"], **qargs)
        result = {"summary": f"Scored {query_result.get('selected', 0)} entities with the frozen models."}
        outs = []
        query_result["agents"] = {
            **query_result.get("agents", {}),
            "prediction": {"status": "complete", "agent": "LangGraph prediction"},
        }
        query_result["agent_summaries"] = {"prediction": result}
        return {
            "query_result": query_result,
            "tool_outputs": {**state["tool_outputs"], "prediction": outs},
            "agent_outputs": {**state["agent_outputs"], "prediction": result},
        }

    def correlation_node(state):
        result = state["query_result"]
        groups = result.get("correlations", [])
        # run_query's evidence-grounded explanation may already contain an LLM
        # correlation reason. Keep it and do not make a second provider call.
        if state.get("use_llm"):
            result.setdefault("agents", {})["correlation"] = {
                "status": "complete",
                "groups": len(groups),
                "source": "per-entity advisor output or rules fallback",
            }
            return {
                "query_result": result,
                "tool_outputs": state["tool_outputs"],
                "agent_outputs": state["agent_outputs"],
            }
        evidence_groups = [
            {
                k: g.get(k)
                for k in (
                    "group_id",
                    "entity_count",
                    "predicted_count",
                    "related_count",
                    "confidence",
                    "time_window_s",
                    "shared_templates",
                    "reason",
                    "pair_evidence",
                )
            }
            for g in groups
        ]
        for group in evidence_groups:
            group["pair_evidence"] = (group.get("pair_evidence") or [])[:5]

        @tool
        def inspect_correlation_candidates() -> str:
            """Read computed correlation groups, pairwise links, timing, and template evidence."""
            return json.dumps(evidence_groups, ensure_ascii=False, default=str)

        schema = {
            "type": "object",
            "required": ["group_reasons"],
            "additionalProperties": False,
            "properties": {
                "group_reasons": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["group_id", "reason"],
                        "additionalProperties": False,
                        "properties": {"group_id": {"type": "string"}, "reason": {"type": "string", "minLength": 8}},
                    },
                }
            },
        }
        answer, outs = _tool_agent(
            "correlation",
            "Explain only the provided pairwise evidence. Treat groups as associations, not root-cause proof.",
            f"Explain the correlation groups for {len(groups)} candidates.",
            [inspect_correlation_candidates],
            ["inspect_correlation_candidates"],
            schema,
            state.get("progress"),
        )
        if answer:
            by_id = {g["group_id"]: g["reason"] for g in answer.get("group_reasons", [])}
            for group in groups:
                if group.get("group_id") in by_id:
                    group["reason"] = by_id[group["group_id"]]
                    group["reason_source"] = "LangGraph correlation agent using measured pair evidence"
            result.setdefault("agent_summaries", {})["correlation"] = answer
        result.setdefault("agents", {})["correlation"] = {
            "status": "complete",
            "groups": len(groups),
            "agent": "LangGraph correlation",
        }
        return {
            "query_result": result,
            "tool_outputs": {**state["tool_outputs"], "correlation": outs},
            "agent_outputs": {**state["agent_outputs"], "correlation": answer},
        }

    def recommendation_node(state):
        result = state["query_result"]
        if state.get("use_llm"):
            result.setdefault("agents", {})["recommendation"] = {
                "status": "complete",
                "entities": len(result.get("entities", [])),
                "source": "per-entity advisor output or rules fallback",
            }
            return {
                "query_result": result,
                "tool_outputs": state["tool_outputs"],
                "agent_outputs": state["agent_outputs"],
            }
        summaries = []
        for ent in result.get("entities", []):
            rec = ent.get("recommendation") or {}
            summaries.append(
                {
                    "entity_id": ent.get("entity_id"),
                    "lead_model": ent.get("lead_model"),
                    "risk": ent.get("models", {}).get(ent.get("lead_model"), {}).get("risk"),
                    "probability": ent.get("models", {}).get(ent.get("lead_model"), {}).get("probability"),
                    "correlation_group": ent.get("correlation_group"),
                    "existing_recommendation": rec,
                    "drift": result.get("drift"),
                }
            )

        @tool
        def inspect_recommendation_context() -> str:
            """Read frozen model scores, correlation reasons, current recommendation, and drift evidence."""
            return json.dumps(summaries, ensure_ascii=False, default=str)

        schema = {
            "type": "object",
            "required": ["items"],
            "additionalProperties": False,
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["entity_id", "action", "confidence", "reason", "expected_impact"],
                        "additionalProperties": False,
                        "properties": {
                            "entity_id": {"type": "string"},
                            "action": {"type": "string", "minLength": 8},
                            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                            "reason": {"type": "string", "minLength": 8},
                            "expected_impact": {"type": "string", "minLength": 8},
                        },
                    },
                }
            },
        }
        answer, outs = _tool_agent(
            "recommendation",
            "Make cautious, reversible suggestions grounded in the supplied evidence. "
            "Do not claim telemetry is available unless shown. Use log evidence, correlation, and drift.",
            f"Prepare recommendations for {len(summaries)} displayed entities.",
            [inspect_recommendation_context],
            ["inspect_recommendation_context"],
            schema,
            state.get("progress"),
        )
        if answer:
            recs = {r["entity_id"]: r for r in answer.get("items", [])}
            from logpulse.agents.day2 import RecommendationAgent

            for ent in result.get("entities", []):
                suggestion = recs.get(ent.get("entity_id"))
                if suggestion:
                    ent["recommendation"] = RecommendationAgent().run(
                        ent,
                        ent.get("correlation_group"),
                        result.get("drift"),
                        {
                            "action": suggestion["action"],
                            "confidence": suggestion["confidence"],
                            "confidence_basis": suggestion["reason"],
                            "expected_impact": suggestion["expected_impact"],
                        },
                    )
            result.setdefault("agent_summaries", {})["recommendation"] = answer
        result.setdefault("agents", {})["recommendation"] = {
            "status": "complete",
            "entities": len(summaries),
            "agent": "LangGraph recommendation",
        }
        return {
            "query_result": result,
            "tool_outputs": {**state["tool_outputs"], "recommendation": outs},
            "agent_outputs": {**state["agent_outputs"], "recommendation": answer},
        }

    graph = StateGraph(WorkflowState)
    graph.add_node("eda", eda_node)
    graph.add_node("training", training_node)
    graph.add_node("prediction", prediction_node)
    graph.add_node("correlation", correlation_node)
    graph.add_node("recommendation", recommendation_node)

    def route(state):
        return {"eda": "eda", "onboard": "training", "analysis": "prediction"}.get(state.get("action"), "eda")

    graph.add_conditional_edges(START, route, {"eda": "eda", "training": "training", "prediction": "prediction"})
    graph.add_edge("eda", END)
    graph.add_edge("training", END)
    graph.add_edge("prediction", "correlation")
    graph.add_edge("correlation", "recommendation")
    graph.add_edge("recommendation", END)
    final = graph.compile().invoke(initial, config={"recursion_limit": 24})
    if action == "analysis":
        return final.get("query_result", {})
    if action == "onboard":
        return final.get("training_result", {})
    return final.get("eda_result", {})
