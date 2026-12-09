"""LangGraph tool-using advisor for evidence explanations and recommendations.

Tools are read-only and scoped to one already-scored entity. Log text is returned as
untrusted data. No shell, filesystem mutation, retraining, or remediation tools exist.
"""

from __future__ import annotations

import hashlib
import json
import operator
import time
from typing import Annotated, TypedDict


class AdvisorState(TypedDict, total=False):
    messages: Annotated[list, operator.add]
    result: dict | None
    validation_error: str
    repair_count: int


def _content(message) -> str:
    value = getattr(message, "content", "")
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(x.get("text", "") for x in value if isinstance(x, dict))
    return str(value)


def run_advisor_graph(
    *, messages, schema, prediction, events, correlation, drift, purpose="explanation", progress=None, _provider_index=0
):
    """Run a bounded LangGraph ReAct loop; the LLM selects registered read-only evidence tools."""
    from logpulse.core import llm

    providers = llm._provider_configs()
    if _provider_index >= len(providers):
        raise llm.LLMUnavailable("no configured provider available")
    cfg = providers[_provider_index]
    try:
        from langchain_core.messages import HumanMessage
        from langchain_core.tools import tool
        from langgraph.graph import END, START, StateGraph
        from langgraph.prebuilt import ToolNode
    except ImportError:
        raise llm.LLMUnavailable("LangGraph dependencies are missing; install project requirements") from None

    # Each tool gets a compact, immutable snapshot for this entity. Context comes only
    # from the frozen prediction and canonical tables selected by the query.
    @tool
    def inspect_prediction() -> str:
        """Read this entity's frozen-model risk, probability, top features, and tree path."""
        return llm.untrusted(json.dumps(prediction, ensure_ascii=False), "prediction_context")

    @tool
    def inspect_event_sequence() -> str:
        """Read this entity's event sequence, template descriptions, model evidence, timestamps, and event IDs."""
        return llm.untrusted(
            events if isinstance(events, str) else json.dumps(events, ensure_ascii=False), "event_sequence"
        )

    @tool
    def inspect_correlations() -> str:
        """Read whether this entity belongs to a correlated incident group and the pairwise evidence."""
        compact: dict
        if not correlation:
            compact = {"group": None}
        else:
            compact = {k: v for k, v in correlation.items() if k not in {"entity_ids", "pair_evidence"}}
            compact["example_entities"] = correlation.get("entity_ids", [])[:12]
            compact["omitted_entity_count"] = max(0, len(correlation.get("entity_ids", [])) - 12)
            compact["pair_evidence"] = correlation.get("pair_evidence", [])[:12]
            compact["template_descriptions"] = correlation.get("template_descriptions", {})
        return llm.untrusted(json.dumps(compact, ensure_ascii=False, default=str), "correlation_context")

    @tool
    def inspect_drift() -> str:
        """Read the batch drift check and any reasons to distrust current model coverage."""
        return llm.untrusted(json.dumps(drift or {}, ensure_ascii=False, default=str), "drift_context")

    @tool
    def submit_advisor_answer(
        verdict: str,
        explanation: str,
        cited_event_ids: list[str],
        correlation_reason: str,
        recommended_action: str,
        recommendation_reason: str,
        recommendation_confidence: float,
        expected_impact: str,
    ) -> str:
        """Submit the final evidence-grounded answer after inspecting all four evidence tools."""
        return "Final answer received for schema validation."

    evidence_tools = [inspect_prediction, inspect_event_sequence, inspect_correlations, inspect_drift]
    tools = [*evidence_tools, submit_advisor_answer]
    tool_node = ToolNode(evidence_tools)
    captured_tool_outputs = []
    try:
        if cfg["provider"] == "groq":
            from langchain_groq import ChatGroq

            model = ChatGroq(model=cfg["model"], api_key=cfg["key"], temperature=0, max_tokens=2200).bind_tools(tools)
        elif cfg["provider"] == "openrouter":
            from langchain_openai import ChatOpenAI

            model = ChatOpenAI(
                model=cfg["model"],
                api_key=cfg["key"],
                base_url="https://openrouter.ai/api/v1",
                temperature=0,
                max_completion_tokens=2200,
            ).bind_tools(tools)
        else:
            raise llm.LLMUnavailable(f"unsupported advisor provider: {cfg['provider']}")
    except Exception as exc:
        if progress:
            progress(f"LLM provider {cfg['provider']} setup failed ({type(exc).__name__})")
        if _provider_index + 1 < len(providers):
            return run_advisor_graph(
                messages=messages,
                schema=schema,
                prediction=prediction,
                events=events,
                correlation=correlation,
                drift=drift,
                purpose=purpose,
                progress=progress,
                _provider_index=_provider_index + 1,
            )
        raise llm.LLMUnavailable(f"advisor provider setup failed ({type(exc).__name__})") from None

    def agent(state: AdvisorState):
        reply = model.invoke(state["messages"])
        for call in getattr(reply, "tool_calls", []):
            if progress:
                progress(f"LangGraph advisor selected tool: {call.get('name', 'unknown')}")
        return {"messages": [reply]}

    def tool_or_validate(state: AdvisorState):
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", None) or []
        if any(call.get("name") == "submit_advisor_answer" for call in calls):
            return "validate"
        return "tools" if calls else "validate"

    def run_tools(state: AdvisorState):
        result = tool_node.invoke(state)
        if progress:
            for message in result.get("messages", []):
                name = getattr(message, "name", "evidence tool")
                value = getattr(message, "content", "")
                if isinstance(value, list):
                    value = "".join(x.get("text", "") for x in value if isinstance(x, dict))
                value = str(value)
                captured_tool_outputs.append({"name": name, "output": value})
                preview = value[:1800] + (" … [tool output truncated in activity view]" if len(value) > 1800 else "")
                progress(f"LangGraph executed read-only tool: {name}")
                progress(f"Tool output [{name}]: {preview}")
        return result

    def validate(state: AdvisorState):
        called = {
            call.get("name") for msg in state["messages"] for call in getattr(msg, "tool_calls", []) if call.get("name")
        }
        required = {"inspect_prediction", "inspect_event_sequence", "inspect_correlations", "inspect_drift"}
        missing = sorted(required - called)
        if missing:
            return {
                "result": None,
                "validation_error": "required evidence tools were not called: " + ", ".join(missing),
            }
        final_calls = [
            call
            for call in (getattr(state["messages"][-1], "tool_calls", None) or [])
            if call.get("name") == "submit_advisor_answer"
        ]
        text = _content(state["messages"][-1])
        try:
            value = final_calls[-1].get("args") if final_calls else llm._parse_json_text(text)
            if not isinstance(value, dict):
                raise ValueError("final answer tool did not provide an object")
            errors = llm.validate(value, schema)
            if not errors:
                if progress:
                    progress("LangGraph advisor output passed schema validation")
                return {"result": value, "validation_error": ""}
            error = "; ".join(errors[:5])
        except (ValueError, TypeError) as exc:
            error = f"invalid JSON: {type(exc).__name__}"
        if progress:
            progress(f"LangGraph advisor output validation failed: {error[:500]}")
        return {"result": None, "validation_error": error}

    def validate_or_repair(state: AdvisorState):
        if state.get("result") is not None:
            return "done"
        return "repair" if state.get("repair_count", 0) < 1 else "failed"

    def repair(state: AdvisorState):
        correction = HumanMessage(
            content=(
                "Your final answer did not match the required JSON schema: "
                + state.get("validation_error", "unknown validation error")
                + ". Return one corrected JSON object only. Use evidence already obtained; call a tool only if needed."
            )
        )
        return {"messages": [correction], "repair_count": state.get("repair_count", 0) + 1}

    def fail(state: AdvisorState):
        return {"result": None}

    graph = StateGraph(AdvisorState)
    graph.add_node("advisor", agent)
    graph.add_node("tools", run_tools)
    graph.add_node("validate", validate)
    graph.add_node("repair", repair)
    graph.add_node("failed", fail)
    graph.add_edge(START, "advisor")
    graph.add_conditional_edges("advisor", tool_or_validate, {"tools": "tools", "validate": "validate"})
    graph.add_edge("tools", "advisor")
    graph.add_conditional_edges("validate", validate_or_repair, {"done": END, "repair": "repair", "failed": "failed"})
    graph.add_edge("repair", "advisor")
    graph.add_edge("failed", END)

    start = time.monotonic()
    prompt_stamp = json.dumps(
        {"messages": messages, "prediction": prediction, "events": events, "correlation": correlation, "drift": drift},
        sort_keys=True,
        default=str,
    )
    try:
        result = graph.compile().invoke({"messages": messages, "repair_count": 0}, config={"recursion_limit": 16})
    except Exception as exc:
        llm._trace(
            {
                "purpose": purpose,
                "provider": cfg["provider"],
                "model": cfg["model"],
                "prompt_hash": hashlib.sha256(prompt_stamp.encode()).hexdigest()[:16],
                "cache_hit": False,
                "latency_ms": round(1000 * (time.monotonic() - start)),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "attempts": 1,
                "ok": False,
                "error": type(exc).__name__,
            }
        )
        if progress and _provider_index + 1 < len(providers):
            progress(
                f"LLM provider {cfg['provider']} failed ({type(exc).__name__}); switching to {providers[_provider_index + 1]['provider']}"
            )
        if _provider_index + 1 < len(providers):
            return run_advisor_graph(
                messages=messages,
                schema=schema,
                prediction=prediction,
                events=events,
                correlation=correlation,
                drift=drift,
                purpose=purpose,
                progress=progress,
                _provider_index=_provider_index + 1,
            )
        raise llm.LLMUnavailable(f"advisor graph failed ({type(exc).__name__})") from None
    output = result.get("result")
    if output is None:
        if progress and _provider_index + 1 < len(providers):
            progress(
                f"LLM provider {cfg['provider']} returned invalid advisor JSON; switching to {providers[_provider_index + 1]['provider']}"
            )
        if _provider_index + 1 < len(providers):
            return run_advisor_graph(
                messages=messages,
                schema=schema,
                prediction=prediction,
                events=events,
                correlation=correlation,
                drift=drift,
                purpose=purpose,
                progress=progress,
                _provider_index=_provider_index + 1,
            )
        raise llm.LLMInvalidOutput("advisor graph did not produce schema-valid JSON")
    used = []
    prompt_tokens = completion_tokens = 0
    for msg in result.get("messages", []):
        used.extend(call.get("name") for call in getattr(msg, "tool_calls", []) if call.get("name"))
        usage = getattr(msg, "usage_metadata", None) or {}
        prompt_tokens += int(usage.get("input_tokens", 0) or 0)
        completion_tokens += int(usage.get("output_tokens", 0) or 0)
    output["tools_used"] = list(dict.fromkeys(used))
    output["tool_outputs"] = captured_tool_outputs
    llm._trace(
        {
            "purpose": purpose,
            "provider": cfg["provider"],
            "model": cfg["model"],
            "prompt_hash": hashlib.sha256(prompt_stamp.encode()).hexdigest()[:16],
            "cache_hit": False,
            "latency_ms": round(1000 * (time.monotonic() - start)),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "attempts": 1 + int(result.get("repair_count", 0)),
            "ok": True,
            "error": None,
        }
    )
    return output
