"""Conservative, evidence-linked next steps for prediction results."""

from __future__ import annotations


def recommend(
    entity: dict,
    correlation_group: dict | None = None,
    drift: dict | None = None,
    llm_recommendation: dict | None = None,
) -> dict:
    if llm_recommendation:
        return {
            "action": str(llm_recommendation["action"]),
            "confidence": round(float(llm_recommendation["confidence"]), 2),
            "confidence_basis": str(llm_recommendation["confidence_basis"]),
            "expected_impact": str(llm_recommendation["expected_impact"]),
            "evidence": llm_recommendation.get("evidence", []),
            "source": "LLM recommendation using prediction, correlation, and drift context",
        }
    lead = entity["models"][entity["lead_model"]]
    risk = lead["risk"]
    probability = float(lead["probability"])
    features = [f for f in lead.get("top_features", []) if f.get("contribution", 0) > 0][:3]
    evidence = [f["phrase"] for f in features if f.get("phrase")]
    if correlation_group:
        shared = ", ".join(correlation_group.get("shared_templates", [])[:3]) or "a shared event pattern"
        action = (
            f"Review {correlation_group['entity_count']} correlated entities together; check the shared "
            f"signature ({shared}) before triaging them separately."
        )
        confidence = float(correlation_group["confidence"])
        impact = "May reduce duplicate investigation by treating related entities as one incident candidate."
        basis = "nearby start times and shared uncommon event templates"
    elif drift and drift.get("re_onboarding_recommended"):
        action = "Check whether the log source changed, then re-onboard the profile and validate it before relying on scores."
        confidence = 0.9
        impact = "Can restore coverage for changed log patterns after validation; it does not repair the source system."
        basis = "the batch drift check recommends re-onboarding"
    elif risk == "High":
        action = "Prioritize this entity for on-call review; compare its event sequence with the displayed decision-tree branch."
        confidence = min(0.95, max(0.55, 0.5 + probability * 0.4))
        impact = "Speeds evidence-based triage; recovery time cannot be estimated from these logs alone."
        basis = "calibrated prediction plus model evidence" + (f": {', '.join(evidence)}" if evidence else "")
    elif risk == "Medium":
        action = "Review the top contributing events and confirm the pattern before escalating."
        confidence = min(0.8, max(0.4, 0.35 + probability * 0.4))
        impact = "Adds a focused check while avoiding automatic escalation on uncertain evidence."
        basis = "moderate calibrated risk" + (f": {', '.join(evidence)}" if evidence else "")
    else:
        action = "Continue routine monitoring and keep this entity in the drift and trend view."
        confidence = 0.7
        impact = "Maintains visibility without creating an incident from a low-risk score."
        basis = "low calibrated risk"
    if drift and drift.get("re_onboarding_recommended") and correlation_group:
        action += " The batch also shows drift; validate the changed profile before trusting the pattern."
    return {
        "action": action,
        "confidence": round(confidence, 2),
        "confidence_basis": basis,
        "expected_impact": impact,
        "evidence": evidence,
        "source": "deterministic recommendation rules",
    }
