from __future__ import annotations

from collections.abc import Callable
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, StateGraph

from ..knowledge.keyword_dictionary import (
    MatchedConcept,
    concept_to_dict,
    concepts_for_canonicals,
    match_keyword_concepts,
    merge_concepts,
    summarize_concepts,
)
from ..knowledge.fuzzy_triage import FuzzyReasoningState, fuzzy_reason, understand_input
from ..knowledge.medical_graph import assess_medical_graph
from ..knowledge.normalization import normalize_clinical_text
from ..knowledge.patient_expressions import (
    MatchedPatientExpression,
    expression_mapped_concepts,
    expression_to_dict,
    match_patient_expressions,
    summarize_expressions,
)
from ..knowledge.retrieval import MedicalRetriever, build_structured_query
from ..safety.rules import (
    DataDrivenRiskRule,
    assess_risk,
    build_follow_up_questions,
    analyze_follow_up_questions,
    recommended_steps,
    suggest_possible_conditions,
)
from .schema import AgentTraceStep, Evidence, PatientCase, RiskLevel, TriageResult


class AgentGraphState(TypedDict, total=False):
    """Workflow state for one deterministic triage run."""

    case: PatientCase
    top_k: int
    risk_level: RiskLevel
    patient_expressions: list[MatchedPatientExpression]
    matched_concepts: list[MatchedConcept]
    red_flags: list[str]
    follow_up_questions: list[str]
    follow_up_analysis: list[dict[str, object]]
    risk_distribution: dict[str, float]
    fuzzy_triage: dict[str, object]
    medical_graph: dict[str, object]
    fuzzy_state: FuzzyReasoningState
    missing_slots: list[str]
    retrieved_evidence: list[Evidence]
    possible_conditions: list[str]
    recommended_next_steps: list[str]
    closing_summary: str | None
    awaiting_user: bool
    result: TriageResult
    trace_steps: Annotated[list[AgentTraceStep], add]


def build_triage_graph(
    retriever: MedicalRetriever,
    data_rules: list[DataDrivenRiskRule] | None = None,
) -> Any:
    """Build the default LangGraph workflow for symptom triage."""

    graph = StateGraph(AgentGraphState)
    graph.add_node("merge_input", _merge_input)
    graph.add_node("concept_extract", _concept_extract)
    graph.add_node("understand_input", _understand_input)
    graph.add_node("safety_check", _safety_check(data_rules or []))
    graph.add_node("medical_graph_assess", _medical_graph_assess)
    graph.add_node("fuzzy_reason", _fuzzy_reason)
    graph.add_node("compose_response", _compose_response)
    graph.add_node("retrieve_evidence", _retrieve_evidence(retriever))
    graph.add_node("suggest_pathways", _suggest_pathways)
    graph.add_node("recommend_steps", _recommend_steps)
    graph.add_node("format_result", _format_result())

    graph.set_entry_point("merge_input")
    graph.add_edge("merge_input", "concept_extract")
    graph.add_edge("concept_extract", "understand_input")
    graph.add_edge("understand_input", "safety_check")
    graph.add_edge("safety_check", "medical_graph_assess")
    graph.add_edge("medical_graph_assess", "fuzzy_reason")
    graph.add_edge("fuzzy_reason", "compose_response")
    graph.add_conditional_edges(
        "compose_response",
        _route_after_follow_up,
        {
            "awaiting_user": "suggest_pathways",
            "continue": "retrieve_evidence",
        },
    )
    graph.add_edge("retrieve_evidence", "suggest_pathways")
    graph.add_edge("suggest_pathways", "recommend_steps")
    graph.add_edge("recommend_steps", "format_result")
    graph.add_edge("format_result", END)
    return graph.compile()


def _merge_input(state: AgentGraphState) -> AgentGraphState:
    case = state["case"]
    return {
        "trace_steps": [
            _trace(
                node="merge_input",
                action="Merge case input",
                input_summary=_summarize_case(case),
                output_summary="Built the cumulative case for this turn",
            )
        ]
    }


def _concept_extract(state: AgentGraphState) -> AgentGraphState:
    case = state["case"]
    expressions = match_patient_expressions(case.combined_text)
    concepts = merge_concepts(
        match_keyword_concepts(case.combined_text),
        concepts_for_canonicals(expression_mapped_concepts(expressions), matched_alias_prefix="patient_expression"),
    )
    return {
        "patient_expressions": expressions,
        "matched_concepts": concepts,
        "trace_steps": [
            _trace(
                node="concept_extract",
                action="Understand patient expressions and map seed medical concepts",
                input_summary=case.combined_text,
                output_summary=f"patient_expressions={len(expressions)}: {summarize_expressions(expressions)}; concepts={len(concepts)}: {summarize_concepts(concepts)}",
            )
        ],
    }


def _understand_input(state: AgentGraphState) -> AgentGraphState:
    case = state["case"]
    fuzzy_state = understand_input(case.combined_text)
    return {
        "fuzzy_state": fuzzy_state,
        "trace_steps": [
            _trace(
                node="understand_input",
                action="Understand multi-turn input and maintain symptom/feature state",
                input_summary=case.combined_text,
                output_summary=f"symptoms={len(fuzzy_state.matched_symptoms)}, feature_beliefs={len(fuzzy_state.feature_beliefs)}",
            )
        ],
    }


def _safety_check(data_rules: list[DataDrivenRiskRule]) -> Callable[[AgentGraphState], AgentGraphState]:
    def node(state: AgentGraphState) -> AgentGraphState:
        case = state["case"]
        risk_level, red_flags = assess_risk(case, data_rules=data_rules)
        return {
            "risk_level": risk_level,
            "red_flags": red_flags,
            "trace_steps": [
                _trace(
                    node="safety_check",
                    action="Run safety guardrails",
                    input_summary=case.combined_text,
                    output_summary=f"risk_level={risk_level}, red_flags/rules={len(red_flags)}",
                )
            ],
        }

    return node


def _medical_graph_assess(state: AgentGraphState) -> AgentGraphState:
    case = state["case"]
    try:
        assessment = assess_medical_graph(case.combined_text).to_dict()
        condition_scores = assessment.get("condition_scores", [])
        top = condition_scores[0] if condition_scores and isinstance(condition_scores[0], dict) else {}
        top_label = str(top.get("label") or top.get("condition_id") or "none")
        output_summary = f"graph_risk={assessment.get('risk_level', 'unknown')}, condition_candidates={len(condition_scores)}, top={top_label}"
    except Exception as exc:  # pragma: no cover - defensive fallback for corrupted local graph data
        assessment = {"error": str(exc), "condition_scores": [], "risk_level": "unknown"}
        output_summary = f"Medical graph assessment failed: {exc}"
    return {
        "medical_graph": assessment,
        "trace_steps": [
            _trace(
                node="medical_graph_assess",
                action="Run condition-expression graph assessment in parallel",
                input_summary=case.combined_text,
                output_summary=output_summary,
            )
        ],
    }


def _fuzzy_reason(state: AgentGraphState) -> AgentGraphState:
    fuzzy_state = fuzzy_reason(state.get("fuzzy_state") or understand_input(state["case"].combined_text))
    merged_risk, fuzzy_flags = _merge_fuzzy_risk_level(state.get("risk_level", "insufficient_info"), fuzzy_state.risk_distribution)
    red_flags = [*state.get("red_flags", [])]
    for flag in fuzzy_flags:
        if flag not in red_flags:
            red_flags.append(flag)
    return {
        "fuzzy_state": fuzzy_state,
        "risk_level": merged_risk,
        "red_flags": red_flags,
        "risk_distribution": fuzzy_state.risk_distribution,
        "fuzzy_triage": fuzzy_state.to_dict(),
        "trace_steps": [
            _trace(
                node="fuzzy_reason",
                action="Compute risk distribution, feature confidence, and next follow-up",
                input_summary=f"symptoms={len(fuzzy_state.matched_symptoms)}, known_features={len(fuzzy_state.feature_beliefs)}",
                output_summary=f"risk_distribution={fuzzy_state.risk_distribution}, merged_risk={merged_risk}, selected_feature={fuzzy_state.selected_feature or 'none'}",
            )
        ],
    }


def _compose_response(state: AgentGraphState) -> AgentGraphState:
    case = state["case"]
    risk_level = state["risk_level"]
    fuzzy_state = state.get("fuzzy_state") or fuzzy_reason(understand_input(case.combined_text))
    fuzzy_payload = fuzzy_state.to_dict()
    fuzzy_questions = [fuzzy_state.selected_question] if fuzzy_state.selected_question else []
    rule_questions = build_follow_up_questions(case, risk_level)
    questions = _filter_known_follow_up_questions(
        case=case,
        questions=_dedupe_questions([*fuzzy_questions, *rule_questions]),
        fuzzy_state=fuzzy_state,
        matched_concepts=state.get("matched_concepts", []),
    )
    follow_up_analysis = _merge_fuzzy_follow_up_analysis(
        analyze_follow_up_questions(case, questions),
        fuzzy_payload,
    )
    questions = [str(item.get("question", "")) for item in follow_up_analysis if str(item.get("question", "")).strip()]
    missing_slots = _missing_slots(case)
    awaiting_user = risk_level == "insufficient_info"
    route = "awaiting_user" if awaiting_user else "continue"
    return {
        "follow_up_questions": questions,
        "follow_up_analysis": follow_up_analysis,
        "risk_distribution": fuzzy_state.risk_distribution,
        "fuzzy_triage": fuzzy_payload,
        "missing_slots": missing_slots,
        "awaiting_user": awaiting_user,
        "trace_steps": [
            _trace(
                node="compose_response",
                action="Compose reasoning result and one-turn follow-up",
                input_summary=f"risk_distribution={fuzzy_state.risk_distribution}; missing_slots={', '.join(missing_slots) if missing_slots else 'none'}",
                output_summary=f"follow_ups={len(questions)}, selected_feature={fuzzy_state.selected_feature or 'none'}, awaiting_user={awaiting_user}",
                route=route,
            )
        ],
    }


def _retrieve_evidence(retriever: MedicalRetriever) -> Callable[[AgentGraphState], AgentGraphState]:
    def node(state: AgentGraphState) -> AgentGraphState:
        case = state["case"]
        query, keywords = build_structured_query(case)
        retrieved = retriever.search(query, top_k=state.get("top_k", 4))
        evidence = [
            Evidence(
                source=item.document.source,
                title=item.document.title,
                text=_trim(item.document.text),
                score=item.score,
            )
            for item in retrieved
        ]
        return {
            "retrieved_evidence": evidence,
            "trace_steps": [
                _trace(
                    node="retrieve_evidence",
                    action="Run keyword-enhanced medical retrieval",
                    input_summary=query,
                    output_summary=f"evidence_hits={len(evidence)}, keywords={', '.join(keywords[:6]) if keywords else 'none'}",
                )
            ],
        }

    return node


def _suggest_pathways(state: AgentGraphState) -> AgentGraphState:
    case = state["case"]
    risk_level = state["risk_level"]
    suggestions = suggest_possible_conditions(case, risk_level)
    return {
        "possible_conditions": suggestions,
        "trace_steps": [
            _trace(
                node="suggest_pathways",
                action="Generate possible care paths",
                input_summary=f"risk_level={risk_level}",
                output_summary=f"pathways={len(suggestions)}",
            )
        ],
    }


def _recommend_steps(state: AgentGraphState) -> AgentGraphState:
    risk_level = state["risk_level"]
    red_flags = state.get("red_flags", [])
    steps = recommended_steps(risk_level, red_flags)
    return {
        "recommended_next_steps": steps,
        "trace_steps": [
            _trace(
                node="recommend_steps",
                action="Generate recommended next steps",
                input_summary=f"risk_level={risk_level}, red_flags={len(red_flags)}",
                output_summary=f"steps={len(steps)}",
            )
        ],
    }


def _format_result() -> Callable[[AgentGraphState], AgentGraphState]:
    def node(state: AgentGraphState) -> AgentGraphState:
        format_step = _trace(
            node="format_result",
            action="Format structured output",
            input_summary=f"awaiting_user={state.get('awaiting_user', False)}",
            output_summary="Generated TriageResult",
        )
        trace_steps = [*state.get("trace_steps", []), format_step]
        closing_summary = _closing_summary(state)
        follow_up_questions = [] if closing_summary else state.get("follow_up_questions", [])
        result = TriageResult(
            risk_level=state["risk_level"],
            follow_up_questions=follow_up_questions,
            follow_up_analysis=state.get("follow_up_analysis", []),
            risk_distribution=state.get("risk_distribution", {}),
            fuzzy_triage=state.get("fuzzy_triage", {}),
            medical_graph=state.get("medical_graph", {}),
            possible_conditions=state.get("possible_conditions", []),
            recommended_next_steps=state.get("recommended_next_steps", []),
            red_flags=state.get("red_flags", []),
            patient_expressions=[expression_to_dict(item) for item in state.get("patient_expressions", [])],
            matched_concepts=[concept_to_dict(concept) for concept in state.get("matched_concepts", [])],
            retrieved_evidence=state.get("retrieved_evidence", []),
            agent_trace=trace_steps,
            awaiting_user=state.get("awaiting_user", False),
            closing_summary=closing_summary,
        )
        return {
            "result": result,
            "trace_steps": [format_step],
        }

    return node


def _closing_summary(state: AgentGraphState) -> str | None:
    if not _ready_to_conclude(state):
        return None
    risk_level = state["risk_level"]
    possible_conditions = state.get("possible_conditions", [])
    recommended_next_steps = state.get("recommended_next_steps", [])
    condition_text = _condition_text(possible_conditions, risk_level)
    action_text = _action_text(recommended_next_steps, possible_conditions, risk_level)
    return f"{condition_text}{action_text} Do you have any other symptoms or new changes?"


def _ready_to_conclude(state: AgentGraphState) -> bool:
    risk_level = state["risk_level"]
    if risk_level == "insufficient_info" or state.get("awaiting_user", False):
        return False
    questions = state.get("follow_up_questions", [])
    if any(_is_safety_gate_question(question) for question in questions):
        return False
    case = state["case"]
    if not _basic_slots_complete(case):
        return False
    if not _domain_red_flags_answered(case):
        return False
    for item in state.get("follow_up_analysis", []):
        question = str(item.get("question", ""))
        if question and _question_still_needs_answer(question, case, float(item.get("information_gain", 0))):
            return False
    return True


def _basic_slots_complete(case: PatientCase) -> bool:
    return all(
        [
            case.effective_age is not None,
            bool(case.duration),
            bool(case.severity),
            bool(case.medical_history),
        ]
    )


def _domain_red_flags_answered(case: PatientCase) -> bool:
    raw = case.combined_text
    text = normalize_clinical_text(raw).lower()
    if _contains_any(text, ("abdominal", "stomach", "vomit", "nausea", "diarrhea", "blood in stool")):
        if not _gi_red_flags_answered(raw):
            return False
    if _contains_any(text, ("cough", "sore throat", "runny nose", "chest", "breath", "wheez")):
        if not _respiratory_red_flags_answered(raw):
            return False
    if _contains_any(text, ("dizzy", "dizziness", "faint", "blurred vision")):
        if not (_neurologic_red_flags_answered(raw) and _respiratory_red_flags_answered(raw)):
            return False
    if _contains_any(raw, ("insect bite", "bug bite", "mosquito bite", "itchy skin", "rash", "redness", "swelling", "itch")):
        if not _allergic_skin_red_flags_answered(raw):
            return False
    return True


def _question_still_needs_answer(question: str, case: PatientCase, information_gain: float) -> bool:
    if _is_safety_gate_question(question):
        return True
    lowered = question.lower()
    if "age" in lowered or "birth year" in lowered:
        return case.effective_age is None
    if "when did" in lowered or "how long" in lowered or "start" in lowered:
        return not case.duration
    if "severity" in lowered or "mild" in lowered or "moderate" in lowered or "severe" in lowered:
        return not case.severity
    if "medical history" in lowered or "pregnancy" in lowered or "allerg" in lowered:
        return not case.medical_history
    if _contains_any(question, ("unable to keep fluids down", "urine", "bloody stool", "black stool", "severe pain", "severe abdominal pain", "vomiting blood", "dehydration", "vomiting", "diarrhea", "highest temperature", "high fever")):
        return not _gi_red_flags_answered(case.combined_text)
    if _contains_any(question, ("chest pain", "shortness of breath", "difficulty breathing", "wheezing", "oxygen", "blue lips")):
        return not _respiratory_red_flags_answered(case.combined_text)
    if _contains_any(question, ("one-sided weakness", "slurred speech", "confusion", "fainting", "sudden")):
        return not _neurologic_red_flags_answered(case.combined_text)
    if _contains_any(question, ("throat tightness", "lips", "tongue swelling", "redness", "swelling", "fever", "pain")):
        return not _allergic_skin_red_flags_answered(case.combined_text)
    return information_gain >= 2.0


def _is_safety_gate_question(question: str) -> bool:
    lowered = question.lower()
    return "emergency" in lowered or "currently safe" in lowered


def _gi_red_flags_answered(text: str) -> bool:
    hydration_answered = _contains_any(
        text,
        ("can drink", "able to drink", "can keep fluids down", "normal urine", "urine output is not reduced", "unable to drink", "vomit after drinking", "very little urine", "reduced urine", "dehydration"),
    )
    bleeding_or_pain_answered = _contains_any(
        text,
        ("no bloody stool", "no black stool", "no vomiting blood", "no severe abdominal pain", "bloody stool", "black stool", "vomiting blood", "severe abdominal pain", "right lower abdomen"),
    )
    return hydration_answered and bleeding_or_pain_answered


def _respiratory_red_flags_answered(text: str) -> bool:
    return _contains_any(
        text,
        (
            "no chest pain",
            "no shortness of breath",
            "no difficulty breathing",
            "chest pain",
            "shortness of breath",
            "difficulty breathing",
            "wheezing",
            "blue lips",
            "oxygen",
            "can't breathe",
        ),
    )


def _neurologic_red_flags_answered(text: str) -> bool:
    return _contains_any(
        text,
        (
            "no one-sided weakness",
            "no slurred speech",
            "no confusion",
            "one-sided weakness",
            "slurred speech",
            "confusion",
            "fainting",
            "sudden",
        ),
    )


def _allergic_skin_red_flags_answered(text: str) -> bool:
    airway_answered = _contains_any(
        text,
        (
            "no difficulty breathing",
            "no throat tightness",
            "no lip or tongue swelling",
            "difficulty breathing",
            "throat tightness",
            "lip or tongue swelling",
        ),
    )
    spreading_answered = _contains_any(
        text,
        (
            "no fever",
            "no significant pain",
            "not spreading quickly",
            "redness is not spreading",
            "swelling is not spreading",
            "fever",
            "spreading quickly",
            "significant pain",
        ),
    )
    return airway_answered and spreading_answered


def _condition_text(possible_conditions: list[str], risk_level: RiskLevel) -> str:
    if risk_level == "emergency":
        return "This may involve an emergency risk that needs immediate care. "
    if possible_conditions:
        candidates = ", ".join(possible_conditions[:2])
        if risk_level == "urgent":
            return f"This may be related to {candidates} and should be assessed today. "
        if risk_level == "self_care":
            return f"This is more consistent with a milder pattern such as {candidates}. "
        return f"This is more consistent with a pattern such as {candidates}. "
    return "The available information is enough for an initial triage assessment. "


def _action_text(recommended_next_steps: list[str], possible_conditions: list[str], risk_level: RiskLevel) -> str:
    if risk_level == "emergency":
        return "You should seek emergency care immediately or call local emergency services. "
    condition_blob = " ".join(possible_conditions)
    if any(term in condition_blob.lower() for term in ["gastroenteritis", "gastritis", "indigestion"]):
        return "For now, take small frequent sips of fluid, eat lightly, and rest while watching urine output, temperature, abdominal pain, and stool color; seek same-day care if you cannot keep fluids down, urinate very little, have bloody or black stool, severe abdominal pain, persistent high fever, or worsening symptoms. "
    if any(term in condition_blob.lower() for term in ["upper respiratory", "flu", "covid", "throat", "sinus"]):
        return "For now, rest, hydrate, and monitor temperature and breathing; contact a clinician if chest pain, shortness of breath, difficulty breathing, persistent high fever, clear worsening, or symptoms lasting more than a week occur. "
    if any(term in condition_blob.lower() for term in ["insect", "skin", "local reaction", "rash"]):
        return "For now, keep the area clean, avoid scratching, and monitor the redness or swelling; seek care if it spreads quickly, fever or significant pain appears, or breathing difficulty or throat tightness occurs. "
    if any(term in condition_blob.lower() for term in ["dehydration", "low blood pressure", "inner-ear", "neurologic", "cardiac"]):
        return "For now, sit or lie down, hydrate, and avoid being alone while symptomatic; seek care if fainting, chest pain, shortness of breath, one-sided weakness, slurred speech, or worsening symptoms occur. "
    if not recommended_next_steps:
        return "For now, monitor for change and seek care promptly if symptoms worsen. "
    steps = "; ".join(step.rstrip(".") for step in recommended_next_steps[:2])
    return f"Next steps: {steps}. "


def _route_after_follow_up(state: AgentGraphState) -> str:
    return "awaiting_user" if state.get("awaiting_user", False) else "continue"


def _merge_fuzzy_risk_level(current: RiskLevel, distribution: dict[str, float]) -> tuple[RiskLevel, list[str]]:
    if current == "emergency":
        return current, []
    emergency = float(distribution.get("emergency", 0.0))
    urgent = float(distribution.get("urgent", 0.0))
    if emergency >= 0.42:
        return "emergency", ["Symptom pattern suggests elevated emergency risk"]
    if current in {"urgent", "self_care"}:
        return current, []
    if urgent >= 0.45:
        return "urgent", ["Symptom pattern suggests elevated urgent-care risk"]
    return current, []


def _missing_slots(case: PatientCase) -> list[str]:
    missing: list[str] = []
    if case.age is None:
        missing.append("age")
    if not case.duration:
        missing.append("duration")
    if not case.severity:
        missing.append("severity")
    if not case.medical_history:
        missing.append("medical_history")
    return missing


def _dedupe_questions(questions: list[str | None]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for question in questions:
        if not question:
            continue
        key = "".join(question.split())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(question)
    return deduped[:5]


def _filter_known_follow_up_questions(
    case: PatientCase,
    questions: list[str],
    fuzzy_state: FuzzyReasoningState,
    matched_concepts: list[MatchedConcept],
) -> list[str]:
    filtered: list[str] = []
    for question in questions:
        if _question_already_answered(question, case, fuzzy_state, matched_concepts):
            continue
        filtered.append(question)
    return filtered[:5]


def _question_already_answered(
    question: str,
    case: PatientCase,
    fuzzy_state: FuzzyReasoningState,
    matched_concepts: list[MatchedConcept],
) -> bool:
    lowered_question = question.lower()
    if any(term in lowered_question for term in ["how long", "when did", "start", "duration"]):
        return bool(case.duration)
    if any(term in lowered_question for term in ["mild", "moderate", "severe", "severity"]):
        return bool(case.severity)
    if any(term in lowered_question for term in ["medical history", "pregnancy", "allerg", "immune"]):
        return bool(case.medical_history)
    if "diarrhea" in lowered_question or "loose stool" in lowered_question:
        return _contains_any(case.combined_text, ("diarrhea", "loose stool", "loose stools", "no diarrhea"))
    if "vomit" in lowered_question or "vomiting" in lowered_question:
        return _contains_any(case.combined_text, ("vomit", "vomiting", "nausea", "nauseated", "no vomiting"))
    if "fever" in lowered_question or "temperature" in lowered_question:
        return _contains_any(case.combined_text, ("fever", "temperature", "37", "38", "39", "40", "high fever"))
    terms = _question_key_terms(question)
    if not terms:
        return False
    answered_features = {
        feature_id
        for feature_id, belief in fuzzy_state.feature_beliefs.items()
        if abs(belief.confidence) >= 0.2
    }
    has_follow_up_context = bool(case.free_text)
    if not has_follow_up_context:
        return False
    if "chest pain" in terms or "shortness of breath" in terms or "difficulty breathing" in terms:
        known_concepts = {concept.canonical for concept in matched_concepts}
        if known_concepts & {"chest pain", "chest discomfort", "shortness of breath"}:
            return True
        if _contains_any(case.combined_text, ("chest pressure", "chest tightness", "can't breathe", "shortness of breath", "difficulty breathing", "chest pain")):
            return True
    if {"one-sided weakness", "slurred speech", "confusion"} & terms:
        return "neurologic_red_flags" in answered_features or _contains_any(
            case.combined_text,
            ("one-sided weakness", "slurred speech", "confusion", "fainting", "sudden"),
        )
    if {"unable to keep fluids down"} & terms:
        return "dehydration" in answered_features
    if {"bloody stool", "black stool", "severe abdominal pain"} & terms:
        return "bloody_stool_or_severe_pain" in answered_features
    return False


def _contains_any(text: str, needles: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(needle.lower() in lowered for needle in needles)


def _merge_fuzzy_follow_up_analysis(
    analysis: list[dict[str, object]],
    fuzzy_payload: dict[str, object],
) -> list[dict[str, object]]:
    fuzzy_by_question = {
        str(item.get("question")): item
        for item in fuzzy_payload.get("candidate_features", fuzzy_payload.get("candidate_questions", []))
        if isinstance(item, dict)
    }
    merged: list[dict[str, object]] = []
    for item in analysis:
        question = str(item.get("question", ""))
        fuzzy_item = fuzzy_by_question.get(question)
        if fuzzy_item is None:
            fuzzy_item = _matching_fuzzy_question(question, fuzzy_by_question.values())
        if fuzzy_item is None:
            merged.append(item)
            continue
        merged.append(
            {
                **item,
                "information_gain": fuzzy_item.get("information_gain", item.get("information_gain", 0)),
                "source": fuzzy_item.get("source", "fuzzy_symptom_dictionary"),
                "reason": fuzzy_item.get("reason", item.get("reason", "")),
                "feature_id": fuzzy_item.get("feature_id", fuzzy_item.get("feature", "")),
                "effective_weight": fuzzy_item.get("effective_weight", 0),
                "suppression_notes": fuzzy_item.get("suppression_notes", []),
            }
        )
    return sorted(merged, key=lambda item: float(item.get("information_gain", 0)), reverse=True)


def _matching_fuzzy_question(question: str, fuzzy_items) -> dict[str, object] | None:
    question_terms = _question_key_terms(question)
    if not question_terms:
        return None
    for item in fuzzy_items:
        item_terms = _question_key_terms(str(item.get("question", "")))
        if len(question_terms & item_terms) >= 2:
            return item
    return None


def _question_key_terms(question: str) -> set[str]:
    known_terms = {
        "one-sided weakness", "slurred speech", "confusion", "chest pain", "shortness of breath",
        "difficulty breathing", "cold sweat", "heat exposure", "low fluid intake", "urine",
        "unable to keep fluids down", "bloody stool", "black stool", "severe abdominal pain",
        "wound", "gaping", "numbness", "activity", "uncontrolled", "fever", "chills",
        "self-harm", "suicidal",
    }
    lowered = question.lower()
    return {term for term in known_terms if term in lowered}


def _trace(node: str, action: str, input_summary: str, output_summary: str, route: str | None = None) -> AgentTraceStep:
    return AgentTraceStep(
        node=node,
        action=action,
        input_summary=_shorten(input_summary),
        output_summary=_shorten(output_summary),
        route=route,
    )


def _summarize_case(case: PatientCase) -> str:
    return case.combined_text or "No case text yet"


def _trim(text: str, limit: int = 520) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _shorten(text: str, limit: int = 140) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."
