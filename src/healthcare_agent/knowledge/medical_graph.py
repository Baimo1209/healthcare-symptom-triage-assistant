from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from ..core.schema import RiskLevel
from .patient_expressions import match_patient_expressions

RISK_ORDER: dict[RiskLevel, int] = {
    "self_care": 0,
    "routine": 1,
    "insufficient_info": 1,
    "urgent": 2,
    "emergency": 3,
}
EN_DURATION_RE = re.compile(
    r"\b(?:for\s+)?(?:\d+|one|two|three|several|a few)\s*"
    r"(?:minutes?|hours?|days?|weeks?|months?|years?)\b|"
    r"\b(?:today|yesterday|tonight|this morning|this afternoon|this evening)\b",
    re.IGNORECASE,
)
NEGATION_PREFIX_RE = re.compile(r"(?:^|\b)(?:no|not|without|denies?|denied|negative for)\b[^.;!?]{0,96}$", re.IGNORECASE)
CONTRAST_TERMS = ("but", "however", "although", "still", "yet")
CLAUSE_BOUNDARY_CHARS = ".;:!?\n"
INJURY_ANCHOR_TERMS = (
    "injury",
    "trauma",
    "fracture",
    "sprain",
    "ankle",
    "knee",
    "hip",
    "wound",
    "deformity",
    "swelling",
    "pain",
    "numbness",
    "bleeding",
    "burn",
)
STOP_SCORE_THRESHOLD = 1.25
AMBIGUOUS_MARGIN = 0.25
NEGATED_RED_FLAG_PENALTY = 1.05
NEGATED_TYPICAL_PENALTY = 0.65
UNANCHORED_RED_FLAG_ONLY_FACTOR = 0.35
UNANCHORED_INJURY_FACTOR = 0.25
UNANCHORED_EMERGENCY_FACTOR = 0.4
MISSING_TRIGGER_CONTEXT_FACTOR = 0.7
MISSING_NAMED_CONTEXT_FACTOR = 0.6
NEGATIVE_EXPRESSION_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "airway_allergy": ("breathlessness", "wheezing", "throat_tongue_swelling"),
}


@dataclass(frozen=True, slots=True)
class SymptomExpressionNode:
    expression_id: str
    label: str
    aliases: tuple[str, ...]
    expression_type: str
    body_region: str
    default_confidence: float
    modifier_terms: dict[str, dict[str, tuple[str, ...]]]


@dataclass(frozen=True, slots=True)
class ConditionNode:
    condition_id: str
    label: str
    aliases: tuple[str, ...]
    condition_type: str
    baseline_risk: RiskLevel
    typical_expressions: tuple[str, ...]
    red_flag_expressions: tuple[str, ...]
    risk_escalation_rules: tuple[dict[str, object], ...]
    care_actions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CareActionNode:
    care_action_id: str
    label: str
    risk_level: RiskLevel
    applies_when: dict[str, object]
    advice_templates: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RiskSignalNode:
    risk_signal_id: str
    label: str
    terms: tuple[str, ...]
    risk_level: RiskLevel
    linked_expressions: tuple[str, ...]
    immediate_action: str


@dataclass(frozen=True, slots=True)
class GraphRelation:
    source_type: str
    source_id: str
    relation: str
    target_type: str
    target_id: str
    weight: float
    modifier_effects: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MedicalGraph:
    expressions: dict[str, SymptomExpressionNode]
    conditions: dict[str, ConditionNode]
    care_actions: dict[str, CareActionNode]
    risk_signals: dict[str, RiskSignalNode]
    relations: tuple[GraphRelation, ...]


@dataclass(frozen=True, slots=True)
class ExpressionState:
    expression_id: str
    confidence: float
    matched_text: str
    evidence: str
    intensity: str | None = None
    frequency: str | None = None
    duration: str | None = None
    progression: str | None = None
    functional_impact: str | None = None
    negated: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "expression_id": self.expression_id,
            "confidence": round(self.confidence, 3),
            "matched_text": self.matched_text,
            "intensity": self.intensity,
            "frequency": self.frequency,
            "duration": self.duration,
            "progression": self.progression,
            "functional_impact": self.functional_impact,
            "negated": self.negated,
            "evidence": self.evidence,
        }


@dataclass(frozen=True, slots=True)
class ConditionScore:
    condition_id: str
    label: str
    score: float
    risk_level: RiskLevel
    supporting_expressions: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "condition_id": self.condition_id,
            "label": self.label,
            "score": round(self.score, 3),
            "risk_level": self.risk_level,
            "supporting_expressions": list(self.supporting_expressions),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class FollowUpDecision:
    should_continue_asking: bool
    stop_reason: str
    next_expression_id: str | None = None
    next_question: str | None = None
    target_condition_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "should_continue_asking": self.should_continue_asking,
            "stop_reason": self.stop_reason,
            "next_expression_id": self.next_expression_id,
            "next_question": self.next_question,
            "target_condition_id": self.target_condition_id,
        }


@dataclass(frozen=True, slots=True)
class GraphAssessment:
    expression_states: dict[str, ExpressionState]
    condition_scores: tuple[ConditionScore, ...]
    risk_level: RiskLevel
    care_actions: tuple[CareActionNode, ...]
    risk_signals: tuple[RiskSignalNode, ...]
    follow_up_decision: FollowUpDecision

    def to_dict(self) -> dict[str, object]:
        return {
            "expression_states": {key: value.to_dict() for key, value in self.expression_states.items()},
            "condition_scores": [item.to_dict() for item in self.condition_scores],
            "risk_level": self.risk_level,
            "care_actions": [
                {
                    "care_action_id": item.care_action_id,
                    "label": item.label,
                    "risk_level": item.risk_level,
                    "advice_templates": list(item.advice_templates),
                }
                for item in self.care_actions
            ],
            "risk_signals": [
                {
                    "risk_signal_id": item.risk_signal_id,
                    "label": item.label,
                    "risk_level": item.risk_level,
                    "immediate_action": item.immediate_action,
                }
                for item in self.risk_signals
            ],
            "follow_up_decision": self.follow_up_decision.to_dict(),
        }


def assess_medical_graph(text: str, graph: MedicalGraph | None = None) -> GraphAssessment:
    graph = graph or load_medical_graph()
    states = understand_symptom_expressions(text, graph)
    condition_scores = score_conditions(states, graph)
    risk_signals = match_risk_signals(text, states, graph)
    risk_level = _combined_risk_level(condition_scores, risk_signals)
    care_actions = select_care_actions(condition_scores, states, risk_level, graph)
    follow_up_decision = decide_follow_up(condition_scores, states, risk_level, risk_signals, care_actions, graph)
    return GraphAssessment(
        expression_states=states,
        condition_scores=condition_scores,
        risk_level=risk_level,
        care_actions=care_actions,
        risk_signals=risk_signals,
        follow_up_decision=follow_up_decision,
    )


def understand_symptom_expressions(text: str, graph: MedicalGraph | None = None) -> dict[str, ExpressionState]:
    graph = graph or load_medical_graph()
    states: dict[str, ExpressionState] = {}
    lowered = text.lower()
    for node in graph.expressions.values():
        alias = _first_alias(text, lowered, node.aliases)
        if alias is None:
            continue
        negated = _is_negated(text, alias)
        confidence = -0.8 if negated else node.default_confidence
        modifiers = _extract_modifiers(text, node)
        states[node.expression_id] = ExpressionState(
            expression_id=node.expression_id,
            confidence=confidence,
            matched_text=alias,
            evidence=text,
            negated=negated,
            **modifiers,
        )
    _merge_patient_expression_states(text, states, graph)
    return states


def _merge_patient_expression_states(
    text: str,
    states: dict[str, ExpressionState],
    graph: MedicalGraph,
) -> None:
    for patient_expression in match_patient_expressions(text, limit=20):
        for expression_id in patient_expression.target_expressions:
            node = graph.expressions.get(expression_id)
            if node is None:
                continue
            negated = _is_negated(text, patient_expression.matched_phrase)
            confidence = -0.8 if negated else min(0.95, patient_expression.confidence or node.default_confidence)
            existing = states.get(expression_id)
            if existing is not None and abs(existing.confidence) >= abs(confidence):
                continue
            modifiers = _extract_modifiers(text, node)
            states[expression_id] = ExpressionState(
                expression_id=expression_id,
                confidence=confidence,
                matched_text=patient_expression.matched_phrase,
                evidence=f"patient_expression:{patient_expression.expression_id}",
                negated=negated,
                **modifiers,
            )


def score_conditions(
    states: dict[str, ExpressionState],
    graph: MedicalGraph | None = None,
) -> tuple[ConditionScore, ...]:
    graph = graph or load_medical_graph()
    by_condition: dict[str, float] = {}
    reasons: dict[str, list[str]] = {}
    supporting: dict[str, list[str]] = {}
    relation_supporting: dict[str, list[GraphRelation]] = {}
    for relation in graph.relations:
        if relation.source_type != "symptom_expression" or relation.target_type != "condition":
            continue
        state = states.get(relation.source_id)
        if state is None:
            continue
        condition = graph.conditions.get(relation.target_id)
        if condition is None:
            continue
        score = abs(state.confidence) * relation.weight
        if state.confidence > 0:
            for modifier, effect in relation.modifier_effects.items():
                if _state_has_modifier(state, modifier):
                    score += effect
            by_condition[relation.target_id] = by_condition.get(relation.target_id, 0.0) + score
            supporting.setdefault(relation.target_id, []).append(relation.source_id)
            relation_supporting.setdefault(relation.target_id, []).append(relation)
            reasons.setdefault(relation.target_id, []).append(f"{relation.source_id} {relation.relation} +{score:.2f}")
            continue
        if state.confidence >= 0:
            continue
        penalty = score * _negative_relation_penalty_factor(relation, condition)
        by_condition[relation.target_id] = by_condition.get(relation.target_id, 0.0) - penalty
        reasons.setdefault(relation.target_id, []).append(f"{relation.source_id} {relation.relation} -{penalty:.2f} (negated)")

    out: list[ConditionScore] = []
    for condition_id, score in by_condition.items():
        condition = graph.conditions[condition_id]
        support = tuple(dict.fromkeys(supporting.get(condition_id, [])))
        score = _apply_condition_specificity_adjustments(
            condition=condition,
            graph=graph,
            score=score,
            supporting_expressions=support,
            supporting_relations=tuple(relation_supporting.get(condition_id, [])),
        )
        if score <= 0:
            continue
        risk = _condition_risk(condition, states)
        out.append(
            ConditionScore(
                condition_id=condition_id,
                label=condition.label,
                score=round(score, 3),
                risk_level=risk,
                supporting_expressions=support,
                reasons=tuple(reasons.get(condition_id, [])),
            )
        )
    return tuple(sorted(out, key=lambda item: item.score, reverse=True))


def _negative_relation_penalty_factor(relation: GraphRelation, condition: ConditionNode) -> float:
    if relation.relation == "raises_condition_urgency" and condition.baseline_risk in {"self_care", "routine"}:
        return 0.1
    if relation.relation == "raises_condition_urgency" or relation.source_id in condition.red_flag_expressions:
        return NEGATED_RED_FLAG_PENALTY
    return NEGATED_TYPICAL_PENALTY


def _apply_condition_specificity_adjustments(
    *,
    condition: ConditionNode,
    graph: MedicalGraph,
    score: float,
    supporting_expressions: tuple[str, ...],
    supporting_relations: tuple[GraphRelation, ...],
) -> float:
    if not supporting_expressions:
        return score

    support = set(supporting_expressions)
    positive_typical = support & set(condition.typical_expressions)
    positive_red_flags = support & set(condition.red_flag_expressions)
    red_flag_only = bool(positive_red_flags) and not positive_typical
    urgency_only = supporting_relations and all(item.relation == "raises_condition_urgency" for item in supporting_relations)
    if red_flag_only or urgency_only:
        score *= UNANCHORED_RED_FLAG_ONLY_FACTOR

    trigger_contexts = {
        item
        for item in condition.typical_expressions
        if (node := graph.expressions.get(item)) is not None and node.expression_type == "trigger"
    }
    if trigger_contexts and not (support & trigger_contexts):
        score *= MISSING_TRIGGER_CONTEXT_FACTOR

    named_contexts = {item for item in condition.typical_expressions if item.endswith("_named_context")}
    if named_contexts and not (support & named_contexts):
        score *= MISSING_NAMED_CONTEXT_FACTOR

    if condition.baseline_risk == "emergency" and condition.red_flag_expressions and not positive_red_flags:
        score *= UNANCHORED_EMERGENCY_FACTOR

    if _is_injury_condition(condition) and not _has_injury_anchor(support):
        score *= UNANCHORED_INJURY_FACTOR

    return score


def _is_injury_condition(condition: ConditionNode) -> bool:
    text = f"{condition.condition_id} {condition.condition_type}".lower()
    return "injury" in text or "fracture" in text or "sprain" in text


def _has_injury_anchor(supporting_expressions: set[str]) -> bool:
    for expression_id in supporting_expressions:
        if expression_id == "unable_to_bear_weight":
            continue
        lowered = expression_id.lower()
        if any(term in lowered for term in INJURY_ANCHOR_TERMS):
            return True
    return False


def match_risk_signals(
    text: str,
    states: dict[str, ExpressionState],
    graph: MedicalGraph | None = None,
) -> tuple[RiskSignalNode, ...]:
    graph = graph or load_medical_graph()
    matched: list[RiskSignalNode] = []
    for signal in graph.risk_signals.values():
        linked = any(states.get(expression_id) and states[expression_id].confidence > 0 for expression_id in signal.linked_expressions)
        textual = any(_find_text_term(text, term) >= 0 and not _is_negated(text, term) for term in signal.terms)
        if linked or textual:
            matched.append(signal)
    return tuple(matched)


def select_care_actions(
    condition_scores: tuple[ConditionScore, ...],
    states: dict[str, ExpressionState],
    risk_level: RiskLevel,
    graph: MedicalGraph | None = None,
) -> tuple[CareActionNode, ...]:
    graph = graph or load_medical_graph()
    condition_ids = {condition_scores[0].condition_id} if condition_scores else set()
    selected: list[CareActionNode] = []
    for action in graph.care_actions.values():
        applies = action.applies_when
        required_conditions = set(str(item) for item in applies.get("conditions", []))
        if required_conditions and not (required_conditions & condition_ids):
            continue
        excluded = set(str(item) for item in applies.get("excluded_risk_levels", []))
        if risk_level in excluded:
            continue
        if not _required_expressions_present(applies.get("required_positive_expressions", []), states, positive=True):
            continue
        if not _required_expressions_present(applies.get("required_negative_expressions", []), states, positive=False):
            continue
        if RISK_ORDER[action.risk_level] > RISK_ORDER[risk_level]:
            continue
        selected.append(action)
    return tuple(sorted(selected, key=lambda item: RISK_ORDER[item.risk_level], reverse=True)[:3])


def decide_follow_up(
    condition_scores: tuple[ConditionScore, ...],
    states: dict[str, ExpressionState],
    risk_level: RiskLevel,
    risk_signals: tuple[RiskSignalNode, ...],
    care_actions: tuple[CareActionNode, ...],
    graph: MedicalGraph | None = None,
) -> FollowUpDecision:
    graph = graph or load_medical_graph()
    if risk_level == "emergency" or any(signal.risk_level == "emergency" for signal in risk_signals):
        return FollowUpDecision(False, "emergency_risk_signal")
    if not condition_scores:
        return FollowUpDecision(True, "no_condition_candidate", next_question="Please describe the main symptom and when it started.")

    top = condition_scores[0]
    runner_up = condition_scores[1] if len(condition_scores) > 1 else None
    margin = top.score - (runner_up.score if runner_up else 0.0)
    missing = _missing_condition_expressions(top.condition_id, states, graph)

    if top.score >= STOP_SCORE_THRESHOLD and margin >= AMBIGUOUS_MARGIN and care_actions:
        return FollowUpDecision(False, "condition_confidence_sufficient")
    if risk_level == "urgent" and top.score >= STOP_SCORE_THRESHOLD and care_actions:
        return FollowUpDecision(False, "urgent_action_available")
    if missing:
        expression_id = missing[0]
        return FollowUpDecision(
            True,
            "need_discriminating_expression",
            next_expression_id=expression_id,
            next_question=_question_for_expression(expression_id, graph),
            target_condition_id=top.condition_id,
        )
    if top.score >= STOP_SCORE_THRESHOLD and care_actions:
        return FollowUpDecision(False, "condition_confidence_sufficient")
    return FollowUpDecision(True, "need_more_information", next_question="What other symptoms do you have, and are symptoms getting worse?", target_condition_id=top.condition_id)


@lru_cache(maxsize=2)
def load_medical_graph(path: str | None = None) -> MedicalGraph:
    root = Path(path) if path else _default_graph_path()
    expressions_raw = _read_json(root / "symptom_expression_nodes.json")
    conditions_raw = _read_json(root / "condition_nodes.json")
    care_raw = _read_json(root / "care_action_nodes.json")
    signals_raw = _read_json(root / "risk_signal_nodes.json")
    relations_raw = _read_json(root / "relations.json")
    return MedicalGraph(
        expressions={
            str(key): SymptomExpressionNode(
                expression_id=str(key),
                label=str(value.get("label", key)),
                aliases=tuple(sorted({str(alias) for alias in value.get("aliases", [])}, key=len, reverse=True)),
                expression_type=str(value.get("expression_type", "symptom")),
                body_region=str(value.get("body_region", "")),
                default_confidence=float(value.get("default_confidence", 0.8)),
                modifier_terms=_modifier_terms(value.get("modifier_terms", {})),
            )
            for key, value in expressions_raw.items()
            if isinstance(value, dict)
        },
        conditions={
            str(key): ConditionNode(
                condition_id=str(key),
                label=str(value.get("label", key)),
                aliases=tuple(str(item) for item in value.get("aliases", [])),
                condition_type=str(value.get("condition_type", "")),
                baseline_risk=_risk_level(str(value.get("baseline_risk", "routine"))),
                typical_expressions=tuple(str(item) for item in value.get("typical_expressions", [])),
                red_flag_expressions=tuple(str(item) for item in value.get("red_flag_expressions", [])),
                risk_escalation_rules=tuple(item for item in value.get("risk_escalation_rules", []) if isinstance(item, dict)),
                care_actions=tuple(str(item) for item in value.get("care_actions", [])),
            )
            for key, value in conditions_raw.items()
            if isinstance(value, dict)
        },
        care_actions={
            str(key): CareActionNode(
                care_action_id=str(key),
                label=str(value.get("label", key)),
                risk_level=_risk_level(str(value.get("risk_level", "routine"))),
                applies_when=value.get("applies_when", {}) if isinstance(value.get("applies_when", {}), dict) else {},
                advice_templates=tuple(str(item) for item in value.get("advice_templates", [])),
            )
            for key, value in care_raw.items()
            if isinstance(value, dict)
        },
        risk_signals={
            str(key): RiskSignalNode(
                risk_signal_id=str(key),
                label=str(value.get("label", key)),
                terms=tuple(str(item) for item in value.get("terms", [])),
                risk_level=_risk_level(str(value.get("risk_level", "urgent"))),
                linked_expressions=tuple(str(item) for item in value.get("linked_expressions", [])),
                immediate_action=str(value.get("immediate_action", "")),
            )
            for key, value in signals_raw.items()
            if isinstance(value, dict)
        },
        relations=tuple(
            GraphRelation(
                source_type=str(item.get("source_type", "")),
                source_id=str(item.get("source_id", "")),
                relation=str(item.get("relation", "")),
                target_type=str(item.get("target_type", "")),
                target_id=str(item.get("target_id", "")),
                weight=float(item.get("weight", 0.0)),
                modifier_effects={
                    str(key): float(value)
                    for key, value in item.get("modifier_effects", {}).items()
                }
                if isinstance(item.get("modifier_effects", {}), dict)
                else {},
            )
            for item in relations_raw
            if isinstance(item, dict)
        ),
    )


def _condition_risk(condition: ConditionNode, states: dict[str, ExpressionState]) -> RiskLevel:
    risk = condition.baseline_risk
    for rule in condition.risk_escalation_rules:
        expression_id = str(rule.get("if_expression", ""))
        state = states.get(expression_id)
        if state is None or state.confidence < float(rule.get("min_confidence", 0.0)):
            continue
        modifier = rule.get("modifier")
        if modifier and not _state_has_modifier(state, str(modifier)):
            continue
        target = _risk_level(str(rule.get("raise_to", risk)))
        if RISK_ORDER[target] > RISK_ORDER[risk]:
            risk = target
    return risk


def _combined_risk_level(condition_scores: tuple[ConditionScore, ...], signals: tuple[RiskSignalNode, ...]) -> RiskLevel:
    risk: RiskLevel = "routine"
    if condition_scores:
        risk = condition_scores[0].risk_level
    for signal in signals:
        if RISK_ORDER[signal.risk_level] > RISK_ORDER[risk]:
            risk = signal.risk_level
    return risk


def _required_expressions_present(raw: object, states: dict[str, ExpressionState], positive: bool) -> bool:
    required = [str(item) for item in raw] if isinstance(raw, list) else []
    if not required:
        return True
    if positive:
        return any((state := states.get(item)) is not None and state.confidence > 0.5 for item in required)
    return all((state := states.get(item)) is None or state.confidence < 0.5 for item in required)


def _missing_condition_expressions(
    condition_id: str,
    states: dict[str, ExpressionState],
    graph: MedicalGraph,
) -> list[str]:
    condition = graph.conditions.get(condition_id)
    if condition is None:
        return []
    known_positive = {key for key, state in states.items() if state.confidence > 0.5}
    known_negative = {key for key, state in states.items() if state.confidence < -0.5}
    ordered = [*condition.red_flag_expressions, *condition.typical_expressions]
    missing: list[str] = []
    for expression_id in ordered:
        if expression_id in known_positive or expression_id in known_negative:
            continue
        equivalents = NEGATIVE_EXPRESSION_EQUIVALENTS.get(expression_id, ())
        if equivalents and any(item in known_negative for item in equivalents):
            continue
        if expression_id not in graph.expressions:
            continue
        missing.append(expression_id)
    return list(dict.fromkeys(missing))


def _question_for_expression(expression_id: str, graph: MedicalGraph) -> str:
    node = graph.expressions.get(expression_id)
    if node is None:
        return "What other symptoms do you have, and are symptoms getting worse?"
    label = node.label
    if node.expression_type == "trigger":
        return f"Have you recently had {label}?"
    if node.expression_type == "red_flag_feature":
        return f"Do you have {label}?"
    return f"Is this accompanied by {label}?"


def _extract_modifiers(text: str, node: SymptomExpressionNode) -> dict[str, str | None]:
    modifiers: dict[str, str | None] = {
        "intensity": None,
        "frequency": None,
        "duration": _duration(text),
        "progression": None,
        "functional_impact": None,
    }
    for field, groups in node.modifier_terms.items():
        if field not in modifiers:
            continue
        for label, terms in groups.items():
            if any(_find_text_term(text, term) >= 0 for term in terms):
                modifiers[field] = label
                break
    return modifiers


def _state_has_modifier(state: ExpressionState, modifier: str) -> bool:
    return modifier in {
        state.intensity,
        state.frequency,
        state.duration,
        state.progression,
        state.functional_impact,
    }


def _first_alias(text: str, lowered: str, aliases: tuple[str, ...]) -> str | None:
    for alias in aliases:
        if not alias:
            continue
        if _find_text_term(lowered, alias.lower()) >= 0:
            return alias
    return None


def _is_negated(text: str, alias: str) -> bool:
    indexes = [match.start() for match in re.finditer(re.escape(alias), text, flags=re.IGNORECASE)]
    if not indexes:
        return False
    return all(_is_negated_occurrence(text, index) for index in indexes)


def _is_negated_occurrence(text: str, index: int) -> bool:
    prefix = text[:index]
    clause_start = max((prefix.rfind(char) for char in CLAUSE_BOUNDARY_CHARS), default=-1) + 1
    clause_prefix = text[clause_start:index]
    lowered = clause_prefix.lower()
    negation_matches = list(re.finditer(r"(?:^|\b)(?:no|not|without|denies?|denied|negative for)\b", lowered))
    if not negation_matches:
        return False
    negation_index = negation_matches[-1].start()
    contrast_index = max((lowered.rfind(term) for term in CONTRAST_TERMS), default=-1)
    if contrast_index > negation_index:
        return False
    return bool(NEGATION_PREFIX_RE.search(clause_prefix))


def _duration(text: str) -> str | None:
    match = EN_DURATION_RE.search(text)
    return match.group(0) if match else None


def _modifier_terms(raw: object) -> dict[str, dict[str, tuple[str, ...]]]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, tuple[str, ...]]] = {}
    for field, groups in raw.items():
        if not isinstance(groups, dict):
            continue
        out[str(field)] = {
            str(label): tuple(str(term) for term in terms)
            for label, terms in groups.items()
            if isinstance(terms, list)
        }
    return out


def _read_json(path: Path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _default_graph_path() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "medical_graph"


def _risk_level(value: str) -> RiskLevel:
    return value if value in RISK_ORDER else "routine"  # type: ignore[return-value]


def _is_ascii(value: str) -> bool:
    return all(ord(char) < 128 for char in value)


def _find_text_term(text: str, term: str) -> int:
    if not term:
        return -1
    if _is_ascii(term):
        match = re.search(rf"(?<![A-Za-z0-9]){re.escape(term.lower())}(?![A-Za-z0-9])", text.lower())
        return -1 if match is None else match.start()
    return -1
