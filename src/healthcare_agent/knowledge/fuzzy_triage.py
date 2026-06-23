from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

from ..core.schema import PatientCase, RiskLevel, TriageResult

FUZZY_DICTIONARY_NAME = "fuzzy_symptom_dictionary.json"
RISK_LEVELS: tuple[RiskLevel, ...] = ("emergency", "urgent", "routine", "self_care")
DEFAULT_DISTRIBUTION: dict[RiskLevel, float] = {"emergency": 0.05, "urgent": 0.2, "routine": 0.5, "self_care": 0.25}
EN_NEGATION_RE = re.compile(r"(?:^|\b)(no|not|without|denies?|denied|negative for)\b[^.;!?]{0,96}$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class SeverityModifier:
    weak_terms: tuple[str, ...] = ()
    strong_terms: tuple[str, ...] = ()
    weak_confidence: float = 0.45
    strong_confidence: float = 0.95
    feature_boosts: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SymptomNode:
    symptom_id: str
    aliases: tuple[str, ...]
    base_risk_vector: dict[RiskLevel, float]
    diagnostic_weight: float
    candidate_features: tuple[str, ...]
    severity_modifier: SeverityModifier = field(default_factory=SeverityModifier)


@dataclass(frozen=True, slots=True)
class FeatureNode:
    feature_id: str
    terms: tuple[str, ...]
    risk_effect: dict[RiskLevel, float]
    diagnostic_weight: float
    prior_positive: float
    question_intent: str
    question_slots: tuple[str, ...]
    answer_patterns: dict[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class FeatureRelation:
    source: str
    target: str
    relation_type: str
    suppression: float = 0.0
    boost: float = 0.0


@dataclass(frozen=True, slots=True)
class FuzzyDictionary:
    symptoms: dict[str, SymptomNode]
    features: dict[str, FeatureNode]
    relations: tuple[FeatureRelation, ...]


@dataclass(frozen=True, slots=True)
class SymptomBelief:
    symptom_id: str
    matched_text: str
    confidence: float
    diagnostic_weight: float
    base_risk_vector: dict[RiskLevel, float]
    severity_label: str = "default"


@dataclass(slots=True)
class FeatureBelief:
    feature_id: str
    confidence: float = 0.0
    evidence: list[str] = field(default_factory=list)
    last_updated_turn: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_id": self.feature_id,
            "confidence": round(self.confidence, 3),
            "evidence": list(self.evidence),
            "last_updated_turn": self.last_updated_turn,
        }


@dataclass(frozen=True, slots=True)
class CandidateFeatureScore:
    feature_id: str
    question: str
    information_gain: float
    effective_weight: float
    reason: str
    suppression_notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class FuzzyReasoningState:
    conversation_text: str
    turn_index: int = 1
    matched_symptoms: list[SymptomBelief] = field(default_factory=list)
    feature_beliefs: dict[str, FeatureBelief] = field(default_factory=dict)
    asked_features: list[str] = field(default_factory=list)
    risk_distribution: dict[RiskLevel, float] = field(default_factory=lambda: dict(DEFAULT_DISTRIBUTION))
    candidate_features: list[CandidateFeatureScore] = field(default_factory=list)
    selected_feature: str | None = None
    selected_question: str | None = None
    risk_label: RiskLevel = "routine"
    should_continue_asking: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "conversation_text": self.conversation_text,
            "turn_index": self.turn_index,
            "matched_symptoms": [asdict(item) for item in self.matched_symptoms],
            "feature_beliefs": {key: value.to_dict() for key, value in self.feature_beliefs.items()},
            "asked_features": list(self.asked_features),
            "risk_distribution": self.risk_distribution,
            "candidate_features": [item.to_dict() for item in self.candidate_features],
            "selected_feature": self.selected_feature,
            "selected_question": self.selected_question,
            "risk_label": self.risk_label,
            "should_continue_asking": self.should_continue_asking,
        }


@dataclass(frozen=True, slots=True)
class MatchedFuzzySymptom:
    symptom_id: str
    matched_alias: str
    base_distribution: dict[RiskLevel, float]


@dataclass(frozen=True, slots=True)
class FuzzyTriageAssessment:
    matched_symptoms: tuple[MatchedFuzzySymptom, ...]
    risk_distribution: dict[RiskLevel, float]
    candidate_questions: tuple[dict[str, object], ...]
    best_question: str | None
    best_information_gain: float
    observed_features: dict[str, str]
    feature_beliefs: dict[str, dict[str, object]]
    selected_feature: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "matched_symptoms": [asdict(item) for item in self.matched_symptoms],
            "risk_distribution": self.risk_distribution,
            "candidate_questions": list(self.candidate_questions),
            "best_question": self.best_question,
            "best_information_gain": self.best_information_gain,
            "observed_features": self.observed_features,
            "feature_beliefs": self.feature_beliefs,
            "selected_feature": self.selected_feature,
        }


def assess_fuzzy_triage(case: PatientCase) -> FuzzyTriageAssessment:
    """Compatibility wrapper used by the current graph and tests."""

    state = fuzzy_reason(understand_input(case.combined_text))
    matched = tuple(
        MatchedFuzzySymptom(
            symptom_id=item.symptom_id,
            matched_alias=item.matched_text,
            base_distribution=item.base_risk_vector,
        )
        for item in state.matched_symptoms
    )
    candidates = tuple(
        {
            "feature": item.feature_id,
            "question": item.question,
            "information_gain": item.information_gain,
            "effective_weight": item.effective_weight,
            "source": "fuzzy_symptom_dictionary",
            "reason": item.reason,
            "suppression_notes": list(item.suppression_notes),
        }
        for item in state.candidate_features
    )
    observed = {
        key: _confidence_label(value.confidence)
        for key, value in state.feature_beliefs.items()
        if abs(value.confidence) > 0
    }
    best_ig = state.candidate_features[0].information_gain if state.candidate_features else 0.0
    return FuzzyTriageAssessment(
        matched_symptoms=matched,
        risk_distribution=state.risk_distribution,
        candidate_questions=candidates,
        best_question=state.selected_question,
        best_information_gain=round(best_ig, 3),
        observed_features=observed,
        feature_beliefs={key: value.to_dict() for key, value in state.feature_beliefs.items()},
        selected_feature=state.selected_feature,
    )


def understand_input(
    conversation_text: str,
    previous_state: FuzzyReasoningState | None = None,
    user_message: str | None = None,
    turn_index: int | None = None,
) -> FuzzyReasoningState:
    dictionary = load_fuzzy_dictionary()
    current_message = user_message or conversation_text
    index = turn_index if turn_index is not None else ((previous_state.turn_index + 1) if previous_state else 1)
    matched_symptoms = _match_symptom_beliefs(conversation_text, dictionary)
    feature_beliefs = {
        key: FeatureBelief(
            feature_id=value.feature_id,
            confidence=value.confidence,
            evidence=list(value.evidence),
            last_updated_turn=value.last_updated_turn,
        )
        for key, value in (previous_state.feature_beliefs.items() if previous_state else [])
    }
    asked_features = list(previous_state.asked_features) if previous_state else []

    if previous_state and previous_state.selected_feature:
        parsed = _parse_answer_for_feature(current_message, dictionary.features.get(previous_state.selected_feature), allow_general=True)
        if parsed is not None:
            _merge_feature_belief(feature_beliefs, previous_state.selected_feature, parsed, current_message, index, direct_answer=True)
            if previous_state.selected_feature not in asked_features:
                asked_features.append(previous_state.selected_feature)

    candidate_feature_ids = _candidate_feature_ids(matched_symptoms, dictionary)
    for feature_id in candidate_feature_ids:
        feature = dictionary.features.get(feature_id)
        if feature is None:
            continue
        parsed = _parse_answer_for_feature(current_message, feature, allow_general=False)
        if parsed is not None:
            _merge_feature_belief(feature_beliefs, feature_id, parsed, current_message, index, direct_answer=False)
    _apply_symptom_severity_boosts(feature_beliefs, matched_symptoms, dictionary, current_message, index)

    return FuzzyReasoningState(
        conversation_text=conversation_text,
        turn_index=index,
        matched_symptoms=matched_symptoms,
        feature_beliefs=feature_beliefs,
        asked_features=asked_features,
    )


def fuzzy_reason(state: FuzzyReasoningState) -> FuzzyReasoningState:
    dictionary = load_fuzzy_dictionary()
    base_distribution = _base_distribution(state.matched_symptoms)
    risk_distribution = _apply_feature_beliefs(base_distribution, state.feature_beliefs, dictionary)
    candidate_scores = _score_candidate_features(state, risk_distribution, dictionary)
    selected = candidate_scores[0] if candidate_scores else None
    risk_label = _risk_label_from_distribution(risk_distribution)
    should_continue = selected is not None and selected.information_gain >= 0.035 and risk_distribution.get("emergency", 0.0) < 0.55

    state.risk_distribution = risk_distribution
    state.candidate_features = candidate_scores
    state.selected_feature = selected.feature_id if selected else None
    state.selected_question = selected.question if selected else None
    state.risk_label = risk_label
    state.should_continue_asking = should_continue
    return state


def compose_followup_response(state: FuzzyReasoningState, risk_level: RiskLevel | None = None) -> TriageResult:
    return TriageResult(
        risk_level=risk_level or state.risk_label,
        follow_up_questions=[state.selected_question] if state.should_continue_asking and state.selected_question else [],
        follow_up_analysis=[
            {
                "question": state.selected_question,
                "information_gain": state.candidate_features[0].information_gain,
                "source": "fuzzy_symptom_dictionary",
                "reason": state.candidate_features[0].reason,
                "feature_id": state.selected_feature,
                "suppression_notes": list(state.candidate_features[0].suppression_notes),
            }
        ]
        if state.should_continue_asking and state.selected_question and state.candidate_features
        else [],
        risk_distribution=state.risk_distribution,
        fuzzy_triage=state.to_dict(),
        awaiting_user=state.should_continue_asking,
    )


def match_fuzzy_symptoms(text: str) -> list[MatchedFuzzySymptom]:
    dictionary = load_fuzzy_dictionary()
    return [
        MatchedFuzzySymptom(item.symptom_id, item.matched_text, item.base_risk_vector)
        for item in _match_symptom_beliefs(text, dictionary)
    ]


@lru_cache(maxsize=4)
def load_fuzzy_dictionary(path: str | None = None) -> FuzzyDictionary:
    dictionary_path = Path(path) if path else _default_fuzzy_dictionary_path()
    if not dictionary_path.exists():
        return FuzzyDictionary(symptoms={}, features={}, relations=())
    raw = json.loads(dictionary_path.read_text(encoding="utf-8"))
    symptoms_raw = raw.get("symptoms", raw)
    features_raw = raw.get("features", {})
    relations_raw = raw.get("relations", [])
    symptoms = {
        str(symptom_id): SymptomNode(
            symptom_id=str(symptom_id),
            aliases=tuple(sorted({str(alias) for alias in value.get("aliases", []) if str(alias).strip()}, key=len, reverse=True)),
            base_risk_vector=_normalize_distribution(value.get("base_risk_vector") or value.get("base_distribution") or {}),
            diagnostic_weight=float(value.get("diagnostic_weight", 0.5)),
            candidate_features=tuple(str(item) for item in value.get("candidate_features", [])),
            severity_modifier=_severity_modifier(value.get("severity_modifier", {})),
        )
        for symptom_id, value in symptoms_raw.items()
        if isinstance(value, dict)
    }
    features = {
        str(feature_id): FeatureNode(
            feature_id=str(feature_id),
            terms=tuple(str(term) for term in value.get("terms", value.get("related_terms", []))),
            risk_effect=_risk_effect(value.get("risk_effect", {})),
            diagnostic_weight=float(value.get("diagnostic_weight", 0.5)),
            prior_positive=float(value.get("prior_positive", value.get("prior_yes", 0.2))),
            question_intent=str(value.get("question_intent", "")),
            question_slots=tuple(str(slot) for slot in value.get("question_slots", [])),
            answer_patterns={
                key: tuple(str(item) for item in values)
                for key, values in value.get("answer_patterns", {}).items()
                if isinstance(values, list)
            },
        )
        for feature_id, value in features_raw.items()
        if isinstance(value, dict)
    }
    relations = tuple(
        FeatureRelation(
            source=str(item.get("source", "")),
            target=str(item.get("target", "")),
            relation_type=str(item.get("type", "similar")),
            suppression=float(item.get("suppression", 0.0)),
            boost=float(item.get("boost", 0.0)),
        )
        for item in relations_raw
        if isinstance(item, dict)
    )
    _validate_dictionary(symptoms, features)
    return FuzzyDictionary(symptoms=symptoms, features=features, relations=relations)


def _match_symptom_beliefs(text: str, dictionary: FuzzyDictionary) -> list[SymptomBelief]:
    if not text.strip():
        return []
    lowered = text.lower()
    beliefs: list[SymptomBelief] = []
    for symptom in dictionary.symptoms.values():
        alias = _first_matching_alias(text, lowered, symptom.aliases)
        if alias is None:
            continue
        confidence, severity_label = _symptom_confidence(text, alias, symptom.severity_modifier)
        beliefs.append(
            SymptomBelief(
                symptom_id=symptom.symptom_id,
                matched_text=alias,
                confidence=confidence,
                diagnostic_weight=symptom.diagnostic_weight,
                base_risk_vector=symptom.base_risk_vector,
                severity_label=severity_label,
            )
        )
    return beliefs


def _candidate_feature_ids(symptoms: list[SymptomBelief], dictionary: FuzzyDictionary) -> list[str]:
    ids: list[str] = []
    for belief in symptoms:
        symptom = dictionary.symptoms.get(belief.symptom_id)
        if symptom is None:
            continue
        ids.extend(symptom.candidate_features)
    return _dedupe(ids)


def _parse_answer_for_feature(text: str, feature: FeatureNode | None, allow_general: bool = False) -> float | None:
    if feature is None or not text.strip():
        return None
    matched_indices = [(term, index) for term in feature.terms if (index := _find_term(text, term)) >= 0]
    if matched_indices:
        _term, index = min(matched_indices, key=lambda item: item[1])
        if _is_negated_match(text, index):
            return -0.8
        return 0.2 if _has_weak_modifier(text, index) else 0.8
    pattern_score = _pattern_confidence(text, feature.answer_patterns) if allow_general else _specific_pattern_confidence(text, feature.answer_patterns)
    if pattern_score is not None and (allow_general or _contains_specific_answer_pattern(text, feature.answer_patterns)):
        return pattern_score
    return None


def _pattern_confidence(text: str, patterns: dict[str, tuple[str, ...]]) -> float | None:
    groups = [
        ("strong_negative", -0.8),
        ("weak_negative", -0.2),
        ("strong_positive", 0.8),
        ("weak_positive", 0.2),
    ]
    for group, score in groups:
        for pattern in patterns.get(group, ()):
            if _find_term(text, pattern) >= 0:
                return score
    if any(term in text.lower() for term in ["unknown", "not sure", "unsure", "not noticed"]):
        return 0.0
    return None


def _contains_specific_answer_pattern(text: str, patterns: dict[str, tuple[str, ...]]) -> bool:
    generic = {"yes", "no", "none", "denies", "obvious", "not obvious", "not sure", "occasionally", "slightly"}
    for values in patterns.values():
        for pattern in values:
            if pattern in generic:
                continue
            if _find_term(text, pattern) >= 0:
                return True
    return False


def _specific_pattern_confidence(text: str, patterns: dict[str, tuple[str, ...]]) -> float | None:
    generic = {"yes", "no", "none", "denies", "obvious", "not obvious", "not sure", "occasionally", "slightly"}
    groups = [
        ("strong_negative", -0.8),
        ("weak_negative", -0.2),
        ("strong_positive", 0.8),
        ("weak_positive", 0.2),
    ]
    for group, score in groups:
        for pattern in patterns.get(group, ()):
            if pattern in generic:
                continue
            if _find_term(text, pattern) >= 0:
                return score
    return None


def _contains_general_answer(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in ["yes", "no", "none", "not obvious", "not sure", "slightly", "obvious", "denies"])


def _merge_feature_belief(
    beliefs: dict[str, FeatureBelief],
    feature_id: str,
    parsed_confidence: float,
    evidence: str,
    turn_index: int,
    direct_answer: bool,
) -> None:
    belief = beliefs.get(feature_id) or FeatureBelief(feature_id=feature_id)
    memory_decay = 0.35 if direct_answer else 0.75
    merged = belief.confidence * memory_decay + parsed_confidence
    belief.confidence = _clamp(merged)
    if evidence and evidence not in belief.evidence:
        belief.evidence.append(evidence)
    belief.last_updated_turn = turn_index
    beliefs[feature_id] = belief


def _apply_symptom_severity_boosts(
    beliefs: dict[str, FeatureBelief],
    symptoms: list[SymptomBelief],
    dictionary: FuzzyDictionary,
    evidence: str,
    turn_index: int,
) -> None:
    for symptom_belief in symptoms:
        if symptom_belief.severity_label != "strong":
            continue
        symptom = dictionary.symptoms.get(symptom_belief.symptom_id)
        if symptom is None:
            continue
        for feature_id, boost in symptom.severity_modifier.feature_boosts.items():
            if feature_id not in symptom.candidate_features or feature_id not in dictionary.features:
                continue
            _merge_feature_belief(
                beliefs,
                feature_id,
                _clamp(float(boost), -0.6, 0.6),
                f"severity:{evidence}",
                turn_index,
                direct_answer=False,
            )


def _base_distribution(symptoms: list[SymptomBelief]) -> dict[RiskLevel, float]:
    if not symptoms:
        return dict(DEFAULT_DISTRIBUTION)
    scores = {level: 0.0 for level in RISK_LEVELS}
    total_weight = 0.0
    for symptom in symptoms:
        weight = abs(symptom.confidence) * symptom.diagnostic_weight
        total_weight += weight
        for level in RISK_LEVELS:
            scores[level] += weight * symptom.base_risk_vector.get(level, 0.0)
    if total_weight <= 0:
        return dict(DEFAULT_DISTRIBUTION)
    return _normalize_distribution({level: value / total_weight for level, value in scores.items()})


def _apply_feature_beliefs(
    base_distribution: dict[RiskLevel, float],
    beliefs: dict[str, FeatureBelief],
    dictionary: FuzzyDictionary,
) -> dict[RiskLevel, float]:
    logits = {level: math.log(max(base_distribution.get(level, 0.001), 0.001)) for level in RISK_LEVELS}
    for feature_id, belief in beliefs.items():
        feature = dictionary.features.get(feature_id)
        if feature is None or abs(belief.confidence) < 0.01:
            continue
        for level in RISK_LEVELS:
            logits[level] += belief.confidence * feature.diagnostic_weight * feature.risk_effect.get(level, 0.0)
    return _softmax(logits)


def _score_candidate_features(
    state: FuzzyReasoningState,
    current_distribution: dict[RiskLevel, float],
    dictionary: FuzzyDictionary,
) -> list[CandidateFeatureScore]:
    candidates: list[CandidateFeatureScore] = []
    for feature_id in _candidate_feature_ids(state.matched_symptoms, dictionary):
        belief = state.feature_beliefs.get(feature_id)
        if belief is not None and abs(belief.confidence) >= 0.65:
            continue
        feature = dictionary.features.get(feature_id)
        if feature is None:
            continue
        effective_weight, notes = _effective_feature_weight(feature_id, feature, state.feature_beliefs, dictionary)
        if effective_weight <= 0.05:
            continue
        information_gain = _information_gain_for_feature(current_distribution, feature)
        score = information_gain * effective_weight
        question = generate_question(feature)
        candidates.append(
            CandidateFeatureScore(
                feature_id=feature_id,
                question=question,
                information_gain=round(score, 3),
                effective_weight=round(effective_weight, 3),
                reason=f"{feature.question_intent or 'Confirm key features'}; ranked by expected risk-distribution entropy reduction and feature weight",
                suppression_notes=tuple(notes),
            )
        )
    return sorted(candidates, key=lambda item: round(item.information_gain, 2), reverse=True)


def _effective_feature_weight(
    feature_id: str,
    feature: FeatureNode,
    beliefs: dict[str, FeatureBelief],
    dictionary: FuzzyDictionary,
) -> tuple[float, list[str]]:
    weight = feature.diagnostic_weight
    notes: list[str] = []
    for relation in dictionary.relations:
        if relation.target != feature_id or relation.relation_type != "similar":
            continue
        source_belief = beliefs.get(relation.source)
        if source_belief is None or abs(source_belief.confidence) < 0.01:
            continue
        factor = max(0.0, 1 - relation.suppression * abs(source_belief.confidence))
        weight *= factor
        notes.append(f"{relation.source} already answered; suppress {feature_id} x{factor:.2f}")
    return weight, notes


def _information_gain_for_feature(current_distribution: dict[RiskLevel, float], feature: FeatureNode) -> float:
    prior = min(max(feature.prior_positive, 0.01), 0.99)
    positive = _distribution_after_feature(current_distribution, feature, 0.8)
    weak_positive = _distribution_after_feature(current_distribution, feature, 0.2)
    negative = _distribution_after_feature(current_distribution, feature, -0.8)
    expected_entropy = (
        prior * 0.75 * _entropy(positive)
        + prior * 0.25 * _entropy(weak_positive)
        + (1 - prior) * _entropy(negative)
    )
    return max(0.0, _entropy(current_distribution) - expected_entropy)


def _distribution_after_feature(distribution: dict[RiskLevel, float], feature: FeatureNode, confidence: float) -> dict[RiskLevel, float]:
    logits = {level: math.log(max(distribution.get(level, 0.001), 0.001)) for level in RISK_LEVELS}
    for level in RISK_LEVELS:
        logits[level] += confidence * feature.diagnostic_weight * feature.risk_effect.get(level, 0.0)
    return _softmax(logits)


def generate_question(feature: FeatureNode) -> str:
    slots = list(feature.question_slots[:4])
    if not slots:
        return feature.question_intent or f"Do you have symptoms related to {feature.feature_id}?"
    if len(slots) == 1:
        return _phrase_question(slots[0])
    return _phrase_question(f"{', '.join(slots[:-1])}, or {slots[-1]}")


def _phrase_question(phrase: str) -> str:
    phrase = phrase.strip()
    if not phrase:
        return "Do you have any related symptoms?"
    if phrase.startswith(("unable to ", "able to ")):
        return f"Are you {phrase}?"
    if phrase.startswith(("clearly ", "very ", "much ")):
        return f"Is there {phrase}?"
    return f"Do you have {phrase}?"


def _risk_label_from_distribution(distribution: dict[RiskLevel, float]) -> RiskLevel:
    return max(RISK_LEVELS, key=lambda level: distribution.get(level, 0.0))


def _confidence_label(value: float) -> str:
    if value >= 0.65:
        return "yes"
    if value > 0:
        return "weak_yes"
    if value <= -0.65:
        return "no"
    if value < 0:
        return "weak_no"
    return "unknown"


def _symptom_confidence(text: str, alias: str, modifier: SeverityModifier) -> tuple[float, str]:
    if _has_severity_term(text, alias, modifier.weak_terms):
        return _clamp(modifier.weak_confidence), "weak"
    if _has_severity_term(text, alias, modifier.strong_terms):
        return _clamp(modifier.strong_confidence), "strong"
    return 0.8, "default"


def _has_severity_term(text: str, alias: str, terms: tuple[str, ...]) -> bool:
    if not terms:
        return False
    alias_index = _find_term(text, alias)
    for term in terms:
        index = _find_term(text, term)
        if index < 0:
            continue
        if term.lower() in {"not severe", "not too severe"}:
            return True
        if _is_negated_match(text, index):
            continue
        if alias_index < 0 or abs(index - alias_index) <= 18:
            return True
    return False


def _severity_modifier(raw: object) -> SeverityModifier:
    if not isinstance(raw, dict):
        return SeverityModifier()
    boosts = raw.get("feature_boosts", {})
    return SeverityModifier(
        weak_terms=tuple(str(item) for item in raw.get("weak_terms", [])),
        strong_terms=tuple(str(item) for item in raw.get("strong_terms", [])),
        weak_confidence=float(raw.get("weak_confidence", 0.45)),
        strong_confidence=float(raw.get("strong_confidence", 0.95)),
        feature_boosts={str(key): float(value) for key, value in boosts.items()} if isinstance(boosts, dict) else {},
    )


def _risk_effect(raw: dict[str, float]) -> dict[RiskLevel, float]:
    return {level: float(raw.get(level, 0.0)) for level in RISK_LEVELS}


def _normalize_distribution(raw: dict[str, float]) -> dict[RiskLevel, float]:
    distribution = {level: max(float(raw.get(level, 0.0)), 0.0) for level in RISK_LEVELS}
    total = sum(distribution.values())
    if total <= 0:
        return dict(DEFAULT_DISTRIBUTION)
    return {level: round(value / total, 4) for level, value in distribution.items()}


def _softmax(logits: dict[RiskLevel, float]) -> dict[RiskLevel, float]:
    max_value = max(logits.values())
    exp_values = {level: math.exp(value - max_value) for level, value in logits.items()}
    total = sum(exp_values.values()) or 1.0
    return {level: round(value / total, 4) for level, value in exp_values.items()}


def _entropy(distribution: dict[RiskLevel, float]) -> float:
    return -sum(value * math.log2(value) for value in distribution.values() if value > 0)


def _first_matching_alias(text: str, lowered: str, aliases: tuple[str, ...]) -> str | None:
    for alias in aliases:
        index = _find_term(lowered if _looks_ascii(alias) else text, alias.lower() if _looks_ascii(alias) else alias)
        if index >= 0 and not _is_negated_match(text, index):
            return alias
    return None


def _find_term(text: str, term: str) -> int:
    if not term:
        return -1
    if _looks_ascii(term):
        match = re.search(rf"(?<![A-Za-z0-9]){re.escape(term.lower())}(?![A-Za-z0-9])", text.lower())
        return -1 if match is None else match.start()
    return text.find(term)


def _is_negated_match(text: str, start: int) -> bool:
    window = text[max(0, start - 96) : start]
    return bool(EN_NEGATION_RE.search(window))


def _has_weak_modifier(text: str, start: int) -> bool:
    window = text[max(0, start - 8) : start + 12]
    lowered = window.lower()
    return any(term in lowered for term in ["slightly", "a little", "mild", "occasionally", "not very obvious", "seems"])


def _looks_ascii(value: str) -> bool:
    return bool(value) and all(ord(char) < 128 for char in value)


def _clamp(value: float, lower: float = -1.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _validate_dictionary(symptoms: dict[str, SymptomNode], features: dict[str, FeatureNode]) -> None:
    missing = sorted(
        feature_id
        for symptom in symptoms.values()
        for feature_id in symptom.candidate_features
        if feature_id not in features
    )
    if missing:
        raise ValueError(f"fuzzy symptom dictionary references missing features: {', '.join(missing[:8])}")


def _default_fuzzy_dictionary_path() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        for candidate in [
            parent / "data" / FUZZY_DICTIONARY_NAME,
            parent / "input" / FUZZY_DICTIONARY_NAME,
            parent / "kaggle" / "input" / FUZZY_DICTIONARY_NAME,
        ]:
            if candidate.exists():
                return candidate
    return current.parents[3] / "data" / FUZZY_DICTIONARY_NAME
