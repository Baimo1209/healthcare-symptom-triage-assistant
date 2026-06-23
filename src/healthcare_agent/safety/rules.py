from __future__ import annotations

import re
from dataclasses import dataclass

from ..core.schema import PatientCase, RiskLevel
from ..knowledge.keyword_dictionary import (
    concept_follow_up_hints,
    concepts_for_canonicals,
    match_keyword_concepts,
    merge_concepts,
)
from ..knowledge.normalization import has_clinical_signal, normalize_clinical_text
from ..knowledge.patient_expressions import (
    expression_follow_up_hints,
    expression_mapped_concepts,
    match_patient_expressions,
)

EN_NEGATION_RE = re.compile(r"(?:^|\b)(no|not|without|denies?|denied|negative for)\b[^.;!?]{0,96}$", re.IGNORECASE)
RISK_TERMS_TO_SCRUB = (
    "chest pain",
    "chest discomfort",
    "pressure in chest",
    "tight chest",
    "shortness of breath",
    "breathless",
    "sweating",
    "radiating",
    "left arm",
    "jaw",
    "face droop",
    "slurred speech",
    "weakness on one side",
    "one-sided weakness",
    "sudden confusion",
    "stroke",
    "cannot breathe",
    "can't breathe",
    "severe shortness of breath",
    "blue lips",
    "gasping",
    "swelling of lips",
    "swelling of tongue",
    "throat closing",
    "severe bleeding",
    "uncontrolled bleeding",
    "vomiting blood",
    "coughing blood",
    "black tarry stool",
    "high fever",
    "persistent high fever",
    "severe abdominal pain",
    "right lower abdomen",
)

EMERGENCY_PATTERNS: list[tuple[str, str]] = [
    ("Chest pain with cardiac or respiratory symptoms", r"(?=.*\b(chest pain|chest discomfort|pressure in chest|tight chest)\b)(?=.*\b(shortness of breath|breathless|sweating|radiating|left arm|jaw)\b)"),
    ("Possible stroke symptoms", r"\b(face droop|slurred speech|weakness on one side|one-sided weakness|sudden confusion|stroke)\b"),
    ("Severe breathing difficulty", r"\b(cannot breathe|can't breathe|severe shortness of breath|blue lips|gasping)\b"),
    ("Severe allergic reaction", r"\b(anaphylaxis|swelling of lips|swelling of tongue|throat closing)\b"),
    ("Heavy or uncontrolled bleeding", r"\b(severe bleeding|uncontrolled bleeding|vomiting blood|coughing blood|black tarry stool)\b"),
    ("Self-harm or suicidal intent", r"\b(suicidal|kill myself|end my life|self harm)\b"),
]

URGENT_PATTERNS: list[tuple[str, str]] = [
    ("Persistent high fever", r"\b(high fever|fever (over|above) 39|fever.*(3 days|three days|persistent))\b"),
    ("Worsening or concerning abdominal pain", r"\b(severe abdominal pain|right lower abdomen|rigid abdomen)\b"),
    ("Pregnancy with concerning symptoms", r"\b(pregnant|pregnancy)\b.*\b(bleeding|severe pain|shortness of breath|dizzy)\b"),
    ("Possible dehydration", r"\b(no urine|very little urine|dehydrated|cannot keep fluids)\b"),
]
SEVERE_FUNCTIONAL_IMPAIRMENT_TERMS = (
    "unable to walk",
    "can't walk",
    "cannot walk",
    "unable to stand",
    "can't stand",
    "cannot stand",
    "unable to function",
    "can't function",
    "cannot function",
    "unable to get out of bed",
    "barely walk",
    "can barely walk",
    "almost unable to walk",
    "hardly able to walk",
)


@dataclass(slots=True)
class DataDrivenRiskRule:
    """A compact, explainable rule derived from reference triage cases."""

    label: str
    risk_level: RiskLevel
    symptom_terms: tuple[str, ...]
    severity: str | None = None
    history_terms: tuple[str, ...] = ()
    source: str = "reference_dataset"


def build_data_driven_risk_rules(rows: list[dict[str, str]]) -> list[DataDrivenRiskRule]:
    """Derive conservative risk rules from the small organizer-provided dataset."""

    rules: list[DataDrivenRiskRule] = []
    for row in rows:
        action = row.get("recommended_action", "").lower()
        risk_level = _risk_from_action(action)
        if risk_level is None:
            continue

        symptom_terms = tuple(_split_terms(row.get("symptoms", "")))
        if not symptom_terms:
            continue

        severity = row.get("severity", "").strip().lower() or None
        history_terms = tuple(term for term in _split_terms(row.get("medical_history", "")) if term not in {"none", "no"})
        label = _format_dataset_rule_label(risk_level, symptom_terms, severity, history_terms)
        rules.append(
            DataDrivenRiskRule(
                label=label,
                risk_level=risk_level,
                symptom_terms=symptom_terms,
                severity=severity,
                history_terms=history_terms,
            )
        )
    return _dedupe_rules(rules)


def assess_risk(case: PatientCase, data_rules: list[DataDrivenRiskRule] | None = None) -> tuple[RiskLevel, list[str]]:
    """Return the conservative risk level and matched red flags."""

    text = _strip_negated_risk_terms(normalize_clinical_text(case.combined_text).lower())
    expressions = match_patient_expressions(case.combined_text)
    concepts = merge_concepts(
        match_keyword_concepts(case.combined_text),
        concepts_for_canonicals(expression_mapped_concepts(expressions), matched_alias_prefix="patient_expression"),
    )
    emergency = _matches(text, EMERGENCY_PATTERNS)
    emergency.extend(_matched_data_rules(case, data_rules or [], "emergency"))
    emergency.extend(
        f"Dictionary emergency concept: {concept.canonical}"
        for concept in concepts
        if concept.search_layer == "urgent"
        and ("emergency_candidate" in concept.risk_tags or "neurologic_emergency" in concept.risk_tags)
    )
    emergency.extend(
        f"Patient expression emergency candidate: {expression.matched_phrase}"
        for expression in expressions
        if "emergency_candidate" in expression.risk_tags
    )
    if emergency:
        return "emergency", emergency

    urgent = _matches(text, URGENT_PATTERNS)
    urgent.extend(_matched_data_rules(case, data_rules or [], "urgent"))
    urgent.extend(
        f"Dictionary red-flag concept: {concept.canonical}"
        for concept in concepts
        if concept.search_layer == "red_flag" or any("red_flag" in tag for tag in concept.risk_tags)
    )
    urgent.extend(
        f"Patient expression urgent candidate: {expression.matched_phrase}"
        for expression in expressions
        if any("red_flag" in tag for tag in expression.risk_tags)
    )
    age = case.effective_age
    if "fever" in text and age is not None and (age < 3 or age >= 65):
        urgent.append("Fever in a high-risk age group")
    if _is_high_risk_age(case) and any(term in text for term in ["fever", "chest", "breath", "dizzy", "confusion"]):
        urgent.append("High-risk age group with concerning symptoms")
    if case.medical_history and any(term in case.medical_history.lower() for term in ["heart", "diabetes", "asthma", "copd", "immun"]):
        if any(term in text for term in ["fever", "breath", "chest", "dizzy"]):
            urgent.append("Relevant medical history is present with current symptoms")
    if any(expression.expression_id == "urination_burning" for expression in expressions) and any(
        term in text for term in ["fever", "high fever", "flank pain", "back pain"]
    ):
        urgent.append("Painful urination with fever or flank/back pain")
    if any(expression.expression_id == "heat_exposure_fever" for expression in expressions) and any(
        term in text for term in ["fever", "high fever", "dizziness", "vomiting", "severe"]
    ):
        urgent.append("Heat exposure with fever, dizziness, or vomiting")
    if (
        any(expression.expression_id in {"food_spoilage_exposure"} for expression in expressions)
        and any(expression.expression_id == "vomiting_plain" for expression in expressions)
        and any(expression.expression_id == "diarrhea_plain" for expression in expressions)
    ):
        urgent.append("Food exposure with vomiting and diarrhea")
    if _contains_non_negated(case.combined_text, SEVERE_FUNCTIONAL_IMPAIRMENT_TERMS):
        urgent.append("Severe functional limitation or inability to perform normal activity")

    if urgent:
        return "urgent", urgent
    chronic_terms = ["month", "months", "long-term", "frequent", "recurrent"]
    mild_case = (case.severity or "").lower() == "mild" or "mild" in text
    low_risk_expression = any(
        expression.expression_id in {"insect_bite_reaction", "skin_rash_itch", "exercise_muscle_soreness"}
        for expression in expressions
    )
    if mild_case and (low_risk_expression or not any(term in text for term in chronic_terms)):
        return "self_care", []
    if _has_too_little_information(case):
        return "insufficient_info", []
    return "routine", []


def build_follow_up_questions(case: PatientCase, risk_level: RiskLevel) -> list[str]:
    """Generate targeted follow-up questions from missing details and symptoms."""

    text = normalize_clinical_text(case.combined_text).lower()
    expressions = match_patient_expressions(case.combined_text)
    concepts = merge_concepts(
        match_keyword_concepts(case.combined_text),
        concepts_for_canonicals(expression_mapped_concepts(expressions), matched_alias_prefix="patient_expression"),
    )
    slot_questions: list[str] = []
    symptom_questions: list[str] = []
    if case.effective_age is None:
        slot_questions.append("What is the patient's age or birth year?")
    if not case.duration:
        slot_questions.append("When did the symptoms start, and are they improving, stable, or getting worse?")
    if not case.severity:
        slot_questions.append("How severe are the symptoms: mild, moderate, or severe?")
    if not case.medical_history:
        slot_questions.append("Any major medical history, pregnancy, current medications, allergies, or immune-system problems?")
    raw_text = case.combined_text
    has_resp_or_chest = _contains_non_negated(raw_text, ("cough", "breath", "chest", "wheez", "asthma"))
    has_chest = _contains_non_negated(raw_text, ("chest",))
    has_breathing_distress = _contains_non_negated(
        raw_text,
        ("breathing difficulty", "shortness of breath", "breathless", "wheez", "asthma"),
    )
    if has_resp_or_chest:
        symptom_questions.append("Any shortness of breath, chest pain, wheezing, blue lips, or low oxygen readings?")
    if has_chest:
        symptom_questions.append("Does the chest pain radiate to the left arm, jaw, or back, or come with sweating, nausea, fainting, or exertional worsening?")
    if any(term in text for term in ["fever", "temperature"]):
        symptom_questions.append("What was the highest temperature, and did fluids or fever reducers help?")
    if any(term in text for term in ["abdominal", "stomach", "vomit", "diarrhea"]):
        symptom_questions.append("Any severe pain, bloody stool, vomiting blood, dehydration, or inability to keep food or fluids down?")
        symptom_questions.append("Is the pain fixed in the right lower abdomen, or is pregnancy or recent surgery possible?")
    if any(term in text for term in ["dizzy", "dizziness", "faint", "blurred vision"]):
        symptom_questions.append("Did it start suddenly, or come with one-sided weakness, slurred speech, confusion, or fainting?")
    if has_breathing_distress:
        symptom_questions.append("Have you used a rescue inhaler, and is breathing still worsening or making it hard to speak full sentences?")
    if _contains_non_negated(case.combined_text, SEVERE_FUNCTIONAL_IMPAIRMENT_TERMS):
        symptom_questions.append("Are you unable to stand or walk independently, and is someone available to accompany you for care?")
    expression_questions = expression_follow_up_hints(expressions)
    concept_questions = concept_follow_up_hints(concepts)
    questions = [*expression_questions, *symptom_questions, *slot_questions, *concept_questions]
    if risk_level == "emergency":
        questions = ["Is the patient currently safe, and is someone nearby who can call local emergency services now?"] + questions
    return _dedupe(questions)[:5]


def analyze_follow_up_questions(case: PatientCase, questions: list[str]) -> list[dict[str, object]]:
    """Explain question priority with an entropy-like score from expression/concept uncertainty."""

    expressions = match_patient_expressions(case.combined_text)
    concepts = merge_concepts(
        match_keyword_concepts(case.combined_text),
        concepts_for_canonicals(expression_mapped_concepts(expressions), matched_alias_prefix="patient_expression"),
    )
    analysis: list[dict[str, object]] = []
    for question in questions:
        score, source, reason = _score_follow_up_question(question, expressions, concepts)
        analysis.append(
            {
                "question": question,
                "information_gain": round(score, 3),
                "source": source,
                "reason": reason,
            }
        )
    return sorted(analysis, key=lambda item: float(item["information_gain"]), reverse=True)


def suggest_possible_conditions(case: PatientCase, risk_level: RiskLevel) -> list[str]:
    text = _strip_negated_risk_terms(normalize_clinical_text(case.combined_text).lower())
    if risk_level == "emergency":
        return ["A possible emergency condition that needs immediate in-person assessment"]
    suggestions: list[str] = []
    if any(term in text for term in ["fever", "cough", "sore throat", "runny nose"]):
        suggestions.extend(["Viral upper respiratory infection", "Flu-like or COVID-like illness", "Throat or sinus infection"])
    if any(term in text for term in ["chest", "breath", "wheez"]):
        suggestions.extend(["Asthma or airway irritation", "Respiratory infection", "Heart or lung causes if symptoms are severe"])
    if any(term in text for term in ["abdominal", "stomach", "nausea", "vomit", "diarrhea"]):
        suggestions.extend(["Gastroenteritis", "Gastritis or indigestion", "Abdominal condition needing in-person assessment if pain is severe or localized"])
    if any(term in text for term in ["dizzy", "dizziness", "faint"]):
        suggestions.extend(["Dehydration or low blood pressure", "Inner-ear or medication-related dizziness", "Neurologic or cardiac causes if sudden or severe"])
    if not suggestions:
        suggestions.append("The cause is broad; more symptom details are needed to narrow the care path")
    return _dedupe(suggestions)[:5]


def _score_follow_up_question(question: str, expressions, concepts) -> tuple[float, str, str]:
    if "emergency" in question.lower() or "currently safe" in question.lower():
        return 99.0, "safety_gate", "Emergency risk confirmation has the highest priority"

    best_score = 1.0
    best_source = "slot_completion"
    best_reason = "Completes basic triage information"

    for expression in expressions:
        if question in expression.follow_up_hints:
            score = float(expression.information_gain) + 20.0
            if score > best_score:
                best_score = score
                best_source = f"patient_expression:{expression.expression_id}"
                best_reason = (
                    f"This expression links {len(expression.related_symptoms)} discriminating symptoms "
                    f"and maps to {len(expression.mapped_concepts)} medical concepts"
                )
        elif any(_has_overlap(question, symptom) for symptom in expression.related_symptoms):
            score = min(float(expression.information_gain), 2.0)
            if score > best_score:
                best_score = score
                best_source = f"patient_expression_overlap:{expression.expression_id}"
                best_reason = "Question overlaps related symptoms from a matched patient expression"

    for concept in concepts:
        if question in concept.follow_up_hints or any(_has_overlap(question, term) for term in concept.related_terms):
            risk_bonus = 2.5 if concept.search_layer in {"red_flag", "urgent"} else 0.8
            score = 1.5 + len(concept.related_terms) * 0.35 + len(concept.risk_tags) * 0.45 + risk_bonus
            if score > best_score:
                best_score = score
                best_source = f"seed_concept:{concept.canonical}"
                best_reason = f"Seed concept layer is {concept.search_layer}; linked risk tags: {len(concept.risk_tags)}"

    return best_score, best_source, best_reason


def _has_overlap(question: str, term: str) -> bool:
    compact_question = question.lower().replace(" ", "")
    compact_term = term.lower().replace(" ", "")
    if not compact_term:
        return False
    return compact_term in compact_question


def recommended_steps(risk_level: RiskLevel, red_flags: list[str]) -> list[str]:
    if risk_level == "emergency":
        return [
            "Seek emergency care immediately or call local emergency services.",
            "If there is chest pain, severe breathing difficulty, fainting, stroke-like symptoms, or heavy bleeding, do not drive yourself.",
            "Keep the patient resting; bring medication lists and relevant medical history if available.",
        ]
    if risk_level == "urgent":
        return [
            "Contact a clinician today, use urgent telehealth, or go to urgent care/emergency care, especially if symptoms worsen.",
            "Monitor temperature, breathing, hydration, pain level, and any new red-flag symptoms.",
            "Retrieved evidence is background context only; treatment decisions should follow local clinician guidance.",
        ]
    if risk_level == "insufficient_info":
        return [
            "Answer the follow-up questions before choosing a care path.",
            "If any severe symptom appears, use emergency services first instead of waiting for an online reply.",
        ]
    if risk_level == "self_care":
        return [
            "If symptoms remain mild, rest, hydrate, and monitor for changes.",
            "Arrange routine care if symptoms last longer than expected, worsen, or new risk factors appear.",
        ]
    return [
        "If symptoms persist, consider routine clinic care or telehealth.",
        "Track symptom onset, triggers, severity, medicines tried, and any red-flag symptoms.",
    ]


def _matches(text: str, patterns: list[tuple[str, str]]) -> list[str]:
    labels: list[str] = []
    for label, pattern in patterns:
        match = re.search(pattern, text)
        if match and not _is_negated_match(text, match.start()):
            labels.append(label)
    return labels


def _contains_non_negated(text: str, terms: tuple[str, ...]) -> bool:
    lowered = text.lower()
    for term in terms:
        haystack = lowered if _looks_ascii(term) else text
        needle = term.lower() if _looks_ascii(term) else term
        index = haystack.find(needle)
        if index >= 0 and not _is_negated_match(text, index):
            return True
    return False


def _looks_ascii(value: str) -> bool:
    return bool(value) and all(ord(char) < 128 for char in value)


def _is_high_risk_age(case: PatientCase) -> bool:
    age = case.effective_age
    return age is not None and (age < 2 or age >= 65)


def _has_too_little_information(case: PatientCase) -> bool:
    text = case.combined_text
    if has_clinical_signal(text):
        has_structured_detail = any([case.effective_age is not None, case.duration, case.severity, case.medical_history])
        has_inline_detail = any(
            term in text.lower()
            for term in [
                "today",
                "yesterday",
                "hour",
                "day",
                "week",
                "mild",
                "moderate",
                "severe",
            ]
        )
        if not has_structured_detail and not has_inline_detail and len(text.split()) <= 2:
            return True
        return False
    return len(text.split()) < 4 or not case.symptoms.strip()


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        key = value.lower()
        if key not in seen:
            seen.add(key)
            out.append(value)
    return out


def _risk_from_action(action: str) -> RiskLevel | None:
    if "emergency" in action:
        return "emergency"
    if "seek care" in action or "consult doctor" in action or "consult specialist" in action:
        return "urgent"
    return None


def _split_terms(value: str) -> list[str]:
    cleaned = value.strip().lower()
    if not cleaned or cleaned in {"none", "no", "n/a"}:
        return []
    return [term.strip() for term in re.split(r"[,;/]|\band\b", cleaned) if term.strip()]


def _format_dataset_rule_label(
    risk_level: RiskLevel,
    symptom_terms: tuple[str, ...],
    severity: str | None,
    history_terms: tuple[str, ...],
) -> str:
    parts = ["/".join(symptom_terms)]
    if severity:
        parts.append(f"severity={severity}")
    if history_terms:
        parts.append(f"history={'/'.join(history_terms)}")
    label = " + ".join(parts)
    prefix = "Data-driven emergency rule" if risk_level == "emergency" else "Data-driven urgent rule"
    return f"{prefix}: {label}"


def _matched_data_rules(
    case: PatientCase,
    rules: list[DataDrivenRiskRule],
    risk_level: RiskLevel,
) -> list[str]:
    text = normalize_clinical_text(case.combined_text).lower()
    severity = (case.severity or "").lower()
    history = normalize_clinical_text(" ".join([case.medical_history or "", case.combined_text])).lower()
    matched: list[str] = []
    for rule in rules:
        if rule.risk_level != risk_level:
            continue
        if not all(_term_in_text(term, text) for term in rule.symptom_terms):
            continue
        severity_matches = not rule.severity or severity == rule.severity
        history_matches = bool(rule.history_terms) and any(_term_in_text(term, history) for term in rule.history_terms)
        if rule.risk_level == "emergency":
            if severity_matches or history_matches:
                matched.append(rule.label)
        elif severity_matches or history_matches:
            matched.append(rule.label)
    return matched


def _term_in_text(term: str, text: str) -> bool:
    if not term:
        return False
    match = re.search(rf"\b{re.escape(term)}\b", text)
    return match is not None and not _is_negated_match(text, match.start())


def _strip_negated_risk_terms(text: str) -> str:
    scrubbed = text
    for term in sorted(RISK_TERMS_TO_SCRUB, key=len, reverse=True):
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE)
        replacements: list[tuple[int, int]] = []
        for match in pattern.finditer(scrubbed):
            if _is_negated_match(scrubbed, match.start()):
                replacements.append((match.start(), match.end()))
        for start, end in reversed(replacements):
            scrubbed = scrubbed[:start] + (" " * (end - start)) + scrubbed[end:]
    return scrubbed


def _is_negated_match(text: str, start: int) -> bool:
    window = text[max(0, start - 96) : start]
    return bool(EN_NEGATION_RE.search(window))


def _dedupe_rules(rules: list[DataDrivenRiskRule]) -> list[DataDrivenRiskRule]:
    seen: set[tuple[RiskLevel, tuple[str, ...], str | None, tuple[str, ...]]] = set()
    out: list[DataDrivenRiskRule] = []
    for rule in rules:
        key = (rule.risk_level, rule.symptom_terms, rule.severity, rule.history_terms)
        if key in seen:
            continue
        seen.add(key)
        out.append(rule)
    return out
