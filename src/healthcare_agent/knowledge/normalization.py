from __future__ import annotations

import re

from .keyword_dictionary import match_keyword_concepts
from .patient_expressions import expression_mapped_concepts, match_patient_expressions

EN_NEGATION_RE = re.compile(r"(?:^|\b)(no|not|without|denies?|denied|negative for)\b[^.;!?]{0,96}$", re.IGNORECASE)

CLINICAL_SYNONYMS: list[tuple[str, tuple[str, ...]]] = [
    ("chest pain", ("chest discomfort", "chest pressure", "tight chest")),
    ("shortness of breath", ("breathless", "difficulty breathing", "can't breathe", "cannot breathe")),
    ("sweating", ("sweats", "cold sweat", "diaphoresis")),
    ("radiating pain", ("left arm pain", "jaw pain", "pain radiating to the back")),
    ("fever", ("temperature", "febrile")),
    ("high fever", ("fever over 39", "fever above 39", "temperature 39")),
    ("cough", ("coughing",)),
    ("sore throat", ("throat pain",)),
    ("runny nose", ("nasal discharge", "stuffy nose", "congestion")),
    ("abdominal pain", ("stomach pain", "belly pain", "abdominal discomfort")),
    ("vomit", ("vomiting", "throwing up", "nausea and vomiting")),
    ("diarrhea", ("loose stools", "watery stools")),
    ("blood in stool", ("bloody stool", "black stool", "black tarry stool")),
    ("vomiting blood", ("throwing up blood",)),
    ("dehydrated", ("dehydration", "very little urine", "no urine")),
    ("right lower abdomen", ("right lower abdominal pain", "right lower quadrant")),
    ("dizziness", ("dizzy", "lightheaded", "vertigo")),
    ("faint", ("fainting", "passed out", "syncope")),
    ("slurred speech", ("trouble speaking", "speech difficulty")),
    ("weakness on one side", ("one-sided weakness", "unilateral weakness")),
    ("sudden confusion", ("confusion", "altered mental status")),
    ("blurred vision", ("vision changes", "can't see clearly")),
    ("wheezing", ("wheeze",)),
    ("insomnia", ("can't sleep", "trouble sleeping", "difficulty falling asleep")),
    ("fatigue", ("tired", "weakness", "low energy")),
    ("asthma", ("reactive airway disease",)),
    ("hypertension", ("high blood pressure",)),
    ("diabetes", ("diabetic",)),
    ("heart disease", ("coronary disease", "cardiac disease")),
    ("pregnant", ("pregnancy",)),
    ("severe bleeding", ("heavy bleeding", "uncontrolled bleeding")),
    ("anaphylaxis", ("severe allergic reaction",)),
    ("swelling of lips", ("lip swelling",)),
    ("throat closing", ("throat tightness", "throat swelling")),
]

SEVERITY_SYNONYMS = {
    "mild": ("slight", "minor", "not severe"),
    "moderate": ("medium", "tolerable"),
    "severe": ("very painful", "intense", "unbearable", "can't tolerate"),
}


def normalize_clinical_text(text: str) -> str:
    """Append canonical English clinical terms for rule and retrieval matching."""

    lowered = text.lower()
    canonical: list[str] = []
    for term, aliases in CLINICAL_SYNONYMS:
        if _clinical_term_present(text, lowered, term, aliases):
            canonical.append(term)

    for severity, aliases in SEVERITY_SYNONYMS.items():
        severity_match = re.search(rf"(?<![A-Za-z0-9]){re.escape(severity)}(?![A-Za-z0-9])", lowered)
        severity_present = bool(severity_match and not _is_negated_match(text, severity_match.start()))
        alias_present = any(
            (index := text.lower().find(alias.lower())) >= 0 and not _is_negated_match(text, index)
            for alias in aliases
        )
        if severity_present or alias_present:
            canonical.append(severity)

    canonical.extend(_temperature_terms(text))
    canonical.extend(expression_mapped_concepts(match_patient_expressions(text)))
    canonical.extend(concept.canonical for concept in match_keyword_concepts(text))
    if not canonical:
        return text
    return " ".join([text, *_dedupe(canonical)])


def has_clinical_signal(text: str) -> bool:
    normalized = normalize_clinical_text(text).lower()
    return any(term in normalized for term, _aliases in CLINICAL_SYNONYMS)


def _temperature_terms(text: str) -> list[str]:
    terms: list[str] = []
    if re.search(r"(?:39|40|41)(?:\.\d)?\s*(?:c\b|celsius|°c)", text, re.IGNORECASE):
        terms.extend(["fever", "high fever"])
    return terms


def _clinical_term_present(text: str, lowered: str, term: str, aliases: tuple[str, ...]) -> bool:
    term_match = re.search(rf"(?<![A-Za-z0-9]){re.escape(term.lower())}(?![A-Za-z0-9])", lowered)
    if term_match and not _is_negated_match(text, term_match.start()):
        return True
    for alias in aliases:
        index = text.find(alias)
        if index >= 0 and not _is_negated_match(text, index):
            return True
    return False


def _is_negated_match(text: str, start: int) -> bool:
    window = text[max(0, start - 96) : start]
    return bool(EN_NEGATION_RE.search(window))


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        key = value.lower()
        if key not in seen:
            seen.add(key)
            out.append(value)
    return out
