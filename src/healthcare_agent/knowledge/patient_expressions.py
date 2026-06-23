from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


DEFAULT_PATIENT_EXPRESSION_DICTIONARY_NAME = "patient_expression_dictionary.json"
EN_NEGATION_RE = re.compile(r"(?:^|\b)(no|not|without|denies?|denied|negative for)\b[^.;!?]{0,96}$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class PatientExpressionEntry:
    expression_id: str
    patterns: tuple[str, ...]
    display_phrase: str
    body_region: str
    sensation_type: str
    input_scope: str
    maps_to: tuple[str, ...]
    target_expressions: tuple[str, ...]
    confidence: float
    related_symptoms: tuple[str, ...]
    risk_tags: tuple[str, ...]
    follow_up_hints: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MatchedPatientExpression:
    expression_id: str
    matched_phrase: str
    body_region: str
    sensation_type: str
    input_scope: str
    mapped_concepts: tuple[str, ...]
    target_expressions: tuple[str, ...]
    confidence: float
    related_symptoms: tuple[str, ...]
    risk_tags: tuple[str, ...]
    follow_up_hints: tuple[str, ...]
    information_gain: float

    @classmethod
    def from_entry(cls, entry: PatientExpressionEntry, matched_phrase: str) -> "MatchedPatientExpression":
        return cls(
            expression_id=entry.expression_id,
            matched_phrase=entry.display_phrase or matched_phrase,
            body_region=entry.body_region,
            sensation_type=entry.sensation_type,
            input_scope=entry.input_scope,
            mapped_concepts=entry.maps_to,
            target_expressions=entry.target_expressions,
            confidence=entry.confidence,
            related_symptoms=entry.related_symptoms,
            risk_tags=entry.risk_tags,
            follow_up_hints=entry.follow_up_hints,
            information_gain=_information_gain(entry),
        )


def load_patient_expression_dictionary(path: str | Path | None = None) -> dict[str, PatientExpressionEntry]:
    dictionary_path = Path(path) if path is not None else _default_expression_dictionary_path()
    return _load_expression_dictionary_cached(str(dictionary_path))


def match_patient_expressions(text: str, path: str | Path | None = None, limit: int = 10) -> list[MatchedPatientExpression]:
    dictionary_path = Path(path) if path is not None else _default_expression_dictionary_path()
    return list(_match_patient_expressions_cached(text, str(dictionary_path), limit))


@lru_cache(maxsize=2048)
def _match_patient_expressions_cached(text: str, path: str, limit: int) -> tuple[MatchedPatientExpression, ...]:
    if not text.strip():
        return ()

    entries = load_patient_expression_dictionary(path)
    if not entries:
        return ()

    lowered = text.lower()
    matches: dict[str, MatchedPatientExpression] = {}
    for entry in entries.values():
        phrase = _first_matching_pattern(text, lowered, entry.patterns)
        if phrase is None:
            continue
        existing = matches.get(entry.expression_id)
        if existing is None or len(phrase) > len(existing.matched_phrase):
            matches[entry.expression_id] = MatchedPatientExpression.from_entry(entry, phrase)

    return tuple(sorted(matches.values(), key=lambda item: (item.information_gain, len(item.matched_phrase)), reverse=True)[:limit])


def expression_follow_up_hints(expressions: list[MatchedPatientExpression], limit: int = 5) -> list[str]:
    ranked: list[tuple[float, str]] = []
    for expression in expressions:
        for index, hint in enumerate(expression.follow_up_hints):
            ranked.append((expression.information_gain - index * 0.1, hint))
    return _dedupe([hint for _score, hint in sorted(ranked, reverse=True)])[:limit]


def expression_mapped_concepts(expressions: list[MatchedPatientExpression], limit: int = 20) -> list[str]:
    concepts: list[str] = []
    for expression in expressions:
        concepts.extend(expression.mapped_concepts)
    return _dedupe(concepts)[:limit]


def expression_query_terms(expressions: list[MatchedPatientExpression], limit: int = 24) -> list[str]:
    terms: list[str] = []
    for expression in expressions:
        terms.append(expression.body_region.replace("_", " "))
        terms.append(expression.sensation_type.replace("_", " "))
        terms.extend(expression.mapped_concepts)
        terms.extend(expression.related_symptoms)
        terms.extend(expression.risk_tags)
    return _dedupe(terms)[:limit]


def expression_to_dict(expression: MatchedPatientExpression) -> dict[str, object]:
    return asdict(expression)


def summarize_expressions(expressions: list[MatchedPatientExpression], limit: int = 6) -> str:
    if not expressions:
        return "none"
    return ", ".join(
        f"{item.matched_phrase}->{item.body_region}/{item.sensation_type}" for item in expressions[:limit]
    )


@lru_cache(maxsize=4)
def _load_expression_dictionary_cached(path: str) -> dict[str, PatientExpressionEntry]:
    dictionary_path = Path(path)
    if not dictionary_path.exists():
        return {}

    raw = json.loads(dictionary_path.read_text(encoding="utf-8"))
    entries: dict[str, PatientExpressionEntry] = {}
    for key, value in raw.items():
        if not isinstance(value, dict):
            continue
        expression_id = _clean(key)
        patterns = tuple(sorted(_string_list(value.get("patterns")), key=len, reverse=True))
        if not expression_id or not patterns:
            continue
        entries[expression_id] = PatientExpressionEntry(
            expression_id=expression_id,
            patterns=patterns,
            display_phrase=_clean(value.get("display_phrase")),
            body_region=_clean(value.get("body_region")) or "unclassified",
            sensation_type=_clean(value.get("sensation_type")) or "unclassified",
            input_scope=_clean(value.get("input_scope")) or "patient_observable",
            maps_to=tuple(_string_list(value.get("maps_to"))),
            target_expressions=tuple(_string_list(value.get("target_expressions"))),
            confidence=_float(value.get("confidence"), 0.72),
            related_symptoms=tuple(_string_list(value.get("related_symptoms"))),
            risk_tags=tuple(_string_list(value.get("risk_tags"))),
            follow_up_hints=tuple(_string_list(value.get("follow_up_hints"))),
        )
    return entries


def _default_expression_dictionary_path() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        candidates = [
            parent / "data" / DEFAULT_PATIENT_EXPRESSION_DICTIONARY_NAME,
            parent / "input" / DEFAULT_PATIENT_EXPRESSION_DICTIONARY_NAME,
            parent / "kaggle" / "input" / DEFAULT_PATIENT_EXPRESSION_DICTIONARY_NAME,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
    return current.parents[3] / "data" / DEFAULT_PATIENT_EXPRESSION_DICTIONARY_NAME


def _information_gain(entry: PatientExpressionEntry) -> float:
    distinct_axes = len({entry.body_region, entry.sensation_type} - {"unclassified"})
    related_entropy = math.log2(len(entry.related_symptoms) + 1)
    concept_entropy = math.log2(len(entry.maps_to) + 1)
    risk_weight = sum(1.4 if "red_flag" in tag or "urgent" in tag else 0.7 for tag in entry.risk_tags)
    return round(distinct_axes * 0.8 + related_entropy + concept_entropy + risk_weight, 3)


def _first_matching_pattern(text: str, lowered: str, patterns: tuple[str, ...]) -> str | None:
    for pattern in patterns:
        if not _is_ascii_pattern(pattern):
            continue
        match = re.search(rf"(?<![A-Za-z0-9]){re.escape(pattern.lower())}(?![A-Za-z0-9])", lowered)
        if match and not _is_negated_match(text, match.start()):
            return pattern
    return None


def _is_ascii_pattern(value: str) -> bool:
    return all(ord(char) < 128 for char in value)


def _is_negated_match(text: str, start: int) -> bool:
    window = text[max(0, start - 96) : start]
    return bool(EN_NEGATION_RE.search(window))


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [_clean(item) for item in value if _clean(item)]


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clean(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        key = value.lower()
        if key and key not in seen:
            seen.add(key)
            out.append(value)
    return out
