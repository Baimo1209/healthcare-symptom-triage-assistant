from __future__ import annotations

import json
import re
from dataclasses import asdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


DEFAULT_KEYWORD_DICTIONARY_NAME = "medical_keyword_dictionary.json"
LEGACY_SEED_DICTIONARY_NAME = "keyword_dictionary.seed.json"
ASCII_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_+\- /']*$")
EN_NEGATION_RE = re.compile(r"(?:^|\b)(no|not|without|denies?|denied|negative for)\b[^.;!?]{0,96}$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class KeywordEntry:
    canonical: str
    aliases: tuple[str, ...]
    localized_aliases: tuple[str, ...]
    en_aliases: tuple[str, ...]
    related_terms: tuple[str, ...]
    category: str
    risk_tags: tuple[str, ...]
    follow_up_hints: tuple[str, ...]
    primary_body_region: str
    primary_sensation_type: str
    search_layer: str


@dataclass(frozen=True, slots=True)
class MatchedConcept:
    canonical: str
    matched_alias: str
    category: str
    search_layer: str
    risk_tags: tuple[str, ...]
    follow_up_hints: tuple[str, ...]
    related_terms: tuple[str, ...]
    primary_body_region: str
    primary_sensation_type: str

    @classmethod
    def from_entry(cls, entry: KeywordEntry, matched_alias: str) -> "MatchedConcept":
        return cls(
            canonical=entry.canonical,
            matched_alias=matched_alias,
            category=entry.category,
            search_layer=entry.search_layer,
            risk_tags=entry.risk_tags,
            follow_up_hints=entry.follow_up_hints,
            related_terms=entry.related_terms,
            primary_body_region=entry.primary_body_region,
            primary_sensation_type=entry.primary_sensation_type,
        )


def load_keyword_dictionary(path: str | Path | None = None) -> dict[str, KeywordEntry]:
    """Load the reviewed seed dictionary when it is available in the repository."""

    dictionary_path = Path(path) if path is not None else _default_keyword_dictionary_path()
    return _load_keyword_dictionary_cached(str(dictionary_path))


def match_keyword_concepts(text: str, path: str | Path | None = None, limit: int = 12) -> list[MatchedConcept]:
    """Return reviewed dictionary concepts found in free text."""

    dictionary_path = Path(path) if path is not None else _default_keyword_dictionary_path()
    return list(_match_keyword_concepts_cached(text, str(dictionary_path), limit))


@lru_cache(maxsize=2048)
def _match_keyword_concepts_cached(text: str, path: str, limit: int) -> tuple[MatchedConcept, ...]:
    if not text.strip():
        return ()

    entries = load_keyword_dictionary(path)
    if not entries:
        return ()

    lowered = text.lower()
    matches: dict[str, MatchedConcept] = {}
    for entry in entries.values():
        alias = _first_matching_alias(text, lowered, entry.aliases)
        if alias is None:
            continue
        existing = matches.get(entry.canonical)
        if existing is None or len(alias) > len(existing.matched_alias):
            matches[entry.canonical] = MatchedConcept.from_entry(entry, alias)

    return tuple(sorted(
        matches.values(),
        key=lambda item: (_layer_rank(item.search_layer), len(item.matched_alias), item.canonical),
        reverse=True,
    )[:limit])


def concepts_for_canonicals(canonicals: list[str], matched_alias_prefix: str = "mapped") -> list[MatchedConcept]:
    entries = load_keyword_dictionary()
    concepts: list[MatchedConcept] = []
    for canonical in canonicals:
        entry = entries.get(canonical)
        if entry is None:
            continue
        concepts.append(MatchedConcept.from_entry(entry, f"{matched_alias_prefix}:{canonical}"))
    return concepts


def merge_concepts(*concept_groups: list[MatchedConcept], limit: int = 12) -> list[MatchedConcept]:
    merged: dict[str, MatchedConcept] = {}
    for concepts in concept_groups:
        for concept in concepts:
            existing = merged.get(concept.canonical)
            if existing is None or _layer_rank(concept.search_layer) > _layer_rank(existing.search_layer):
                merged[concept.canonical] = concept
    return sorted(
        merged.values(),
        key=lambda item: (_layer_rank(item.search_layer), len(item.matched_alias), item.canonical),
        reverse=True,
    )[:limit]


def concept_follow_up_hints(concepts: list[MatchedConcept], limit: int = 5) -> list[str]:
    hints: list[str] = []
    for concept in concepts:
        hints.extend(concept.follow_up_hints)
    return _dedupe(hints)[:limit]


def concept_query_terms(concepts: list[MatchedConcept], limit: int = 24) -> list[str]:
    terms: list[str] = []
    for concept in concepts:
        terms.append(concept.canonical)
        terms.extend(concept.related_terms)
        if concept.primary_body_region != "unclassified":
            terms.append(concept.primary_body_region.replace("_", " "))
        if concept.primary_sensation_type != "unclassified":
            terms.append(concept.primary_sensation_type.replace("_", " "))
        terms.extend(concept.risk_tags)
    return _dedupe(terms)[:limit]


def concept_to_dict(concept: MatchedConcept) -> dict[str, object]:
    return asdict(concept)


def summarize_concepts(concepts: list[MatchedConcept], limit: int = 8) -> str:
    if not concepts:
        return "none"
    return ", ".join(f"{item.canonical}({item.search_layer})" for item in concepts[:limit])


@lru_cache(maxsize=4)
def _load_keyword_dictionary_cached(path: str) -> dict[str, KeywordEntry]:
    dictionary_path = Path(path)
    if not dictionary_path.exists():
        return {}

    raw = json.loads(dictionary_path.read_text(encoding="utf-8"))
    entries: dict[str, KeywordEntry] = {}
    for key, value in raw.items():
        if not isinstance(value, dict) or value.get("review_status") != "approved":
            continue
        canonical = _clean(value.get("canonical")) or _clean(key)
        if not canonical:
            continue
        aliases = _dedupe(
            [
                canonical,
                *_string_list(value.get("aliases")),
                *_string_list(value.get("en_aliases")),
            ]
        )
        entries[canonical] = KeywordEntry(
            canonical=canonical,
            aliases=tuple(sorted(aliases, key=len, reverse=True)),
            localized_aliases=tuple(_string_list(value.get("localized_aliases"))),
            en_aliases=tuple(_string_list(value.get("en_aliases"))),
            related_terms=tuple(_string_list(value.get("related_terms"))),
            category=_clean(value.get("category")) or "unclassified",
            risk_tags=tuple(_string_list(value.get("risk_tags"))),
            follow_up_hints=tuple(_string_list(value.get("follow_up_hints"))),
            primary_body_region=_clean(value.get("primary_body_region")) or "unclassified",
            primary_sensation_type=_clean(value.get("primary_sensation_type")) or "unclassified",
            search_layer=_clean(value.get("search_layer")) or "candidate_review",
        )
    return entries


def _default_keyword_dictionary_path() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        candidates = [
            parent / "data" / DEFAULT_KEYWORD_DICTIONARY_NAME,
            parent / "experiments" / "data_keywords" / DEFAULT_KEYWORD_DICTIONARY_NAME,
            parent / "experiments" / "data_keywords" / LEGACY_SEED_DICTIONARY_NAME,
            parent / "input" / DEFAULT_KEYWORD_DICTIONARY_NAME,
            parent / "input" / LEGACY_SEED_DICTIONARY_NAME,
            parent / "kaggle" / "input" / DEFAULT_KEYWORD_DICTIONARY_NAME,
            parent / "kaggle" / "input" / LEGACY_SEED_DICTIONARY_NAME,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
    return current.parents[3] / "data" / DEFAULT_KEYWORD_DICTIONARY_NAME


def _first_matching_alias(text: str, lowered: str, aliases: tuple[str, ...]) -> str | None:
    for alias in aliases:
        if not alias:
            continue
        if not _looks_ascii_alias(alias):
            continue
        if len(alias) < 3 and not alias.isupper():
            continue
        match = re.search(rf"(?<![A-Za-z0-9]){re.escape(alias.lower())}(?![A-Za-z0-9])", lowered)
        if match and not _is_negated_match(text, match.start()):
            return alias
    return None


def _is_negated_match(text: str, start: int) -> bool:
    window = text[max(0, start - 96) : start]
    return bool(EN_NEGATION_RE.search(window))


def _looks_ascii_alias(alias: str) -> bool:
    return bool(ASCII_ALIAS_RE.match(alias))


def _layer_rank(search_layer: str) -> int:
    return {
        "urgent": 4,
        "red_flag": 3,
        "core_symptom": 2,
        "condition_history": 1,
    }.get(search_layer, 0)


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [_clean(item) for item in value if _clean(item)]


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
