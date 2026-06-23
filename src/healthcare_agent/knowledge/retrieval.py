from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from ..core.schema import PatientCase
from .keyword_dictionary import concept_query_terms, concepts_for_canonicals, match_keyword_concepts, merge_concepts
from .normalization import normalize_clinical_text
from .patient_expressions import expression_mapped_concepts, expression_query_terms, match_patient_expressions

TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_+-]+")
CLINICAL_KEYWORDS = {
    "chest pain": ["shortness of breath", "sweating", "radiating pain", "heart attack", "emergency"],
    "breathing difficulty": ["wheezing", "asthma", "oxygen", "urgent care"],
    "shortness of breath": ["chest pain", "wheezing", "oxygen", "urgent care"],
    "fever": ["temperature", "infection", "dehydration", "high risk age"],
    "cough": ["respiratory infection", "fever", "shortness of breath"],
    "abdominal pain": ["vomiting", "blood in stool", "dehydration", "right lower abdomen"],
    "dizziness": ["fainting", "stroke", "heart disease", "one-sided weakness"],
    "blurred vision": ["diabetes", "high blood sugar", "urgent evaluation"],
}


@dataclass(slots=True)
class Document:
    source: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievedDocument:
    document: Document
    score: float


class MedicalRetriever:
    """Small retrieval wrapper with sklearn TF-IDF and a pure-Python fallback."""

    def __init__(self, documents: list[Document] | None = None) -> None:
        self.documents = documents or []
        self._vectorizer: Any = None
        self._matrix: Any = None
        self._fallback_index: list[set[str]] = []
        if documents:
            self.fit(documents)

    def fit(self, documents: list[Document]) -> None:
        self.documents = documents
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity  # noqa: F401

            self._vectorizer = TfidfVectorizer(stop_words="english", max_features=20000, ngram_range=(1, 2))
            self._matrix = self._vectorizer.fit_transform([doc.text for doc in documents])
            self._fallback_index = []
        except Exception:
            self._vectorizer = None
            self._matrix = None
            self._fallback_index = [set(_tokens(doc.text)) for doc in documents]

    def search(self, query: str, top_k: int = 4) -> list[RetrievedDocument]:
        if not self.documents:
            return []
        if self._vectorizer is not None and self._matrix is not None:
            return self._search_sklearn(query, top_k)
        return self._search_fallback(query, top_k)

    def _search_sklearn(self, query: str, top_k: int) -> list[RetrievedDocument]:
        from sklearn.metrics.pairwise import cosine_similarity

        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).ravel()
        ranked = scores.argsort()[::-1]
        results: list[RetrievedDocument] = []
        seen: set[tuple[str, str]] = set()
        for index in ranked:
            score = float(scores[int(index)])
            if score <= 0:
                break
            doc = self.documents[int(index)]
            key = (doc.source, doc.title.lower())
            if key in seen:
                continue
            seen.add(key)
            results.append(RetrievedDocument(document=doc, score=score))
            if len(results) >= top_k:
                break
        return results

    def _search_fallback(self, query: str, top_k: int) -> list[RetrievedDocument]:
        query_terms = set(_tokens(query))
        if not query_terms:
            return []
        scored: list[RetrievedDocument] = []
        for doc, doc_terms in zip(self.documents, self._fallback_index):
            overlap = len(query_terms & doc_terms)
            if overlap == 0:
                continue
            score = overlap / math.sqrt(len(query_terms) * max(len(doc_terms), 1))
            scored.append(RetrievedDocument(document=doc, score=score))
        results: list[RetrievedDocument] = []
        seen: set[tuple[str, str]] = set()
        for item in sorted(scored, key=lambda item: item.score, reverse=True):
            key = (item.document.source, item.document.title.lower())
            if key in seen:
                continue
            seen.add(key)
            results.append(item)
            if len(results) >= top_k:
                break
        return results


def build_structured_query(case: PatientCase) -> tuple[str, list[str]]:
    """Expand a case into a stable retrieval query plus explainable keywords."""

    normalized_text = normalize_clinical_text(case.combined_text)
    text = normalized_text.lower()
    keywords: list[str] = []
    for trigger, expansions in CLINICAL_KEYWORDS.items():
        if trigger in text:
            keywords.append(trigger)
            keywords.extend(expansions)

    if case.severity:
        keywords.append(case.severity)
    if case.medical_history and case.medical_history.lower() not in {"none", "no"}:
        keywords.append(case.medical_history)
    expressions = match_patient_expressions(case.combined_text)
    concepts = merge_concepts(
        match_keyword_concepts(case.combined_text),
        concepts_for_canonicals(expression_mapped_concepts(expressions), matched_alias_prefix="patient_expression"),
    )
    keywords.extend(concept_query_terms(concepts))
    keywords.extend(expression_query_terms(expressions))
    age = case.effective_age
    if age is not None:
        if age < 3:
            keywords.append("infant toddler high risk")
        elif age >= 65:
            keywords.append("older adult high risk")

    deduped = _dedupe_terms(keywords)
    return " ".join([normalized_text, *deduped]).strip(), deduped


def _tokens(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


def _dedupe_terms(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        key = " ".join(value.lower().split())
        if key and key not in seen:
            seen.add(key)
            out.append(value)
    return out
