from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import json
from typing import Literal

RiskLevel = Literal["emergency", "urgent", "routine", "self_care", "insufficient_info"]

RISK_LEVEL_LABELS: dict[RiskLevel, str] = {
    "emergency": "Emergency",
    "urgent": "Urgent",
    "routine": "Routine care",
    "self_care": "Self-care",
    "insufficient_info": "Insufficient information",
}


@dataclass(slots=True)
class PatientCase:
    """Structured patient input used by the triage workflow."""

    symptoms: str
    age: int | None = None
    birth_year: int | None = None
    gender: str | None = None
    duration: str | None = None
    severity: str | None = None
    medical_history: str | None = None
    free_text: str | None = None

    @property
    def effective_age(self) -> int | None:
        if self.age is not None:
            return self.age
        if self.birth_year is None:
            return None
        current_year = date.today().year
        age = current_year - self.birth_year
        if 0 <= age <= 125:
            return age
        return None

    @property
    def combined_text(self) -> str:
        parts = [
            self.symptoms,
            f"age {self.effective_age}" if self.effective_age is not None else "",
            self.duration or "",
            self.severity or "",
            self.medical_history or "",
            self.free_text or "",
        ]
        return " ".join(part for part in parts if part).strip()

    def to_dict(self) -> dict[str, str | int | None]:
        return {
            "symptoms": self.symptoms,
            "age": self.age,
            "birth_year": self.birth_year,
            "gender": self.gender,
            "duration": self.duration,
            "severity": self.severity,
            "medical_history": self.medical_history,
            "free_text": self.free_text,
        }


@dataclass(slots=True)
class Evidence:
    """Retrieved medical context used by the triage workflow."""

    source: str
    title: str
    text: str
    score: float = 0.0

    def to_dict(self) -> dict[str, str | float]:
        return {
            "source": self.source,
            "title": self.title,
            "text": self.text,
            "score": self.score,
        }


@dataclass(slots=True)
class AgentTraceStep:
    """One internal workflow step captured for diagnostics."""

    node: str
    action: str
    input_summary: str
    output_summary: str
    route: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "node": self.node,
            "action": self.action,
            "input_summary": self.input_summary,
            "output_summary": self.output_summary,
            "route": self.route,
        }


@dataclass(slots=True)
class TriageResult:
    """Structured triage output."""

    risk_level: RiskLevel
    follow_up_questions: list[str] = field(default_factory=list)
    possible_conditions: list[str] = field(default_factory=list)
    recommended_next_steps: list[str] = field(default_factory=list)
    red_flags: list[str] = field(default_factory=list)
    follow_up_analysis: list[dict[str, object]] = field(default_factory=list)
    risk_distribution: dict[str, float] = field(default_factory=dict)
    fuzzy_triage: dict[str, object] = field(default_factory=dict)
    medical_graph: dict[str, object] = field(default_factory=dict)
    patient_expressions: list[dict[str, object]] = field(default_factory=list)
    matched_concepts: list[dict[str, object]] = field(default_factory=list)
    retrieved_evidence: list[Evidence] = field(default_factory=list)
    agent_trace: list[AgentTraceStep] = field(default_factory=list)
    awaiting_user: bool = False
    closing_summary: str | None = None
    safety_note: str = (
        "This is educational triage support, not a diagnosis. "
        "Medical decisions should be made by licensed clinicians."
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "risk_level": self.risk_level,
            "follow_up_questions": self.follow_up_questions,
            "possible_conditions": self.possible_conditions,
            "recommended_next_steps": self.recommended_next_steps,
            "red_flags": self.red_flags,
            "follow_up_analysis": self.follow_up_analysis,
            "risk_distribution": self.risk_distribution,
            "fuzzy_triage": self.fuzzy_triage,
            "medical_graph": self.medical_graph,
            "patient_expressions": self.patient_expressions,
            "matched_concepts": self.matched_concepts,
            "retrieved_evidence": [item.to_dict() for item in self.retrieved_evidence],
            "agent_trace": [item.to_dict() for item in self.agent_trace],
            "awaiting_user": self.awaiting_user,
            "closing_summary": self.closing_summary,
            "safety_note": self.safety_note,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=True, indent=indent)

    def to_markdown(self) -> str:
        """Render a compact user-facing Markdown answer."""

        def section(title: str, values: list[str]) -> str:
            if not values:
                return f"### {title}\n- Not identified"
            return f"### {title}\n" + "\n".join(f"- {value}" for value in values)

        closing_summary = "### Current Assessment\n" + (self.closing_summary or "- No closing assessment yet")
        return "\n\n".join(
            [
                f"## Risk Level: `{RISK_LEVEL_LABELS[self.risk_level]}`",
                closing_summary,
                section("Follow-up Questions", self.follow_up_questions),
                section("Possible Conditions or Care Paths", self.possible_conditions),
                section("Recommended Next Steps", self.recommended_next_steps),
                section("Warning Signs", self.red_flags),
                f"### Safety Note\n{self.safety_note}",
            ]
        )


@dataclass(slots=True)
class ConversationTurn:
    """One user update and the triage response generated from the cumulative case."""

    user_message: str
    case: PatientCase
    result: TriageResult

    def to_dict(self) -> dict[str, object]:
        return {
            "user_message": self.user_message,
            "case": self.case.to_dict(),
            "result": self.result.to_dict(),
        }
