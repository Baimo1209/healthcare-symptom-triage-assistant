from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path
import re

from ..knowledge.data import load_or_build_demo_documents, load_reference_cases
from ..knowledge.retrieval import MedicalRetriever
from ..safety.rules import DataDrivenRiskRule, build_data_driven_risk_rules
from .graph import build_triage_graph
from .schema import ConversationTurn, PatientCase, TriageResult

PatientInput = PatientCase | str

AGE_PATTERNS = [
    re.compile(r"\b(?:age|aged)\s*[:=]?\s*(\d{1,3})\b", re.IGNORECASE),
    re.compile(r"\b(\d{1,3})\s*(?:years?\s*old|yo|y/o)\b", re.IGNORECASE),
    re.compile(r"\b(?:i am|i'm|patient is)\s*(\d{1,3})\b", re.IGNORECASE),
]
BIRTH_YEAR_PATTERNS = [
    re.compile(r"\b(?:born|birth\s*year|year\s*of\s*birth)\s*[:=]?\s*(19\d{2}|20\d{2})\b", re.IGNORECASE),
]
DURATION_PATTERN = re.compile(
    r"\b("
    r"(?:for\s+)?\d+\s*(?:minutes?|hours?|days?|weeks?|months?|years?)(?!\s*old)|"
    r"since\s+(?:today|yesterday|last\s+\w+|this\s+\w+|\d+\s*(?:minutes?|hours?|days?|weeks?|months?)\s+ago)|"
    r"today|yesterday|tonight|this\s+morning|this\s+afternoon|this\s+evening"
    r")\b",
    re.IGNORECASE,
)
HISTORY_PATTERN = re.compile(r"\b(?:medical history|history|past history)\s*(?:of|:)?\s*([^.;\n]+)", re.IGNORECASE)

class HealthcareTriageAgent:
    """Local symptom triage workflow with medical retrieval."""

    def __init__(
        self,
        retriever: MedicalRetriever | None = None,
        data_rules: list[DataDrivenRiskRule] | None = None,
    ) -> None:
        self.retriever = retriever or MedicalRetriever([])
        self.data_rules = data_rules or []
        self.graph = build_triage_graph(self.retriever, data_rules=self.data_rules)

    def run(self, case: PatientCase, top_k: int = 4) -> TriageResult:
        state = self.graph.invoke({"case": case, "top_k": top_k, "trace_steps": []})
        return state["result"]

    def start_session(self, initial_case: PatientCase | None = None, top_k: int = 4) -> "TriageSession":
        """Create a stateful conversation wrapper around this agent."""

        return TriageSession(self, initial_case=initial_case, top_k=top_k)


class TriageSession:
    """Stateful ask-answer loop for accumulating details across turns."""

    def __init__(self, agent: HealthcareTriageAgent, initial_case: PatientCase | None = None, top_k: int = 4) -> None:
        self.agent = agent
        self.case = initial_case
        self.top_k = top_k
        self.turns: list[ConversationTurn] = []
        self.awaiting_user = False

    @property
    def latest_result(self) -> TriageResult | None:
        if not self.turns:
            return None
        return self.turns[-1].result

    def ask(self, patient_input: PatientInput, top_k: int | None = None) -> TriageResult:
        """Merge a user update into the current case and return the next answer."""

        user_message = _describe_patient_input(patient_input)
        agent_input = _contextualize_patient_input(patient_input, self.turns)
        self.case = merge_patient_input(self.case, agent_input)
        result = self.agent.run(self.case, top_k=self.top_k if top_k is None else top_k)
        _shape_session_follow_ups(result, self.turns, self.case)
        self.awaiting_user = result.awaiting_user
        self.turns.append(
            ConversationTurn(
                user_message=user_message,
                case=replace(self.case),
                result=result,
            )
        )
        return result

    def to_dict(self) -> dict[str, object]:
        return {
            "case": None if self.case is None else self.case.to_dict(),
            "turns": [turn.to_dict() for turn in self.turns],
        }


def merge_patient_input(current: PatientCase | None, update: PatientInput) -> PatientCase:
    """Return a cumulative case from structured input or free-text follow-up."""

    base = current or PatientCase(symptoms="")
    if isinstance(update, PatientCase):
        message = _clean(update.free_text)
        return PatientCase(
            symptoms=_clean(update.symptoms) or base.symptoms,
            age=update.age if update.age is not None else (base.age if base.age is not None else _extract_age(message)),
            birth_year=update.birth_year
            if update.birth_year is not None
            else (base.birth_year if base.birth_year is not None else _extract_birth_year(message)),
            gender=_clean_optional(update.gender) or base.gender,
            duration=_clean_optional(update.duration) or base.duration or _extract_duration(message),
            severity=_clean_optional(update.severity) or base.severity or _extract_severity(message),
            medical_history=_clean_optional(update.medical_history) or base.medical_history or _extract_medical_history(message),
            free_text=_append_text(base.free_text, update.free_text),
        )

    message = _clean(update)
    if not message:
        return replace(base)

    symptoms = base.symptoms or message
    age = base.age if base.age is not None else _extract_age(message)
    birth_year = base.birth_year if base.birth_year is not None else _extract_birth_year(message)
    duration = base.duration or _extract_duration(message)
    severity = base.severity or _extract_severity(message)
    medical_history = base.medical_history or _extract_medical_history(message)
    free_text = base.free_text if not base.symptoms else _append_text(base.free_text, message)
    return PatientCase(
        symptoms=symptoms,
        age=age,
        birth_year=birth_year,
        gender=base.gender,
        duration=duration,
        severity=severity,
        medical_history=medical_history,
        free_text=free_text,
    )


def build_demo_agent(
    data_dir: str | Path = "data",
    dialogue_limit: int = 120,
    pubmed_limit: int = 180,
) -> HealthcareTriageAgent:
    """Build a fast local triage workflow from bundled datasets."""

    root = Path(data_dir)
    documents = load_or_build_demo_documents(root, dialogue_limit=dialogue_limit, pubmed_limit=pubmed_limit)
    reference_path = root / "healthcare_symptom_triage_dataset.csv"
    data_rules = build_data_driven_risk_rules(load_reference_cases(reference_path)) if reference_path.exists() else []
    return HealthcareTriageAgent(MedicalRetriever(documents), data_rules=data_rules)


def _clean(value: str | None) -> str:
    return " ".join((value or "").split())


def _clean_optional(value: str | None) -> str | None:
    cleaned = _clean(value)
    return cleaned or None


def _append_text(existing: str | None, addition: str | None) -> str | None:
    addition = _clean(addition)
    if not addition:
        return existing
    existing = _clean(existing)
    if not existing:
        return addition
    if addition.lower() in existing.lower():
        return existing
    return f"{existing}\n{addition}"


def _extract_age(text: str) -> int | None:
    for pattern in AGE_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        age = int(match.group(1))
        if 0 <= age <= 125:
            return age
    return None


def _extract_birth_year(text: str) -> int | None:
    for pattern in BIRTH_YEAR_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        birth_year = int(match.group(1))
        age = date.today().year - birth_year
        if 0 <= age <= 125:
            return birth_year
    return None


def _extract_duration(text: str) -> str | None:
    match = DURATION_PATTERN.search(text)
    if match:
        return _clean(match.group(1))
    return None


def _extract_severity(text: str) -> str | None:
    lowered = text.lower()
    for value in ["mild", "moderate", "severe"]:
        match = re.search(rf"\b{value}\b", lowered)
        if match and not _is_negated_match(text, match.start()):
            return value
    if _contains_non_negated(text, ["very painful", "intense", "unbearable", "can't tolerate"]):
        return "severe"
    if _contains_non_negated(text, ["medium", "tolerable"]):
        return "moderate"
    if _contains_non_negated(text, ["slight", "minor", "not severe"]):
        return "mild"
    return None


def _extract_medical_history(text: str) -> str | None:
    lowered = text.lower()
    if re.search(r"\b(no|none|without)\s+(major\s+)?(?:medical\s+)?history\b", lowered):
        return "none"
    if re.search(r"\b(no|none|without)\s+(underlying\s+)?medical\s+conditions?\b", lowered):
        return "none"
    history_terms = []
    for alias, canonical in [
        ("high blood pressure", "hypertension"),
        ("hypertension", "hypertension"),
        ("diabetes", "diabetes"),
        ("asthma", "asthma"),
        ("heart disease", "heart disease"),
        ("coronary disease", "heart disease"),
    ]:
        if alias in lowered:
            history_terms.append(canonical)
    if history_terms:
        return ", ".join(dict.fromkeys(history_terms))
    match = HISTORY_PATTERN.search(text)
    if not match:
        return None
    return _clean(match.group(1))


def _contains_non_negated(text: str, terms: list[str]) -> bool:
    lowered = text.lower()
    for term in terms:
        haystack = lowered if _looks_ascii(term) else text
        needle = term.lower() if _looks_ascii(term) else term
        index = haystack.find(needle)
        if index >= 0 and not _is_negated_match(text, index):
            return True
    return False


def _is_negated_match(text: str, start: int) -> bool:
    window = text[max(0, start - 24) : start]
    return bool(re.search(r"(?:^|\b)(no|not|without|denies?|denied|negative for)\b[^.;,!?]{0,48}$", window, re.IGNORECASE))


def _looks_ascii(value: str) -> bool:
    return bool(value) and all(ord(char) < 128 for char in value)


def _describe_patient_input(patient_input: PatientInput) -> str:
    if isinstance(patient_input, str):
        return _clean(patient_input)
    return patient_input.combined_text


def _contextualize_patient_input(patient_input: PatientInput, turns: list[ConversationTurn]) -> PatientInput:
    message = _describe_patient_input(patient_input)
    contextualized = _contextualize_follow_up_answer(message, turns)
    if contextualized == message:
        return patient_input
    if isinstance(patient_input, PatientCase):
        return replace(patient_input, free_text=contextualized)
    return contextualized


def _contextualize_follow_up_answer(message: str, turns: list[ConversationTurn]) -> str:
    """Expand terse answers like "no" using the previous follow-up question."""

    if not turns or not _is_generic_negative_answer(message):
        return message
    previous_questions = turns[-1].result.follow_up_questions
    for question in previous_questions:
        negative_context = _negative_context_for_question(question)
        if negative_context:
            return f"{message}. {negative_context}"
    return message


def _is_generic_negative_answer(message: str) -> bool:
    compact = "".join(message.strip().lower().split())
    return compact in {
        "no",
        "nope",
        "none",
        "notreally",
        "noneofthese",
    }


def _negative_context_for_question(question: str) -> str:
    lowered = question.lower()
    if any(term in lowered for term in ["one-sided weakness", "slurred speech", "confusion", "face droop"]):
        return "No one-sided weakness, slurred speech, confusion, or face droop."
    if any(term in lowered for term in ["chest pain", "shortness of breath", "difficulty breathing", "wheezing", "oxygen"]):
        return "No chest pain, shortness of breath, difficulty breathing, wheezing, blue lips, or low oxygen."
    if any(term in lowered for term in ["keep fluids down", "fluids", "urine", "dehydration"]):
        return "Able to drink fluids, and urine output is not clearly reduced."
    if any(term in lowered for term in ["bloody stool", "black stool", "severe abdominal pain", "vomiting blood"]):
        return "No bloody stool, black stool, vomiting blood, or severe abdominal pain."
    if any(term in lowered for term in ["throat tightness", "lips", "tongue"]):
        return "No breathing difficulty, throat tightness, or lip/tongue swelling."
    if any(term in lowered for term in ["self-harm", "suicidal"]):
        return "No self-harm or suicidal thoughts."
    if any(term in lowered for term in ["bleeding", "pressure"]):
        return "Bleeding is not continuing after pressure."
    if any(term in lowered for term in ["wound", "numbness", "activity"]):
        return "The wound is not deep, with no numbness or activity limitation."
    return ""


def _shape_session_follow_ups(result: TriageResult, turns: list[ConversationTurn], case: PatientCase) -> None:
    """Keep the dialogue focused on one high-value follow-up per turn."""

    if result.closing_summary:
        return

    if result.follow_up_questions and turns:
        previous_questions = {
            _normalize_question(question)
            for turn in turns
            for question in turn.result.follow_up_questions
            if question.strip()
        }
        kept_questions: list[str] = []
        kept_analysis: list[dict[str, object]] = []
        analysis_by_question = {
            _normalize_question(str(item.get("question", ""))): item
            for item in result.follow_up_analysis
        }

        for question in result.follow_up_questions:
            key = _normalize_question(question)
            atomic_key = _normalize_question(_atomic_follow_up_question(question, case))
            if (key in previous_questions or atomic_key in previous_questions) and not _can_repeat_question(question):
                continue
            if _question_answered(question, case.combined_text.lower(), case.combined_text):
                continue
            kept_questions.append(question)
            if key in analysis_by_question:
                kept_analysis.append(analysis_by_question[key])

        result.follow_up_questions = kept_questions
        result.follow_up_analysis = kept_analysis
    _add_progressive_follow_ups(result, turns, case)
    _ensure_actionable_follow_up(result, case)
    _keep_single_best_follow_up(result, case)


def _normalize_question(question: str) -> str:
    return "".join(question.split()).rstrip("?.")


def _can_repeat_question(question: str) -> bool:
    return False


def _add_progressive_follow_ups(result: TriageResult, turns: list[ConversationTurn], case: PatientCase) -> None:
    if len(result.follow_up_questions) >= 1 or result.risk_level == "emergency":
        return

    asked = {
        _normalize_question(question)
        for turn in turns
        for question in turn.result.follow_up_questions
    }
    asked.update(_normalize_question(question) for question in result.follow_up_questions)
    text = case.combined_text.lower()
    raw_text = case.combined_text
    suggestions = _progressive_question_candidates(text, raw_text)

    for question, reason in suggestions:
        key = _normalize_question(question)
        atomic_key = _normalize_question(_atomic_follow_up_question(question, case))
        if key in asked or atomic_key in asked or _question_answered(question, text, raw_text):
            continue
        result.follow_up_questions.append(question)
        result.follow_up_analysis.append(
            {
                "question": question,
                "information_gain": 2.0,
                "source": "progressive_dialogue",
                "reason": reason,
            }
        )
        asked.add(key)
        if len(result.follow_up_questions) >= 1:
            break


def _ensure_actionable_follow_up(result: TriageResult, case: PatientCase) -> None:
    if result.follow_up_questions or result.closing_summary:
        return

    question, score, source, reason = _fallback_follow_up(result, case)
    if not question:
        return
    result.follow_up_questions.append(question)
    result.follow_up_analysis.append(
        {
            "question": question,
            "information_gain": score,
            "source": source,
            "reason": reason,
        }
    )


def _fallback_follow_up(result: TriageResult, case: PatientCase) -> tuple[str, float, str, str]:
    if result.risk_level == "emergency":
        return (
            "Is someone nearby who can accompany you for care or contact emergency services, and are symptoms still worsening?",
            99.0,
            "safety_action_closure",
            "Emergency risk needs an action-oriented safety closure even if medical follow-up questions have been answered",
        )
    if result.risk_level == "urgent":
        return (
            "Are symptoms still worsening, or have new red flags appeared such as fainting, chest pain, breathing difficulty, severe pain, or bleeding?",
            50.0,
            "urgent_action_closure",
            "Urgent-care risk needs confirmation of symptom progression and in-person care readiness",
        )
    if case.effective_age is None:
        return ("What is the patient's age?", 1.0, "slot_completion", "Completes basic triage information")
    if not case.duration:
        return ("How long have the symptoms been present?", 1.0, "slot_completion", "Completes basic triage information")
    if not case.severity:
        return ("Are the symptoms mild, moderate, or severe?", 1.0, "slot_completion", "Completes basic triage information")
    if not case.medical_history:
        return ("Any major medical history, pregnancy, current medications, allergies, or immune-system problems?", 1.0, "slot_completion", "Completes basic triage information")
    if result.risk_level in {"routine", "self_care", "insufficient_info"}:
        return (
            "Are there any other symptoms, are symptoms worsening, or have any new red flags appeared?",
            0.5,
            "general_follow_up_closure",
            "Keeps the dialogue open and checks for clinical change when no higher-yield specific follow-up remains",
        )
    return "", 0.0, "", ""


def _keep_single_best_follow_up(result: TriageResult, case: PatientCase) -> None:
    if not result.follow_up_questions:
        return

    questions = [_atomic_follow_up_question(question, case) for question in result.follow_up_questions]
    analysis_by_question = {
        _normalize_question(str(item.get("question", ""))): item
        for item in result.follow_up_analysis
    }
    scored: list[tuple[float, int, str, dict[str, object] | None]] = []
    for index, question in enumerate(result.follow_up_questions):
        analysis = analysis_by_question.get(_normalize_question(question))
        if analysis and str(analysis.get("source", "")).startswith("patient_expression:"):
            atomic_question = question
        else:
            atomic_question = questions[index]
        score = float(analysis.get("information_gain", 1.0)) if analysis else 1.0
        if analysis and analysis.get("source") == "fuzzy_symptom_dictionary":
            score += 20.0
        if analysis and str(analysis.get("source", "")).startswith("patient_expression:"):
            score += 30.0
        if _can_repeat_question(atomic_question):
            score += 100.0
        scored.append((score, -index, atomic_question, analysis))

    _score, _order, best_question, best_analysis = max(scored, key=lambda item: (item[0], item[1]))
    result.follow_up_questions = [best_question]
    if best_analysis:
        result.follow_up_analysis = [
            {
                **best_analysis,
                "question": best_question,
            }
        ]
    else:
        result.follow_up_analysis = []


def _atomic_follow_up_question(question: str, case: PatientCase) -> str:
    raw_text = case.combined_text
    lowered = question.lower()
    if "accompany" in lowered or "emergency services" in lowered:
        return "Is someone nearby who can accompany you for care or contact emergency services, and are symptoms still worsening?"
    if "emergency" in lowered or "currently safe" in lowered:
        return "Is the patient currently safe, and is someone nearby who can call local emergency services now?"
    if "birth year" in lowered or "age" in lowered:
        return "What is the patient's age?"
    if "highest temperature" in lowered or "temperature" in lowered:
        return "What was the highest temperature?"
    if any(term in lowered for term in ["keep food or fluids down", "keep fluids down", "dehydration"]):
        return "Are you unable to keep fluids down?"
    if "urine" in lowered:
        return "Is urine output clearly reduced?"
    if "bloody stool" in lowered or "black stool" in lowered:
        return "Any bloody stool or black stool?"
    if "severe abdominal pain" in lowered or "severe pain" in lowered:
        return "Is the abdominal pain severe?"
    if "vomit" in lowered or "vomiting" in lowered:
        return "How many times have you vomited?"
    if "diarrhea" in lowered or "loose stools" in lowered:
        return "Do you have diarrhea?"
    if "one-sided weakness" in lowered or "slurred speech" in lowered:
        return "Did it start suddenly, or is there one-sided weakness, slurred speech, or confusion?"
    if "confusion" in lowered or "faint" in lowered:
        return "Any confusion or fainting?"
    if "cool place" in lowered or "fluids" in lowered:
        return "Have you moved to a cool place and are you able to drink fluids?"
    if "uncontrolled" in lowered or "pressure" in lowered or "bleeding" in lowered:
        return "Does bleeding continue after direct pressure?"
    if "wound" in lowered:
        return "Is the wound deep or gaping?"
    if "numbness" in lowered or "activity" in lowered:
        return "Any obvious weakness, numbness, or activity limitation?"
    if "how long" in lowered or "when did" in lowered or "start" in lowered:
        return "How long have the symptoms been present?"
    if "severe" in lowered or "severity" in lowered:
        return "Are the symptoms mild, moderate, or severe?"
    if "self-harm" in lowered or "suicidal" in lowered:
        return "Any self-harm or suicidal thoughts?"
    if "low mood" in lowered or "anxiety" in lowered or "fear" in lowered:
        return "Any significant anxiety or low mood?"
    if "coffee" in lowered or "alcohol" in lowered or "screen" in lowered or "new medication" in lowered:
        return "Any afternoon or evening caffeine, alcohol, screen use, or recent new medications?"
    if "weakness" in lowered or "one-sided" in lowered:
        return "Is there obvious weakness, or only sudden numbness on one side?"
    if "injury" in lowered or "sprain" in lowered or "swelling" in lowered:
        return "Was there a clear injury, sprain, or obvious local swelling?"
    if "difficulty breathing" in lowered or "shortness of breath" in lowered or "chest pain" in lowered:
        if _contains_any(raw_text, ["insect bite", "bug bite", "mosquito bite", "itchy skin", "rash", "swelling"]):
            return "Any difficulty breathing or throat tightness?"
        return "Any chest pain, shortness of breath, or difficulty breathing?"
    if "lips" in lowered or "tongue" in lowered or "throat tightness" in lowered:
        return "Any lip or tongue swelling, or throat tightness?"
    if "redness" in lowered or "swelling" in lowered:
        return "Is redness or swelling spreading quickly?"
    if "more than a week" in lowered or "worsening" in lowered:
        return "Are symptoms getting worse?"
    if "medical history" in lowered or "pregnancy" in lowered or "allerg" in lowered:
        return "Any major medical history, pregnancy, current medications, allergies, or immune-system problems?"
    if "diet" in lowered or "dairy" in lowered or "medication" in lowered:
        return "Any recent changes in diet, dairy intake, or medications?"
    return question


def _progressive_question_candidates(text: str, raw_text: str) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    if _contains_any(raw_text, ["leftover", "seafood", "nausea", "vomit", "diarrhea", "loose stools", "stomach", "abdominal"]):
        candidates.extend(
            [
                ("Can you still drink fluids, and is urine output clearly reduced?", "Continues checking dehydration risk"),
                ("Have you vomited or had diarrhea, and is there bloody stool, black stool, or severe abdominal pain?", "Separates likely gastroenteritis from red flags needing same-day care"),
            ]
        )
    if _contains_any(raw_text, ["sun", "heat exposure", "heatstroke"]) or "heat" in text:
        candidates.extend(
            [
                ("Any confusion, fainting, or clearly reduced urine output now?", "Continues checking heat-related emergency and dehydration risk"),
                ("Have you moved to a cool place and are you able to drink fluids?", "Checks immediate heat-exposure safety steps"),
            ]
        )
    if _contains_any(raw_text, ["cut", "wound", "keeps bleeding", "uncontrolled bleeding"]):
        candidates.extend(
            [
                ("Does bleeding continue after direct pressure?", "Checks whether bleeding is controlled"),
                ("Is the wound deep, gaping, numb, or limiting movement?", "Checks whether the wound needs in-person treatment"),
            ]
        )
    if _contains_any(raw_text, ["insomnia", "can't sleep", "trouble sleeping"]):
        candidates.extend(
            [
                ("Any low mood, anxiety, self-harm thoughts, or suicidal thoughts?", "Checks mental-health red flags"),
                ("Any afternoon or evening caffeine, alcohol, screen use, or recent new medications?", "Looks for modifiable triggers"),
            ]
        )
    if _contains_any(raw_text, ["cramps", "calcium", "tingling hands", "tingling feet"]):
        candidates.extend(
            [
                ("Is there obvious weakness, or only sudden numbness on one side?", "Separates chronic metabolic clues from neurologic red flags"),
                ("Any recent changes in diet, dairy intake, or medications?", "Checks nutrition and medication-related clues"),
            ]
        )
    if _contains_any(raw_text, ["exercise", "leg soreness", "leg pain", "muscle soreness", "pain walking"]):
        candidates.extend(
            [
                ("Was there a clear injury, sprain, or obvious local swelling?", "Separates post-exercise soreness from injury"),
                ("Any obvious weakness, numbness, local warmth, or steadily worsening pain?", "Checks neurovascular and infection red flags"),
            ]
        )
    if _contains_any(raw_text, ["mosquito", "insect bite", "bug bite", "itchy skin", "redness", "swelling", "rash"]):
        candidates.extend(
            [
                ("Any difficulty breathing, throat tightness, or lip/tongue swelling?", "Checks allergy red flags"),
                ("Is redness or swelling spreading quickly, or is there fever or significant pain?", "Checks infection or severe local reaction"),
            ]
        )
    if _contains_any(raw_text, ["fever", "cough", "sore throat", "runny nose"]):
        candidates.extend(
            [
                ("What was the highest temperature?", "Assesses fever severity"),
                ("Any chest pain, shortness of breath, or difficulty breathing?", "Checks respiratory red flags"),
                ("Are symptoms worsening or lasting more than a week?", "Assesses whether in-person evaluation is needed"),
            ]
        )
    return candidates


def _question_answered(question: str, text: str, raw_text: str) -> bool:
    lowered_question = question.lower()
    if any(term in lowered_question for term in ["how long", "when did", "started", "duration"]) and _contains_any(
        raw_text,
        ["today", "yesterday", "hour", "day", "week", "month", "started"],
    ):
        return True
    if "temperature" in lowered_question and any(value in raw_text.lower() for value in ["37", "38", "39", "40", "celsius", "°c"]):
        return True
    if "drink" in lowered_question and _contains_any(raw_text, ["can drink", "small sips", "unable to drink", "drink fluids"]):
        return True
    if "urine" in lowered_question and _contains_any(raw_text, ["urine", "very little urine", "no urine", "reduced urine"]):
        return True
    if any(term in lowered_question for term in ["mild", "moderate", "severe", "severity"]) and _contains_any(
        raw_text,
        ["mild", "moderate", "severe"],
    ):
        return True
    if "diarrhea" in lowered_question and _contains_any(raw_text, ["diarrhea", "loose stool", "loose stools", "no diarrhea"]):
        return True
    if ("vomit" in lowered_question or "vomiting" in lowered_question) and _contains_any(
        raw_text,
        ["vomit", "vomiting", "nausea", "nauseated", "no vomiting"],
    ):
        return True
    if "confusion" in lowered_question and _contains_any(raw_text, ["confusion", "confused", "alert", "passed out", "fainted"]):
        return True
    if "bleeding" in lowered_question and _contains_any(raw_text, ["keeps bleeding", "stopped", "won't stop", "after pressure"]):
        return True
    if "wound" in lowered_question and _contains_any(raw_text, ["wound", "deep", "gaping"]):
        return True
    if "self-harm" in lowered_question and _contains_any(raw_text, ["self-harm", "suicidal"]):
        return True
    if "coffee" in lowered_question and _contains_any(raw_text, ["coffee", "alcohol", "screen", "new medication"]):
        return True
    if "weakness" in lowered_question and _contains_any(raw_text, ["weakness", "one-sided", "sudden numbness"]):
        return True
    if "diet" in lowered_question and _contains_any(raw_text, ["diet", "dairy", "dieting", "medication"]):
        return True
    if "injury" in lowered_question and _contains_any(raw_text, ["injury", "sprain", "swelling"]):
        return True
    if "worsening" in lowered_question and _contains_any(raw_text, ["weakness", "numbness", "fever", "worse", "worsening"]):
        return True
    if "difficulty breathing" in lowered_question and _contains_any(raw_text, ["difficulty breathing", "throat tightness", "lips", "tongue"]):
        return True
    if ("redness" in lowered_question or "swelling" in lowered_question) and _contains_any(raw_text, ["redness", "swelling", "fever", "pain"]):
        return True
    if "chest pain" in lowered_question and _contains_any(raw_text, ["chest pain", "shortness of breath", "difficulty breathing"]):
        return True
    return False


def _contains_any(text: str, terms: list[str]) -> bool:
    lowered = text.lower()
    return any(term.lower() in lowered for term in terms)
