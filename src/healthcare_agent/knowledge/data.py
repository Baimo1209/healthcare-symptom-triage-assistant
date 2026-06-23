from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Iterable

from .retrieval import Document

URL_RE = re.compile(r"https?://\S+")
SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize text and remove low-value web artifacts."""

    text = URL_RE.sub("", text)
    text = text.replace("\xa0", " ")
    text = SPACE_RE.sub(" ", text)
    return text.strip()


def load_reference_cases(path: str | Path) -> list[dict[str, str]]:
    """Load the small organizer-provided CSV dataset."""

    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_reference_case_documents(path: str | Path) -> list[Document]:
    """Load bundled reference cases as compact retrieval documents."""

    documents: list[Document] = []
    for row in load_reference_cases(path):
        symptoms = row.get("Symptoms", "")
        disease = row.get("Disease", "")
        precautions = [row.get(f"Precaution_{index}", "") for index in range(1, 5)]
        text = clean_text(
            " ".join(
                [
                    f"symptoms: {symptoms}",
                    f"possible condition: {disease}",
                    " ".join(precaution for precaution in precautions if precaution),
                ]
            )
        )
        if not text:
            continue
        documents.append(
            Document(
                source="reference cases",
                title=clean_text(disease)[:140] or "reference case",
                text=text,
                metadata={"kind": "reference_case"},
            )
        )
    return documents


def load_json_dialogue_documents(path: str | Path, max_docs: int | None = None) -> list[Document]:
    """Load compact JSON dialogue files from the archive directory."""

    with Path(path).open(encoding="utf-8") as handle:
        rows = json.load(handle)

    docs: list[Document] = []
    for row in rows[: max_docs or len(rows)]:
        utterances = [clean_text(item) for item in row.get("utterances", [])]
        text = clean_text(" ".join(utterances))
        if not _is_useful_dialogue(text):
            continue
        docs.append(
            Document(
                source=Path(path).name,
                title=clean_text(row.get("description", ""))[:140] or "medical dialogue",
                text=text,
                metadata={"kind": "dialogue"},
            )
        )
    return docs


def iter_txt_dialogue_documents(path: str | Path, max_docs: int | None = None) -> Iterable[Document]:
    """Stream large HealthcareMagic/iCliniq text dumps without loading all data."""

    current: dict[str, list[str] | str] = {"description": "", "patient": [], "doctor": []}
    section: str | None = None
    count = 0

    def emit() -> Document | None:
        description = clean_text(str(current["description"]))
        patient = clean_text(" ".join(current["patient"]))  # type: ignore[arg-type]
        doctor = clean_text(" ".join(current["doctor"]))  # type: ignore[arg-type]
        text = clean_text(f"patient: {patient} doctor: {doctor}")
        if not description or not _is_useful_dialogue(text):
            return None
        return Document(
            source=Path(path).name,
            title=description[:140],
            text=text,
            metadata={"kind": "dialogue"},
        )

    with Path(path).open(encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line.startswith("id="):
                doc = emit()
                if doc is not None:
                    yield doc
                    count += 1
                    if max_docs is not None and count >= max_docs:
                        return
                current = {"description": "", "patient": [], "doctor": []}
                section = None
                continue
            if line == "Description":
                section = "description"
                continue
            if line == "Dialogue":
                section = None
                continue
            if line == "Patient:":
                section = "patient"
                continue
            if line == "Doctor:":
                section = "doctor"
                continue
            if not line or line.startswith("http"):
                continue
            if section == "description":
                current["description"] = line
                section = None
            elif section in {"patient", "doctor"}:
                current[section].append(line)  # type: ignore[index,union-attr]

    doc = emit()
    if doc is not None and (max_docs is None or count < max_docs):
        yield doc


def load_pubmedqa_documents(path: str | Path, max_docs: int | None = None, require_humans: bool = True) -> list[Document]:
    """Load PubMedQA-style records as evidence documents."""

    with Path(path).open(encoding="utf-8") as handle:
        rows = json.load(handle)

    docs: list[Document] = []
    for pmid, row in rows.items():
        meshes = row.get("MESHES", [])
        if require_humans and meshes and "Humans" not in meshes:
            continue
        question = clean_text(row.get("QUESTION", ""))
        contexts = " ".join(clean_text(item) for item in row.get("CONTEXTS", []))
        answer = clean_text(row.get("LONG_ANSWER", ""))
        text = clean_text(f"question: {question} context: {contexts} answer: {answer}")
        if len(text) < 120:
            continue
        docs.append(
            Document(
                source="PubMedQA",
                title=question[:140] or f"PMID {pmid}",
                text=text,
                metadata={"kind": "evidence", "pmid": pmid, "year": row.get("YEAR", ""), "meshes": meshes},
            )
        )
        if max_docs is not None and len(docs) >= max_docs:
            break
    return docs


def save_documents_jsonl(documents: list[Document], path: str | Path) -> None:
    """Save processed retrieval documents as JSONL."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for doc in documents:
            payload = {
                "source": doc.source,
                "title": doc.title,
                "text": doc.text,
                "metadata": doc.metadata,
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def load_documents_jsonl(path: str | Path) -> list[Document]:
    """Load processed retrieval documents from JSONL."""

    docs: list[Document] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            docs.append(
                Document(
                    source=row.get("source", "processed"),
                    title=row.get("title", "processed document"),
                    text=row.get("text", ""),
                    metadata=row.get("metadata", {}),
                )
            )
    return docs


def build_demo_documents(data_dir: str | Path, dialogue_limit: int = 200, pubmed_limit: int = 250) -> list[Document]:
    """Build a small, fast local document index."""

    root = Path(data_dir)
    docs: list[Document] = []
    dialogue_roots = [root / "archive", root / "MedDialog" / "archive"]

    for filename in ["english-train.json", "english-dev.json", "english-test.json"]:
        path = _first_existing(dialogue_root / filename for dialogue_root in dialogue_roots)
        if path.exists():
            docs.extend(load_json_dialogue_documents(path, max_docs=dialogue_limit))

    for filename in ["healthcaremagic_dialogue_4.txt", "icliniq_dialogue.txt"]:
        path = _first_existing(dialogue_root / filename for dialogue_root in dialogue_roots)
        if path.exists():
            docs.extend(iter_txt_dialogue_documents(path, max_docs=max(25, dialogue_limit // 2)))

    pubmed_path = _first_existing(
        [
            root / "archive2" / "ori_pqal.json",
            root / "PubMedQA" / "archive" / "ori_pqal.json",
            root / "archive" / "ori_pqal.json",
        ]
    )
    if pubmed_path.exists():
        docs.extend(load_pubmedqa_documents(pubmed_path, max_docs=pubmed_limit))

    processed = root / "processed" / "demo_documents.jsonl"
    if not docs and processed.exists():
        return load_documents_jsonl(processed)

    reference_path = root / "healthcare_symptom_triage_dataset.csv"
    if not docs and reference_path.exists():
        docs.extend(load_reference_case_documents(reference_path))

    return docs


def load_or_build_demo_documents(data_dir: str | Path, dialogue_limit: int = 200, pubmed_limit: int = 250) -> list[Document]:
    """Use a processed JSONL index when available, otherwise sample raw data."""

    root = Path(data_dir)
    processed = root / "processed" / "demo_documents.jsonl"
    if processed.exists():
        return load_documents_jsonl(processed)
    return build_demo_documents(root, dialogue_limit=dialogue_limit, pubmed_limit=pubmed_limit)


def _is_useful_dialogue(text: str) -> bool:
    lowered = text.lower()
    if len(lowered) < 120:
        return False
    blocked = [
        "would you like to video or text chat",
        "for further information consult",
        "for more information consult",
        "attachment removed",
    ]
    if any(item in lowered for item in blocked) and len(lowered) < 260:
        return False
    return "patient:" in lowered and "doctor:" in lowered


def _first_existing(paths: Iterable[Path]) -> Path:
    paths = list(paths)
    for path in paths:
        if path.exists():
            return path
    return paths[0]
