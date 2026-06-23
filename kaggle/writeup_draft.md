# Healthcare Symptom Triage Assistant

## Summary

Healthcare Symptom Triage Assistant is a local, browser-based educational triage agent. It helps users organize symptoms, answer follow-up questions, review possible care paths, and identify warning signs that may require urgent or emergency care.

This tool is not a diagnosis and does not replace licensed medical care.

## Problem

Patients often describe symptoms in incomplete, casual language. A useful healthcare assistant should capture the patient profile, preserve context across turns, ask targeted follow-up questions, and surface red flags without pretending to provide a definitive diagnosis.

## Solution

The project implements a local Python triage workflow with:

- patient profile fields for birth year, gender, medical history, duration, and severity
- multi-turn case updates
- symptom normalization and patient-expression matching
- retrieval over bundled medical reference data
- safety rules for urgent and emergency warning signs
- possible condition matching through a small medical graph
- a local web demo for symptom dialogue, condition search, and saved cases

## Architecture

The agent is organized as a Python package under `src/healthcare_agent`.

- `core/agent.py` manages session state and merges new patient input into the current case.
- `core/graph.py` builds the triage workflow.
- `knowledge/` contains retrieval, normalization, fuzzy triage, patient-expression matching, and medical-graph helpers.
- `safety/rules.py` contains data-driven risk rules.
- `demo/web_demo.py` runs the local browser interface.

The bundled data under `data/` provides symptom dictionaries, keyword dictionaries, a lightweight medical graph, and a small triage dataset.

## Demo

Run locally:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python demo\web_demo.py
```

Open:

```text
http://127.0.0.1:7860
```

## Links

- GitHub: https://github.com/Baimo1209/healthcare-symptom-triage-assistant
- Kaggle Notebook: https://www.kaggle.com/code/xiangzheng968/healthcare-triage-demo
- Demo video: https://youtu.be/magigscusjA

## Safety and Limitations

The assistant is educational triage support only. It does not diagnose disease, prescribe treatment, or replace a clinician. Emergency symptoms should be handled by local emergency services or urgent in-person care. The demo uses bundled reference data and does not upload real patient data.

## Future Work

Future improvements could include clinician-reviewed evaluation sets, richer multilingual symptom coverage, stronger medical retrieval validation, a formal safety benchmark, and a hosted read-only demo environment.
