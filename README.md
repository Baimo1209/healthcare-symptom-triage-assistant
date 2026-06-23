# Healthcare Symptom Triage Assistant

A local browser-based symptom triage assistant for educational use. It helps users organize symptoms, answer follow-up questions, review possible care paths, and identify warning signs that may require urgent or emergency care.

This tool is not a diagnosis and does not replace licensed medical care.

## What It Does

- Keeps a patient profile with birth year, gender, medical history, symptoms, duration, and severity.
- Updates the case across multiple conversation turns.
- Understands common negative answers such as `no`, `none`, and `without chest pain or shortness of breath`.
- Refreshes the risk level after each new answer.
- Shows recommended next steps, warning signs, and possible condition matches.
- Includes a condition search page for browsing conditions, searching by condition name, or entering symptom language to find related conditions.

## Run Locally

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

## How To Use

1. Enter patient profile details if available.
2. Describe the main symptoms in plain English.
3. Answer follow-up questions directly in the chat.
4. Review the updated risk level and recommended next steps.
5. Use **Condition Search** to browse related conditions and symptom patterns.

Saved cases are stored locally in `outputs/web_saved_cases.json` when the save feature is used.

## Safety Notice

If symptoms suggest an emergency, seek emergency help immediately. For urgent or worsening symptoms, contact a clinician or urgent care service. The assistant provides educational triage support only.
