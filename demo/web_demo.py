from __future__ import annotations

from datetime import datetime, timezone
from dataclasses import replace
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

def load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE pairs without requiring python-dotenv."""

    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file(ROOT / ".env")

from healthcare_agent import PatientCase, TriageResult, TriageSession, build_demo_agent
from healthcare_agent.knowledge.medical_graph import assess_medical_graph, load_medical_graph


AGENT = build_demo_agent(ROOT / "data", dialogue_limit=80, pubmed_limit=80)
SAVED_CASES_PATH = Path(os.getenv("WEB_SAVED_CASES_PATH", str(ROOT / "outputs" / "web_saved_cases.json")))
SESSIONS: dict[str, TriageSession] = {}
ANALYSIS_RESULTS: dict[str, TriageResult] = {}
SESSION_PATIENT_MESSAGES: dict[str, list[str]] = {}
SESSION_NOTICES: dict[str, str] = {}
SESSION_SELECTED_CASE: dict[str, str] = {}
RISK_LABELS = {
    "emergency": "Emergency",
    "urgent": "Urgent",
    "routine": "Routine care",
    "self_care": "Self-care",
    "insufficient_info": "Insufficient information",
}

PRESET_CASES: dict[str, dict[str, object]] = {
    "Chest Pain Emergency": {
        "symptoms": "chest pain for one hour with shortness of breath and sweating",
        "birth_year": 1960,
        "duration": "1 hour",
        "severity": "severe",
        "medical_history": "hypertension",
        "patient_messages": ["Chest pain for one hour with shortness of breath and sweating. The pain is severe and I have hypertension."],
    },
    "Mild Respiratory": {
        "symptoms": "fever and cough for two days with mild runny nose",
        "birth_year": 1992,
        "duration": "2 days",
        "severity": "mild",
        "medical_history": "none",
        "patient_messages": ["Fever and cough for two days with a mild runny nose."],
    },
    "Dizziness Missing Detail": {
        "symptoms": "dizzy",
        "patient_messages": ["I feel a little dizzy."],
    },
    "Moderate Abdominal Pain": {
        "symptoms": "abdominal pain and nausea",
        "birth_year": 1988,
        "duration": "1 day",
        "severity": "moderate",
        "medical_history": "none",
        "patient_messages": ["I have abdominal pain and nausea for one day."],
    },
}


HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Healthcare Symptom Triage Assistant</title>
  <style>
    :root {
      color-scheme: light;
      font-family: Inter, Segoe UI, Arial, sans-serif;
      background: #eef3f1;
      color: #173247;
    }
    * { box-sizing: border-box; }
    body { margin: 0; height: 100vh; overflow: hidden; background: #eef3f1; }
    button, input, textarea, select { font: inherit; }
    button { border: 0; border-radius: 6px; background: #147c73; color: #fff; font-weight: 760; padding: 8px 10px; cursor: pointer; }
    button:hover { background: #0f655e; }
    button.secondary { background: #d7e2e0; color: #173247; }
    button.secondary:hover { background: #c8d6d3; }
    input, textarea, select {
      width: 100%;
      border: 1px solid #bdccc8;
      border-radius: 6px;
      background: #fff;
      color: #173247;
      padding: 7px 8px;
    }
    textarea { resize: vertical; }
    label { display: grid; gap: 5px; color: #3b5965; font-size: 13px; font-weight: 700; }
    h1, h2, h3, p { margin: 0; }
    h1 { font-size: 22px; line-height: 1.12; }
    h2 { font-size: 14px; margin-bottom: 9px; }
    h3 { font-size: 14px; margin-bottom: 8px; }
    ul { margin: 0; padding-left: 19px; }
    li { margin: 6px 0; color: #294b5b; }
    .shell { height: 100vh; display: grid; grid-template-rows: auto minmax(0, 1fr); }
    .topbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding: 12px 18px;
      border-bottom: 1px solid #d4dfdc;
      background: #fff;
    }
    .subtitle { color: #607782; font-size: 13px; margin-top: 3px; }
    .status-pill {
      display: inline-flex;
      align-items: center;
      min-height: 30px;
      padding: 0 11px;
      border-radius: 999px;
      background: #e7f4f2;
      color: #0f655e;
      font-weight: 760;
      white-space: nowrap;
    }
    .top-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }
    .workspace {
      display: grid;
      grid-template-columns: 300px minmax(420px, 1fr);
      gap: 10px;
      padding: 10px;
      height: 100%;
      min-height: 0;
    }
    .sidebar, .chat, .analysis {
      background: #fff;
      border: 1px solid #d4dfdc;
      border-radius: 8px;
      min-width: 0;
    }
    .sidebar { padding: 12px; align-self: stretch; overflow-y: auto; }
    .analysis { padding: 12px; align-self: start; }
    .profile-form { display: grid; gap: 8px; }
    .profile-summary {
      margin-top: 10px;
      padding-top: 10px;
      border-top: 1px solid #e1e9e7;
      color: #3b5965;
      font-size: 13px;
      display: grid;
      gap: 4px;
    }
    .saved-case-form {
      margin-top: 10px;
      padding-top: 10px;
      border-top: 1px solid #e1e9e7;
      display: grid;
      gap: 8px;
    }
    .preset-form {
      margin-top: 10px;
      padding-top: 10px;
      border-top: 1px solid #e1e9e7;
      display: grid;
      gap: 8px;
    }
    .button-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .preset-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .notice { margin-top: 12px; border: 1px solid #cfe2de; border-radius: 6px; background: #f4fbf9; color: #173247; padding: 9px 10px; font-size: 13px; line-height: 1.45; }
    .chat { display: grid; grid-template-rows: auto minmax(0, 1fr) auto; height: 100%; min-height: 0; }
    .chat-header {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: center;
      padding: 10px 12px;
      border-bottom: 1px solid #e1e9e7;
    }
    .chat-title { font-weight: 800; }
    .chat-log {
      padding: 10px 12px;
      overflow-y: scroll;
      overflow-x: hidden;
      min-height: 0;
      scrollbar-gutter: stable;
      display: grid;
      align-content: start;
      gap: 10px;
      background: #f8fbfa;
    }
    .empty-chat {
      color: #607782;
      border: 1px dashed #c9d6d3;
      border-radius: 8px;
      padding: 12px;
      background: #fff;
    }
    .message-row { display: flex; }
    .message-row.user { justify-content: flex-end; }
    .message-row.assistant { justify-content: flex-start; }
    .bubble {
      max-width: min(76%, 640px);
      padding: 9px 11px;
      border-radius: 8px;
      line-height: 1.48;
      border: 1px solid transparent;
    }
    .user .bubble { background: #147c73; color: #fff; }
    .assistant .bubble { background: #fff; color: #173247; border-color: #d4dfdc; }
    .bubble strong { display: block; margin-bottom: 6px; }
    .bubble-section { margin-top: 9px; }
    .bubble-section-title { color: #3b5965; font-weight: 800; margin-bottom: 4px; }
    .bubble-list { margin: 0; padding-left: 18px; }
    .bubble-list li { margin: 3px 0; }
    .bubble-tags { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
    .bubble-tag { display: inline-flex; align-items: center; min-height: 22px; padding: 0 7px; border-radius: 999px; background: #e7f4f2; color: #0f655e; font-size: 12px; font-weight: 760; }
    .bubble-note { color: #607782; font-size: 12px; line-height: 1.45; margin-top: 5px; }
    .composer {
      display: grid;
      gap: 10px;
      padding: 10px 12px;
      border-top: 1px solid #e1e9e7;
      background: #fff;
    }
    .composer-grid { display: grid; grid-template-columns: 1fr 130px 130px; gap: 8px; align-items: end; }
    .composer textarea { min-height: 58px; }
    .composer-actions { display: flex; gap: 10px; justify-content: flex-end; }
    .text-link {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-height: 36px;
      padding: 0 12px;
      border-radius: 6px;
      background: #d7e2e0;
      color: #173247;
      text-decoration: none;
      font-weight: 760;
      white-space: nowrap;
    }
    .text-link:hover { background: #c8d6d3; }
    .risk {
      display: inline-flex;
      align-items: center;
      min-height: 30px;
      padding: 0 11px;
      border-radius: 999px;
      font-weight: 760;
      background: #e7f4f2;
      color: #0f655e;
    }
    .risk.emergency { background: #ffe9e8; color: #a62424; }
    .risk.urgent { background: #fff4d8; color: #7a5100; }
    .analysis-stack { display: grid; gap: 14px; }
    .analysis-block { border-top: 1px solid #e1e9e7; padding-top: 13px; }
    .analysis-block:first-child { border-top: 0; padding-top: 0; }
    .trace { display: grid; gap: 8px; padding-left: 0; list-style: none; }
    .trace li { margin: 0; padding: 9px 10px; border: 1px solid #d4dfdc; border-radius: 6px; background: #f8fbfa; }
    .trace code { color: #0f655e; font-weight: 800; }
    .trace small { display: block; color: #607782; margin-top: 3px; line-height: 1.45; }
    .concept-list { display: grid; gap: 8px; padding-left: 0; list-style: none; }
    .concept-list li { margin: 0; padding: 9px 10px; border: 1px solid #d4dfdc; border-radius: 6px; background: #f8fbfa; }
    .concept-title { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-weight: 800; }
    .concept-pill { display: inline-flex; align-items: center; min-height: 22px; padding: 0 7px; border-radius: 999px; background: #e7f4f2; color: #0f655e; font-size: 12px; font-weight: 760; }
    .concept-meta { display: block; color: #607782; margin-top: 4px; font-size: 12px; line-height: 1.45; }
    .followup-score { color: #607782; font-size: 12px; margin-left: 4px; }
    .safety-note { color: #607782; font-size: 12px; line-height: 1.5; }
    @media (max-width: 1100px) {
      .workspace { grid-template-columns: 280px 1fr; }
    }
    @media (max-width: 760px) {
      body { height: auto; overflow: auto; }
      .shell { height: auto; min-height: 100vh; }
      .topbar { display: block; padding: 12px; }
      .status-pill { margin-top: 10px; }
      .workspace { grid-template-columns: 1fr; padding: 10px; height: auto; }
      .chat { height: 620px; }
      .composer-grid { grid-template-columns: 1fr; }
      .bubble { max-width: 92%; }
    }
  </style>
</head>
<body>
<main class="shell" data-session-id="{session_id}">
  <header class="topbar">
    <div>
      <h1>Healthcare Symptom Triage Assistant</h1>
      <p class="subtitle">Patient profile, symptom dialogue, possible conditions, and safety guidance in one workspace.</p>
    </div>
    <div class="top-actions">
      <a class="text-link" href="/conditions?session_id={session_id}">Condition Search</a>
      <span class="status-pill">Educational support only</span>
    </div>
  </header>

  <section class="workspace">
    <aside class="sidebar">
      <h2>Patient Profile</h2>
      <form class="profile-form" method="post">
        <input type="hidden" name="session_id" value="{session_id}">
        <label>Birth year <input name="birth_year" value="{birth_year}" inputmode="numeric" placeholder="e.g. 1988"></label>
        <label>Gender <input name="gender" value="{gender}" placeholder="Female / Male / Other"></label>
        <label>Major medical history <textarea name="medical_history" placeholder="e.g. hypertension, diabetes, asthma, pregnancy, allergies">{medical_history}</textarea></label>
        <button type="submit" name="action" value="profile">Save Profile</button>
        <button type="submit" name="action" value="new" class="secondary">New Case</button>
      </form>
      {profile_summary}
      {notice}
      <form class="saved-case-form" method="post">
        <input type="hidden" name="session_id" value="{session_id}">
        <input type="hidden" name="birth_year" value="{birth_year}">
        <input type="hidden" name="gender" value="{gender}">
        <input type="hidden" name="duration" value="{duration}">
        <input type="hidden" name="severity" value="{severity}">
        <input type="hidden" name="medical_history" value="{medical_history_plain}">
        <label>Save name <input name="case_name" value="" placeholder="e.g. chest pain emergency test"></label>
        <label>Saved cases
          <select name="saved_case_name">
            {saved_case_options}
          </select>
        </label>
        <div class="button-row">
          <button type="submit" name="action" value="save_case">Save Case</button>
          <button type="submit" name="action" value="load_case" class="secondary">Load Case</button>
        </div>
        <button type="submit" name="action" value="analyze_case">Analyze Current Case</button>
        <button type="submit" name="action" value="delete_case" class="secondary">Delete Selected Case</button>
      </form>
      <form class="preset-form" method="post">
        <input type="hidden" name="session_id" value="{session_id}">
        <h2>Example Cases</h2>
        <div class="preset-grid">
          {preset_buttons}
        </div>
      </form>
    </aside>

    <section class="chat">
      <div class="chat-header">
        <div>
          <div class="chat-title">Symptom Dialogue</div>
          <p class="subtitle">Describe symptoms directly, or answer follow-up questions from the analysis.</p>
        </div>
        {analysis_link}
      </div>
      <div class="chat-log">
        {chat_log}
      </div>
      <form class="composer" method="post">
        <input type="hidden" name="session_id" value="{session_id}">
        <input type="hidden" name="birth_year" value="{birth_year}">
        <input type="hidden" name="gender" value="{gender}">
        <input type="hidden" name="medical_history" value="{medical_history_plain}">
        <div class="composer-grid">
          <label>Add symptoms or answer a follow-up <textarea name="message" placeholder="e.g. chest pain for 1 hour with shortness of breath and sweating."></textarea></label>
          <label>Duration <input name="duration" value="{duration}" placeholder="e.g. 2 days"></label>
          <label>Severity
            <select name="severity">
              {severity_options}
            </select>
          </label>
        </div>
        <div class="composer-actions">
          <button type="submit" name="action" value="chat">Send</button>
        </div>
      </form>
    </section>

  </section>
</main>
<script>
  const root = document.querySelector(".shell");
  const sessionId = root ? root.dataset.sessionId : "";
  function scrollChatToLatest() {
    const log = document.querySelector(".chat-log");
    if (log) {
      log.scrollTop = log.scrollHeight;
    }
  }
  window.addEventListener("load", scrollChatToLatest);
  window.requestAnimationFrame(scrollChatToLatest);
</script>
</body>
</html>
"""


ANALYSIS_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Analysis and Guidance - Healthcare Symptom Triage Assistant</title>
  <style>
    :root { color-scheme: light; font-family: Inter, Segoe UI, Arial, sans-serif; background: #eef3f1; color: #173247; }
    * { box-sizing: border-box; }
    body { margin: 0; background: #eef3f1; }
    h1, h2, h3, p { margin: 0; }
    h1 { font-size: 26px; line-height: 1.12; }
    h2 { font-size: 18px; margin-bottom: 14px; }
    h3 { font-size: 15px; margin-bottom: 8px; }
    ul { margin: 0; padding-left: 19px; }
    li { margin: 6px 0; color: #294b5b; }
    .topbar { display: flex; justify-content: space-between; align-items: center; gap: 16px; padding: 18px 24px; border-bottom: 1px solid #d4dfdc; background: #fff; }
    .subtitle { color: #607782; font-size: 14px; margin-top: 4px; }
    .text-link { display: inline-flex; align-items: center; min-height: 36px; padding: 0 12px; border-radius: 6px; background: #d7e2e0; color: #173247; text-decoration: none; font-weight: 760; white-space: nowrap; }
    .text-link:hover { background: #c8d6d3; }
    .page { max-width: 1120px; margin: 0 auto; padding: 18px 16px 36px; }
    .analysis { background: #fff; border: 1px solid #d4dfdc; border-radius: 8px; padding: 18px; }
    .analysis-stack { display: grid; gap: 14px; }
    .analysis-block { border-top: 1px solid #e1e9e7; padding-top: 13px; }
    .analysis-block:first-child { border-top: 0; padding-top: 0; }
    .risk { display: inline-flex; align-items: center; min-height: 30px; padding: 0 11px; border-radius: 999px; font-weight: 760; background: #e7f4f2; color: #0f655e; }
    .risk.emergency { background: #ffe9e8; color: #a62424; }
    .risk.urgent { background: #fff4d8; color: #7a5100; }
    .concept-list { display: grid; gap: 8px; padding-left: 0; list-style: none; }
    .concept-list li { margin: 0; padding: 9px 10px; border: 1px solid #d4dfdc; border-radius: 6px; background: #f8fbfa; }
    .concept-title { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-weight: 800; }
    .concept-pill { display: inline-flex; align-items: center; min-height: 22px; padding: 0 7px; border-radius: 999px; background: #e7f4f2; color: #0f655e; font-size: 12px; font-weight: 760; }
    .concept-meta { display: block; color: #607782; margin-top: 4px; font-size: 12px; line-height: 1.45; }
    .safety-note { color: #607782; font-size: 12px; line-height: 1.5; }
    @media (max-width: 760px) { .topbar { display: block; padding: 16px; } .text-link { margin-top: 10px; } .page { padding: 10px; } }
  </style>
</head>
<body>
  <header class="topbar">
    <div>
      <h1>Analysis and Guidance</h1>
      <p class="subtitle">Risk level, follow-up questions, possible conditions, and next steps.</p>
    </div>
    <a class="text-link" href="/?session_id={session_id}">Back to Dialogue</a>
  </header>
  <main class="page" data-session-id="{session_id}">
    <section class="analysis">
      {analysis_panel}
    </section>
  </main>
</body>
</html>
"""


CONDITIONS_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Condition Search - Healthcare Symptom Triage Assistant</title>
  <style>
    :root { color-scheme: light; font-family: Inter, Segoe UI, Arial, sans-serif; background: #eef3f1; color: #173247; }
    * { box-sizing: border-box; }
    body { margin: 0; background: #eef3f1; }
    button, input, textarea, select { font: inherit; }
    button { border: 0; border-radius: 6px; background: #147c73; color: #fff; font-weight: 760; padding: 8px 10px; cursor: pointer; }
    button:hover { background: #0f655e; }
    input, textarea, select { width: 100%; border: 1px solid #bdccc8; border-radius: 6px; background: #fff; color: #173247; padding: 8px 9px; }
    textarea { min-height: 92px; resize: vertical; }
    label { display: grid; gap: 5px; color: #3b5965; font-size: 13px; font-weight: 700; }
    h1, h2, h3, p { margin: 0; }
    h1 { font-size: 24px; line-height: 1.12; }
    h2 { font-size: 15px; margin-bottom: 10px; }
    h3 { font-size: 15px; margin-bottom: 6px; }
    ul { margin: 0; padding-left: 19px; }
    li { margin: 5px 0; color: #294b5b; }
    .topbar { display: flex; justify-content: space-between; align-items: center; gap: 16px; padding: 16px 22px; border-bottom: 1px solid #d4dfdc; background: #fff; }
    .subtitle { color: #607782; font-size: 14px; margin-top: 4px; line-height: 1.45; }
    .text-link { display: inline-flex; align-items: center; min-height: 36px; padding: 0 12px; border-radius: 6px; background: #d7e2e0; color: #173247; text-decoration: none; font-weight: 760; white-space: nowrap; }
    .text-link:hover { background: #c8d6d3; }
    .page { display: grid; grid-template-columns: 320px minmax(0, 1fr); gap: 12px; max-width: 1280px; margin: 0 auto; padding: 12px; }
    .panel { background: #fff; border: 1px solid #d4dfdc; border-radius: 8px; padding: 14px; min-width: 0; }
    .query-form { display: grid; gap: 10px; }
    .filter-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .stats { display: grid; gap: 8px; margin-top: 12px; padding-top: 12px; border-top: 1px solid #e1e9e7; }
    .stat { display: flex; justify-content: space-between; gap: 8px; color: #3b5965; font-size: 13px; }
    .stat strong { color: #173247; }
    .results { display: grid; gap: 12px; }
    .section { border-top: 1px solid #e1e9e7; padding-top: 12px; }
    .section:first-child { border-top: 0; padding-top: 0; }
    .condition-grid { display: grid; gap: 10px; }
    .condition-card { border: 1px solid #d4dfdc; border-radius: 8px; background: #f8fbfa; padding: 11px 12px; }
    .condition-title { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; font-weight: 820; }
    .pill { display: inline-flex; align-items: center; min-height: 22px; padding: 0 7px; border-radius: 999px; background: #e7f4f2; color: #0f655e; font-size: 12px; font-weight: 760; }
    .pill.urgent { background: #fff4d8; color: #7a5100; }
    .pill.emergency { background: #ffe9e8; color: #a62424; }
    .meta { display: block; color: #607782; margin-top: 5px; font-size: 12px; line-height: 1.45; }
    .symptom-columns { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 9px; }
    .mini-list { border: 1px solid #e1e9e7; border-radius: 6px; background: #fff; padding: 9px 10px; }
    .mini-list strong { display: block; margin-bottom: 4px; font-size: 13px; color: #3b5965; }
    .empty { color: #607782; border: 1px dashed #c9d6d3; border-radius: 8px; padding: 12px; background: #fff; }
    @media (max-width: 860px) {
      .topbar { display: block; }
      .topbar .text-link { margin-top: 10px; }
      .page { grid-template-columns: 1fr; }
      .symptom-columns { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div>
      <h1>Condition Search</h1>
      <p class="subtitle">Browse conditions, infer related conditions from natural symptom language, or search symptoms by condition.</p>
    </div>
    <a class="text-link" href="/?session_id={session_id}">Back to Symptom Dialogue</a>
  </header>
  <main class="page">
    <aside class="panel">
      <h2>Search</h2>
      <form class="query-form" method="get" action="/conditions">
        <input type="hidden" name="session_id" value="{session_id}">
        <label>Search mode
          <select name="mode">
            {mode_options}
          </select>
        </label>
        <label>Natural-language symptoms or condition name
          <textarea name="q" placeholder="e.g. nausea and diarrhea after leftover seafood / gastroenteritis / chest tightness and trouble breathing">{query}</textarea>
        </label>
        <div class="filter-grid">
          <label>Category
            <select name="category">
              {category_options}
            </select>
          </label>
          <label>Risk
            <select name="risk">
              {risk_options}
            </select>
          </label>
        </div>
        <button type="submit">Search</button>
      </form>
      <div class="stats">
        {summary_cards}
      </div>
    </aside>
    <section class="panel results">
      {symptom_results}
      {condition_results}
    </section>
  </main>
</body>
</html>
"""


def render_list(items: list[str]) -> str:
    if not items:
        return "<ul><li>Not identified yet</li></ul>"
    return "<ul>" + "".join(f"<li>{escape(item)}</li>" for item in items) + "</ul>"


def render_condition_graph_page(session_id: str, query: dict[str, list[str]]) -> bytes:
    mode = query.get("mode", ["symptom"])[0].strip() or "symptom"
    if mode not in {"symptom", "condition", "browse"}:
        mode = "symptom"
    search_text = query.get("q", [""])[0].strip()
    category = query.get("category", [""])[0].strip()
    risk = query.get("risk", [""])[0].strip()
    graph = load_medical_graph()
    values = {
        "session_id": escape(session_id, quote=True),
        "query": escape(search_text),
        "mode_options": render_mode_options(mode),
        "category_options": render_condition_category_options(category),
        "risk_options": render_condition_risk_options(risk),
        "summary_cards": render_graph_summary_cards(),
        "symptom_results": render_symptom_graph_results(search_text) if mode == "symptom" else "",
        "condition_results": render_condition_search_results(mode, search_text, category, risk),
    }
    if mode == "symptom" and not search_text:
        values["symptom_results"] = (
            "<div class='section'><div class='empty'>Enter natural-language symptoms to infer potentially related conditions.</div></div>"
        )
    if not values["condition_results"]:
        values["condition_results"] = render_condition_search_results("browse", "", category, risk, graph=graph)
    body_text = CONDITIONS_HTML
    for key, value in values.items():
        body_text = body_text.replace("{" + key + "}", value)
    return body_text.encode("utf-8")


def render_mode_options(selected: str) -> str:
    options = [
        ("symptom", "Infer Conditions from Symptoms"),
        ("condition", "Search Symptoms by Condition"),
        ("browse", "Browse Condition Library"),
    ]
    return "".join(
        f"<option value='{value}' {'selected' if selected == value else ''}>{label}</option>"
        for value, label in options
    )


def render_condition_category_options(selected: str) -> str:
    graph = load_medical_graph()
    counts: dict[str, int] = {}
    for condition in graph.conditions.values():
        counts[condition.condition_type] = counts.get(condition.condition_type, 0) + 1
    options = ["<option value=''>All categories</option>"]
    for category, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        is_selected = "selected" if selected == category else ""
        options.append(
            f"<option value='{escape(category, quote=True)}' {is_selected}>{escape(format_graph_type(category))} · {count}</option>"
        )
    return "".join(options)


def render_condition_risk_options(selected: str) -> str:
    options = [
        ("", "All risks"),
        ("emergency", "Emergency"),
        ("urgent", "Urgent"),
        ("routine", "Routine care"),
        ("self_care", "Self-care"),
    ]
    return "".join(
        f"<option value='{escape(value, quote=True)}' {'selected' if selected == value else ''}>{escape(label)}</option>"
        for value, label in options
    )


def render_graph_summary_cards() -> str:
    graph = load_medical_graph()
    relation_count = sum(
        1
        for relation in graph.relations
        if relation.source_type == "symptom_expression" and relation.target_type == "condition"
    )
    stats = [
        ("Condition nodes", graph.conditions and len(graph.conditions)),
        ("Symptom expressions", graph.expressions and len(graph.expressions)),
        ("Symptom-condition links", relation_count),
        ("Care actions", graph.care_actions and len(graph.care_actions)),
    ]
    return "".join(f"<div class='stat'><span>{escape(label)}</span><strong>{value}</strong></div>" for label, value in stats)


def render_symptom_graph_results(search_text: str) -> str:
    if not search_text:
        return ""
    assessment = assess_medical_graph(search_text)
    graph = load_medical_graph()
    condition_cards = "".join(
        render_graph_condition_card(score.condition_id, score.to_dict(), graph=graph, include_symptoms=True)
        for score in assessment.condition_scores[:12]
    )
    expression_rows = []
    for state in list(assessment.expression_states.values())[:12]:
        label = expression_label(state.expression_id, graph)
        expression_rows.append(
            "<li>"
            f"{escape(label)}"
            f"<span class='meta'>Matched: {escape(state.matched_text)}; type: {escape(expression_type_label(state.expression_id, graph))}</span>"
            "</li>"
        )
    matched_html = "<ul>" + "".join(expression_rows) + "</ul>" if expression_rows else "<div class='empty'>No symptom matches recognized.</div>"
    follow_up = assessment.follow_up_decision
    follow_up_html = (
        "<div class='mini-list'><strong>Next Useful Question</strong>"
        f"<span class='meta'>{escape(follow_up.stop_reason)}"
        + (f"; next question: {escape(follow_up.next_question)}" if follow_up.next_question else "")
        + "</span></div>"
    )
    if not condition_cards:
        condition_cards = "<div class='empty'>No condition candidates found. Add more symptoms, triggers, duration, or severity.</div>"
    return (
        "<div class='section'>"
        "<h2>Symptom Inference Results</h2>"
        f"<p class='subtitle'>Risk support: {escape(RISK_LABELS.get(assessment.risk_level, assessment.risk_level))}</p>"
        "<div class='symptom-columns'>"
        f"<div class='mini-list'><strong>Recognized Expressions</strong>{matched_html}</div>"
        f"{follow_up_html}"
        "</div>"
        f"<div class='condition-grid'>{condition_cards}</div>"
        "</div>"
    )


def render_condition_search_results(
    mode: str,
    search_text: str,
    category: str,
    risk: str,
    graph=None,
) -> str:
    graph = graph or load_medical_graph()
    rows = matching_conditions(mode, search_text, category, risk, graph)
    title = "Condition Search Results" if mode == "condition" and search_text else "Condition Library"
    if not rows:
        return (
            "<div class='section'>"
            f"<h2>{escape(title)}</h2>"
            "<div class='empty'>No matching conditions. Try a shorter condition name, an English alias, or switch to Infer Conditions from Symptoms.</div>"
            "</div>"
        )
    cards = "".join(render_graph_condition_card(condition_id, None, graph=graph, include_symptoms=True) for condition_id in rows[:60])
    total_note = f"Showing {min(len(rows), 60)} / {len(rows)} items"
    return (
        "<div class='section'>"
        f"<h2>{escape(title)}</h2>"
        f"<p class='subtitle'>{escape(total_note)}</p>"
        f"<div class='condition-grid'>{cards}</div>"
        "</div>"
    )


def matching_conditions(mode: str, search_text: str, category: str, risk: str, graph) -> list[str]:
    normalized_query = normalize_search_text(search_text)
    scored: list[tuple[int, str]] = []
    for condition_id, condition in graph.conditions.items():
        if category and condition.condition_type != category:
            continue
        if risk and condition.baseline_risk != risk:
            continue
        score = 1
        if mode == "condition" and normalized_query:
            score = condition_match_score(normalized_query, condition_id, graph)
            if score <= 0:
                continue
        elif mode == "symptom" and normalized_query:
            score = condition_symptom_match_score(normalized_query, condition_id, graph)
            if score <= 0:
                continue
        scored.append((score, condition_id))
    return [condition_id for _score, condition_id in sorted(scored, key=lambda item: (-item[0], item[1]))]


def condition_match_score(query: str, condition_id: str, graph) -> int:
    condition = graph.conditions[condition_id]
    fields = [condition_id, condition.label, *condition.aliases, condition.condition_type]
    score = 0
    for field in fields:
        score = max(score, text_match_score(query, field))
    for expression_id in [*condition.typical_expressions, *condition.red_flag_expressions]:
        expression = graph.expressions.get(expression_id)
        if expression is None:
            continue
        expression_fields = [expression_id, expression.label, *expression.aliases]
        score = max(score, max(text_match_score(query, field) for field in expression_fields))
    return score


def condition_symptom_match_score(query: str, condition_id: str, graph) -> int:
    condition = graph.conditions[condition_id]
    score = 0
    for expression_id in [*condition.typical_expressions, *condition.red_flag_expressions]:
        expression = graph.expressions.get(expression_id)
        if expression is None:
            continue
        fields = [expression_id, expression.label, expression.body_region, expression.expression_type, *expression.aliases]
        score = max(score, max(text_match_score(query, field) for field in fields))
    return score


def text_match_score(query: str, value: str) -> int:
    normalized = normalize_search_text(value)
    if not query or not normalized:
        return 0
    if query == normalized:
        return 100
    if query in normalized:
        return 80
    query_terms = [term for term in query.replace("_", " ").split() if term]
    if query_terms and all(term in normalized for term in query_terms):
        return 55
    if len(query) >= 2 and any(char in normalized for char in query):
        return 10
    return 0


def render_graph_condition_card(condition_id: str, score: dict[str, object] | None, graph, include_symptoms: bool) -> str:
    condition = graph.conditions.get(condition_id)
    if condition is None:
        return ""
    risk = str(score.get("risk_level") if score else condition.baseline_risk)
    query = urlencode({"mode": "condition", "q": condition_id})
    aliases = ", ".join(condition.aliases[:4])
    source_meta = f"ID: {condition_id}; Category:{format_graph_type(condition.condition_type)}"
    if aliases:
        source_meta += f"; aliases: {aliases}"
    typical = render_expression_list(condition.typical_expressions, graph, limit=8)
    red_flags = render_expression_list(condition.red_flag_expressions, graph, limit=8)
    symptoms_html = (
        "<div class='symptom-columns'>"
        f"<div class='mini-list'><strong>Typical Expressions</strong>{typical}</div>"
        f"<div class='mini-list'><strong>Red Flags</strong>{red_flags}</div>"
        "</div>"
        if include_symptoms
        else ""
    )
    return (
        "<article class='condition-card'>"
        "<div class='condition-title'>"
        f"<a class='text-link' href='/conditions?{escape(query, quote=True)}'>{escape(condition.label)}</a>"
        f"<span class='pill {escape(risk)}'>{escape(RISK_LABELS.get(risk, risk))}</span>"
        f"<span class='pill'>{escape(format_graph_type(condition.condition_type))}</span>"
        "</div>"
        f"<span class='meta'>{escape(source_meta)}</span>"
        f"{symptoms_html}"
        "</article>"
    )


def render_expression_list(expression_ids, graph, limit: int = 8) -> str:
    items = []
    for expression_id in list(expression_ids)[:limit]:
        label = expression_label(expression_id, graph)
        expression = graph.expressions.get(expression_id)
        alias = ""
        if expression is not None and expression.aliases:
            alias = f"<span class='meta'>Aliases: {escape(', '.join(expression.aliases[:4]))}</span>"
        items.append(f"<li>{escape(label)}{alias}</li>")
    if not items:
        return "<ul><li>No records yet</li></ul>"
    return "<ul>" + "".join(items) + "</ul>"


def expression_label(expression_id: str, graph) -> str:
    expression = graph.expressions.get(expression_id)
    return expression.label if expression is not None else expression_id


def expression_type_label(expression_id: str, graph) -> str:
    expression = graph.expressions.get(expression_id)
    if expression is None:
        return "unknown"
    labels = {"symptom": "Symptom", "red_flag_feature": "Red flag", "trigger": "Trigger"}
    return labels.get(expression.expression_type, expression.expression_type)


def format_graph_type(value: str) -> str:
    return value.replace("_", " ")


def normalize_search_text(value: str) -> str:
    return "".join(str(value).strip().lower().split())


def render_profile_summary(session_id: str, session: TriageSession | None) -> str:
    case = None if session is None else session.case
    if case is None:
        return "<div class='profile-summary'><strong>Current Profile</strong><span>No patient information saved yet</span></div>"

    age = "Unknown" if case.effective_age is None else f"{case.effective_age} years old"
    birth_year = "Unknown" if case.birth_year is None else str(case.birth_year)
    gender = case.gender or "Unknown"
    history = case.medical_history or "Not provided"
    symptoms = case.symptoms or "Not provided"
    duration = case.duration or "Not provided"
    severity = case.severity or "Not provided"
    selected = SESSION_SELECTED_CASE.get(session_id, "")
    return (
        "<div class='profile-summary'>"
        "<strong>Current Profile</strong>"
        + (f"<span>Saved case:{escape(selected)}</span>" if selected else "")
        +
        f"<span>Symptoms:{escape(symptoms)}</span>"
        f"<span>Duration:{escape(duration)}</span>"
        f"<span>Severity:{escape(severity)}</span>"
        f"<span>Birth year:{escape(birth_year)}</span>"
        f"<span>Current age: {escape(age)}</span>"
        f"<span>Gender:{escape(gender)}</span>"
        f"<span>History: {escape(history)}</span>"
        "</div>"
    )


def render_analysis_link(session_id: str, session: TriageSession | None) -> str:
    if not session_id or session is None or latest_result_for_session(session_id, session) is None:
        return "<span class='subtitle'>The analysis page is available after the first dialogue turn</span>"
    return f"<a class='text-link' href='/analysis?session_id={escape(session_id, quote=True)}'>Open Analysis</a>"


def latest_result_for_session(session_id: str, session: TriageSession | None) -> TriageResult | None:
    return ANALYSIS_RESULTS.get(session_id) or (None if session is None else session.latest_result)


def render_notice(session_id: str) -> str:
    notice = SESSION_NOTICES.pop(session_id, "")
    if not notice:
        return ""
    return f"<div class='notice'>{escape(notice)}</div>"


def render_preset_buttons() -> str:
    return "".join(
        "<button type='submit' class='secondary' name='preset_name' "
        f"value='{escape(name, quote=True)}'>{escape(name)}</button>"
        for name in PRESET_CASES
    ) + "<input type='hidden' name='action' value='load_preset'>"


def patient_messages_for_saved_case(session_id: str, session: TriageSession) -> list[str]:
    messages = [turn.user_message for turn in session.turns if turn.user_message.strip()]
    if not messages:
        messages = [message for message in SESSION_PATIENT_MESSAGES.get(session_id, []) if message.strip()]
    if not messages and session.case is not None and session.case.combined_text:
        messages.append(session.case.combined_text)
    return messages


def is_duplicate_patient_message(session_id: str, session: TriageSession, message: str) -> bool:
    if session.turns and session.turns[-1].user_message.strip() == message.strip():
        return True
    saved_messages = SESSION_PATIENT_MESSAGES.get(session_id, [])
    return bool(saved_messages and saved_messages[-1].strip() == message.strip())


def load_saved_cases() -> dict[str, dict[str, object]]:
    if not SAVED_CASES_PATH.exists():
        return {}
    try:
        payload = json.loads(SAVED_CASES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {str(key): value for key, value in payload.items() if isinstance(value, dict)}


def write_saved_cases(cases: dict[str, dict[str, object]]) -> None:
    SAVED_CASES_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAVED_CASES_PATH.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")


def render_saved_case_options(selected: str = "") -> str:
    cases = load_saved_cases()
    options = ["<option value=''>Select a saved case</option>"]
    for name in sorted(cases):
        is_selected = "selected" if name == selected else ""
        label = name
        updated_at = cases[name].get("_updated_at") or cases[name].get("_saved_at")
        if isinstance(updated_at, str) and updated_at:
            label = f"{name} · {updated_at[:16].replace('T', ' ')}"
        options.append(f"<option value='{escape(name, quote=True)}' {is_selected}>{escape(label)}</option>")
    return "".join(options)


def render_chat_log(session_id: str, session: TriageSession | None) -> str:
    if session is None or not session.turns:
        historical_messages = SESSION_PATIENT_MESSAGES.get(session_id, [])
        if historical_messages:
            return "".join(render_historical_user_message(message) for message in historical_messages)
        return (
            "<div class='empty-chat'>"
            "Save the patient profile on the left, then enter symptoms below. The assistant will ask follow-ups and update the analysis."
            "</div>"
        )

    rows: list[str] = []
    historical_messages = SESSION_PATIENT_MESSAGES.get(session_id, [])
    historical_count = max(0, len(historical_messages) - len(session.turns))
    for message in historical_messages[:historical_count]:
        rows.append(render_historical_user_message(message))
    for index, turn in enumerate(session.turns):
        is_latest = index == len(session.turns) - 1
        rows.append(
            "<div class='message-row user'>"
            f"<div class='bubble'>{escape(turn.user_message or 'Submitted patient profile')}</div>"
            "</div>"
        )
        rows.append(
            "<div class='message-row assistant'>"
            f"<div class='bubble'>{render_assistant_message(turn.result, live=is_latest)}</div>"
            "</div>"
        )
    return "".join(rows)


def render_historical_user_message(message: str) -> str:
    return (
        "<div class='message-row user'>"
        f"<div class='bubble'>{escape(message)}</div>"
        "</div>"
    )


def render_assistant_message(result, live: bool = False) -> str:
    risk_label = escape(RISK_LABELS.get(result.risk_level, result.risk_level))
    questions = result.follow_up_questions[:3]
    next_steps = result.recommended_next_steps[:2]
    parts = [f"<strong>Risk level: {risk_label}</strong>"]
    understanding = render_dialogue_understanding(result)
    if understanding:
        parts.append(understanding)
    parts.append(render_bubble_section("Recommended Next Steps", next_steps))
    graph_summary = render_medical_graph_bubble(result)
    if graph_summary:
        parts.append(graph_summary)
    closing_summary = getattr(result, "closing_summary", None)
    if closing_summary:
        parts.append(render_bubble_text_section("Current Assessment", closing_summary))
    if questions:
        parts.append(render_bubble_section("I Need to Confirm", questions))
    return "".join(parts)


def render_dialogue_understanding(result) -> str:
    expressions = getattr(result, "patient_expressions", []) or []
    concepts = getattr(result, "matched_concepts", []) or []
    tags: list[str] = []
    for expression in expressions[:3]:
        phrase = str(expression.get("matched_phrase", "")).strip()
        body = str(expression.get("body_region", "")).replace("_", " ").strip()
        sensation = str(expression.get("sensation_type", "")).replace("_", " ").strip()
        if phrase:
            tags.append(f"{phrase} -> {body}/{sensation}")
    for concept in concepts[:3]:
        canonical = str(concept.get("canonical", "")).strip()
        layer = str(concept.get("search_layer", "")).strip()
        if canonical:
            tags.append(f"{canonical} ({layer})")
    if not tags:
        return ""
    rendered_tags = "".join(f"<span class='bubble-tag'>{escape(tag)}</span>" for tag in tags[:5])
    return (
        "<div class='bubble-section'>"
        "<div class='bubble-section-title'>What I Understood</div>"
        f"<div class='bubble-tags'>{rendered_tags}</div>"
        "</div>"
    )


def render_bubble_section(title: str, items: list[str]) -> str:
    if not items:
        items = ["Not identified yet"]
    rows = "".join(f"<li>{escape(clean_sentence(item))}</li>" for item in items)
    return (
        "<div class='bubble-section'>"
        f"<div class='bubble-section-title'>{escape(title)}</div>"
        f"<ul class='bubble-list'>{rows}</ul>"
        "</div>"
    )


def render_bubble_text_section(title: str, text: str) -> str:
    return (
        "<div class='bubble-section'>"
        f"<div class='bubble-section-title'>{escape(title)}</div>"
        f"<p>{escape(text)}</p>"
        "</div>"
    )


def render_medical_graph_bubble(result) -> str:
    graph = getattr(result, "medical_graph", {}) or {}
    if not graph:
        return ""
    risk = str(graph.get("risk_level", "unknown"))
    risk_label = RISK_LABELS.get(risk, risk)
    rows = [f"Related condition risk support: {risk_label}"]
    for condition in _graph_condition_scores(graph)[:2]:
        label = str(condition.get("label") or condition.get("condition_id") or "unknown candidate")
        condition_risk = str(condition.get("risk_level", "unknown"))
        rows.append(f"{label} ({RISK_LABELS.get(condition_risk, condition_risk)})")
    follow_up = graph.get("follow_up_decision", {})
    if isinstance(follow_up, dict) and follow_up.get("next_question"):
        rows.append(f"Next useful question: {follow_up.get('next_question')}")
    actions = _graph_care_actions(graph)
    if actions:
        rows.append(f"Suggested action: {actions[0].get('label', '')}")
    return render_bubble_section("Possible Condition Matches", rows)


def clean_sentence(text: str) -> str:
    return text.strip().rstrip("; ;")


def render_analysis_panel(session_id: str, session: TriageSession | None) -> str:
    result = latest_result_for_session(session_id, session)
    if result is None:
        return (
            "<div class='analysis-stack'>"
            "<p class='safety-note'>After the dialogue starts, this panel shows risk level, follow-up questions, possible conditions, and next steps.</p>"
            "</div>"
        )

    risk_class = escape(result.risk_level)
    risk_label = escape(RISK_LABELS.get(result.risk_level, result.risk_level))
    closing_html = (
        f"<p>{escape(result.closing_summary)}</p>"
        if getattr(result, "closing_summary", None)
        else "<p class='safety-note'>Follow-up answers are still recommended before closing the assessment.</p>"
    )
    graph_html = render_medical_graph_panel(result)
    return f"""
      <div class="analysis-stack">
        <div class="analysis-block"><span class="risk {risk_class}">{risk_label}</span></div>
        <div class="analysis-block"><h3>Current Assessment</h3>{closing_html}</div>
        <div class="analysis-block"><h3>Possible Condition Matches</h3>{graph_html}</div>
        <div class="analysis-block"><h3>Follow-up Questions</h3>{render_list(result.follow_up_questions)}</div>
        <div class="analysis-block"><h3>Possible Care Paths</h3>{render_list(result.possible_conditions)}</div>
        <div class="analysis-block"><h3>Recommended Next Steps</h3>{render_list(result.recommended_next_steps)}</div>
        <div class="analysis-block"><h3>Warning Signs</h3>{render_list(result.red_flags)}</div>
        <p class="safety-note">{escape(result.safety_note)}</p>
      </div>
    """


def render_medical_graph_panel(result) -> str:
    graph = getattr(result, "medical_graph", {}) or {}
    if not graph:
        return "<ul><li>No related condition matches yet</li></ul>"
    if graph.get("error"):
        return "<ul><li>Condition matching is unavailable for this turn</li></ul>"
    rows: list[str] = []
    risk = str(graph.get("risk_level", "unknown"))
    rows.append(f"<li><strong>Risk support</strong><span class='concept-meta'>{escape(RISK_LABELS.get(risk, risk))}</span></li>")
    for condition in _graph_condition_scores(graph)[:5]:
        label = escape(str(condition.get("label") or condition.get("condition_id") or "unknown candidate"))
        condition_risk = str(condition.get("risk_level", "unknown"))
        rows.append(
            "<li>"
            f"{label}"
            f"<span class='concept-meta'>Priority: {escape(RISK_LABELS.get(condition_risk, condition_risk))}</span>"
            "</li>"
        )
    follow_up = graph.get("follow_up_decision", {})
    if isinstance(follow_up, dict):
        next_question = escape(str(follow_up.get("next_question", "") or ""))
        if next_question:
            rows.append(f"<li><strong>Next useful question</strong><span class='concept-meta'>{next_question}</span></li>")
    actions = _graph_care_actions(graph)
    for action in actions[:3]:
        rows.append(f"<li><strong>Suggested action</strong><span class='concept-meta'>{escape(str(action.get('label', '')))}</span></li>")
    return "<ul>" + "".join(rows) + "</ul>"


def _graph_condition_scores(graph: dict) -> list[dict]:
    scores = graph.get("condition_scores", [])
    return [item for item in scores if isinstance(item, dict)]


def _graph_care_actions(graph: dict) -> list[dict]:
    actions = graph.get("care_actions", [])
    return [item for item in actions if isinstance(item, dict)]


def severity_options(selected: str) -> str:
    values = [("", "Unknown"), ("mild", "Mild"), ("moderate", "Moderate"), ("severe", "Severe")]
    return "".join(
        f"<option value='{escape(value)}' {'selected' if value == selected else ''}>{escape(label)}</option>"
        for value, label in values
    )


def get_session(session_id: str) -> tuple[str, TriageSession]:
    if session_id and session_id in SESSIONS:
        SESSION_PATIENT_MESSAGES.setdefault(session_id, [])
        return session_id, SESSIONS[session_id]
    session_id = uuid4().hex
    session = AGENT.start_session()
    SESSIONS[session_id] = session
    SESSION_PATIENT_MESSAGES[session_id] = []
    return session_id, session


def parse_profile_case(form: dict[str, list[str]], existing: PatientCase | None = None) -> PatientCase:
    birth_year_raw = form.get("birth_year", [""])[0].strip()
    birth_year = int(birth_year_raw) if birth_year_raw.isdigit() else None
    age_raw = form.get("age", [""])[0].strip()
    age = int(age_raw) if age_raw.isdigit() else None
    return PatientCase(
        symptoms="" if existing is None else existing.symptoms,
        age=age if age is not None else (None if existing is None else existing.age),
        birth_year=birth_year if birth_year is not None else (None if existing is None else existing.birth_year),
        gender=form.get("gender", [""])[0].strip() or (None if existing is None else existing.gender),
        duration=form.get("duration", [""])[0].strip() or (None if existing is None else existing.duration),
        severity=form.get("severity", [""])[0].strip() or (None if existing is None else existing.severity),
        medical_history=form.get("medical_history", [""])[0].strip() or (None if existing is None else existing.medical_history),
        free_text=None if existing is None else existing.free_text,
    )


def parse_chat_case(form: dict[str, list[str]], session: TriageSession) -> PatientCase:
    message = form.get("message", [""])[0].strip()
    existing = session.case
    profile = parse_profile_case(form, existing=existing)
    has_existing_symptoms = bool(existing and existing.symptoms.strip())
    return PatientCase(
        symptoms="" if has_existing_symptoms else message,
        age=profile.age,
        birth_year=profile.birth_year,
        gender=profile.gender,
        duration=profile.duration,
        severity=profile.severity,
        medical_history=profile.medical_history,
        free_text=message if has_existing_symptoms else None,
    )


def patient_case_from_payload(payload: dict[str, object]) -> PatientCase:
    age = payload.get("age")
    birth_year = payload.get("birth_year")
    return PatientCase(
        symptoms=str(payload.get("symptoms") or ""),
        age=age if isinstance(age, int) else None,
        birth_year=birth_year if isinstance(birth_year, int) else None,
        gender=str(payload["gender"]) if payload.get("gender") else None,
        duration=str(payload["duration"]) if payload.get("duration") else None,
        severity=str(payload["severity"]) if payload.get("severity") else None,
        medical_history=str(payload["medical_history"]) if payload.get("medical_history") else None,
        free_text=str(payload["free_text"]) if payload.get("free_text") else None,
    )


def save_current_case(form: dict[str, list[str]], session: TriageSession, session_id: str = "") -> None:
    current = parse_profile_case(form, existing=session.case)
    if session.case is not None:
        current = PatientCase(
            symptoms=session.case.symptoms,
            age=current.age,
            birth_year=current.birth_year,
            gender=current.gender,
            duration=current.duration or session.case.duration,
            severity=current.severity or session.case.severity,
            medical_history=current.medical_history,
            free_text=session.case.free_text,
        )
    if not current.combined_text:
        if session_id:
            SESSION_NOTICES[session_id] = "There is no case content to save."
        return
    name = form.get("case_name", [""])[0].strip()
    if not name:
        if session_id:
            SESSION_NOTICES[session_id] = "Enter a save name."
        return
    cases = load_saved_cases()
    payload: dict[str, object] = current.to_dict()
    messages = patient_messages_for_saved_case(session_id, session) if session_id else [turn.user_message for turn in session.turns]
    if messages:
        payload["patient_messages"] = messages
    now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    if name in cases and isinstance(cases[name].get("_saved_at"), str):
        payload["_saved_at"] = cases[name]["_saved_at"]
    else:
        payload["_saved_at"] = now
    payload["_updated_at"] = now
    cases[name] = payload
    write_saved_cases(cases)
    if session_id:
        SESSION_SELECTED_CASE[session_id] = name
        SESSION_NOTICES[session_id] = f"Saved case:{name}"


def visible_case_message(case: PatientCase) -> str:
    return case.symptoms or case.free_text or case.combined_text or "Loaded case"


def analyze_current_case(session_id: str, session: TriageSession) -> TriageResult | None:
    if session.case is None or not session.case.combined_text:
        return None
    result = AGENT.run(session.case)
    ANALYSIS_RESULTS[session_id] = result
    session.awaiting_user = result.awaiting_user
    if session.turns:
        session.turns[-1].case = replace(session.case)
        session.turns[-1].result = result
    return result


def load_case_into_session(session_id: str, session: TriageSession, payload: dict[str, object]) -> PatientCase:
    loaded_case = patient_case_from_payload(payload)
    session.case = loaded_case
    session.turns.clear()
    session.awaiting_user = False
    raw_messages = payload.get("patient_messages", [])
    if isinstance(raw_messages, list):
        SESSION_PATIENT_MESSAGES[session_id] = [str(message) for message in raw_messages if str(message).strip()]
    else:
        SESSION_PATIENT_MESSAGES[session_id] = []
    ANALYSIS_RESULTS.pop(session_id, None)
    return loaded_case


def load_named_case(session_id: str, session: TriageSession, name: str) -> None:
    payload = load_saved_cases().get(name)
    if payload is None:
        SESSION_NOTICES[session_id] = "Selected saved case was not found."
        return
    load_case_into_session(session_id, session, payload)
    SESSION_SELECTED_CASE[session_id] = name
    SESSION_NOTICES[session_id] = f"Loaded case:{name}"


def load_preset_case(session_id: str, session: TriageSession, name: str) -> None:
    payload = PRESET_CASES.get(name)
    if payload is None:
        SESSION_NOTICES[session_id] = "Selected preset case was not found."
        return
    load_case_into_session(session_id, session, payload)
    SESSION_SELECTED_CASE.pop(session_id, None)
    SESSION_NOTICES[session_id] = f"Loaded preset case: {name}"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        session_id = query.get("session_id", [""])[0].strip()
        if parsed.path == "/analysis":
            self.respond_analysis(session_id=session_id)
            return
        if parsed.path == "/conditions":
            self.respond_conditions(session_id=session_id, query=query)
            return
        self.respond(session_id=session_id)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        form = parse_qs(self.rfile.read(length).decode("utf-8"))
        action = form.get("action", ["chat"])[0]
        if action == "new":
            self.respond()
            return

        session_id = form.get("session_id", [""])[0].strip()
        session_id, session = get_session(session_id)
        if action == "profile":
            had_result = latest_result_for_session(session_id, session) is not None
            session.case = parse_profile_case(form, existing=session.case)
            ANALYSIS_RESULTS.pop(session_id, None)
            if had_result:
                analyze_current_case(session_id, session)
        elif action == "save_case":
            save_current_case(form, session, session_id=session_id)
        elif action == "load_case":
            name = form.get("saved_case_name", [""])[0].strip()
            load_named_case(session_id, session, name)
        elif action == "load_preset":
            name = form.get("preset_name", [""])[0].strip()
            load_preset_case(session_id, session, name)
        elif action == "analyze_case":
            analyze_current_case(session_id, session)
        elif action == "delete_case":
            name = form.get("saved_case_name", [""])[0].strip()
            cases = load_saved_cases()
            if name in cases:
                del cases[name]
                write_saved_cases(cases)
                SESSION_SELECTED_CASE.pop(session_id, None)
                SESSION_NOTICES[session_id] = f"Deleted case: {name}"
            else:
                SESSION_NOTICES[session_id] = "No case found to delete."
        else:
            message = form.get("message", [""])[0].strip()
            if message:
                if not is_duplicate_patient_message(session_id, session, message):
                    result = session.ask(parse_chat_case(form, session))
                    session.turns[-1].user_message = message
                    SESSION_PATIENT_MESSAGES.setdefault(session_id, []).append(message)
                    ANALYSIS_RESULTS[session_id] = result
        self.respond(session_id=session_id, session=session)

    def respond(self, session_id: str = "", session: TriageSession | None = None) -> None:
        if session is None and session_id:
            session = SESSIONS.get(session_id)
        case = None if session is None else session.case
        values = {
            "session_id": escape(session_id),
            "birth_year": "" if case is None or case.birth_year is None else str(case.birth_year),
            "gender": "" if case is None or case.gender is None else escape(case.gender),
            "duration": "" if case is None or case.duration is None else escape(case.duration),
            "medical_history": "" if case is None or case.medical_history is None else escape(case.medical_history),
            "medical_history_plain": "" if case is None or case.medical_history is None else escape(case.medical_history, quote=True),
            "severity": "" if case is None or case.severity is None else escape(case.severity, quote=True),
            "severity_options": severity_options("" if case is None or case.severity is None else case.severity),
            "profile_summary": render_profile_summary(session_id, session),
            "notice": render_notice(session_id),
            "chat_log": render_chat_log(session_id, session),
            "analysis_link": render_analysis_link(session_id, session),
            "saved_case_options": render_saved_case_options(SESSION_SELECTED_CASE.get(session_id, "")),
            "preset_buttons": render_preset_buttons(),
        }
        body_text = HTML
        for key, value in values.items():
            body_text = body_text.replace("{" + key + "}", value)
        body = body_text.encode("utf-8")
        self._send_html(body)

    def respond_analysis(self, session_id: str = "") -> None:
        session = SESSIONS.get(session_id)
        values = {
            "session_id": escape(session_id, quote=True),
            "analysis_panel": render_analysis_panel(session_id, session),
        }
        body_text = ANALYSIS_HTML
        for key, value in values.items():
            body_text = body_text.replace("{" + key + "}", value)
        body = body_text.encode("utf-8")
        self._send_html(body)

    def respond_conditions(self, session_id: str = "", query: dict[str, list[str]] | None = None) -> None:
        body = render_condition_graph_page(session_id, query or {})
        self._send_html(body)

    def _send_html(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    port = int(os.getenv("WEB_DEMO_PORT", "7860"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Open http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
