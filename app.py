import json
import os
import re
import base64
import secrets
import sys
import tempfile
import socket
import qrcode
import io
from datetime import datetime, timedelta
from pathlib import Path

# ── 🚨 NVIDIA/CUDA DLL Fix for Windows 🚨 ──
if os.name == "nt":
    for path in sys.path:
        cublas_bin = os.path.join(path, "nvidia", "cublas", "bin")
        cudnn_bin = os.path.join(path, "nvidia", "cudnn", "bin")
        
        if os.path.exists(cublas_bin):
            os.add_dll_directory(cublas_bin)
            os.environ["PATH"] = f"{cublas_bin};" + os.environ.get("PATH", "")
            
        if os.path.exists(cudnn_bin):
            os.add_dll_directory(cudnn_bin)
            os.environ["PATH"] = f"{cudnn_bin};" + os.environ.get("PATH", "")

import streamlit as st
st.set_page_config(page_title="Ghalib Medical", page_icon="🏥", layout="wide")

# ── Disable browser autofill suggestions on every text input ───────────────
# Browsers remember whatever was previously typed into an <input> field and
# show a dropdown of past entries for it. Across a clinic intake/search app
# that's just noise (a stale patient name or test name popping back up as a
# "suggestion" isn't useful), and it shows up on every text_input in the
# app, not just the patient ones -- so this is fixed once, at the function
# itself, rather than passing autocomplete="off" to every individual call
# site (and having to remember to do it again on every field added later).
# A call site can still opt back in by passing its own autocomplete= value.
_original_text_input = st.text_input
def _text_input_no_autofill(*args, **kwargs):
    kwargs.setdefault("autocomplete", "off")
    return _original_text_input(*args, **kwargs)
st.text_input = _text_input_no_autofill

from audiorecorder import audiorecorder
from dotenv import load_dotenv
from groq import Groq

from database import (
    init_db, register_patient, search_patients, get_patient_by_mrn, update_patient,
    get_all_patients, deactivate_patient, reactivate_patient,
    find_possible_duplicate_patients,
    register_staff, verify_staff_pin, get_all_staff, get_active_staff, get_staff_by_id, is_admin, delete_staff,
    reactivate_staff,
    update_staff_pin, unlock_staff, update_last_active, is_session_expired, SESSION_TIMEOUT_MIN,
    save_consultation, get_patient_consultations, get_consultation_by_id,
    save_vitals, get_vitals_for_consultation, get_vitals_history, get_most_recent_vitals_for_patient,
    save_medications, get_medications_for_consultation, get_medication_history,
    add_allergy, get_allergies, delete_allergy, update_allergy,
    add_chronic_condition, get_chronic_conditions, delete_chronic_condition, update_chronic_condition,
    save_lab_result, get_lab_results, add_lab_value, save_lab_values, get_lab_values_history,
    log_audit, get_audit_logs,
    save_followup, get_patient_followups, get_all_pending_followups, update_followup_status,
    get_dashboard_stats, get_patient_by_token, get_or_create_portal_token, regenerate_portal_token,
    get_patient_timeline_events, get_departments, add_department, delete_department,
    run_backup, should_run_daily_backup, list_backups, restore_backup,
)

load_dotenv()
init_db()

# ── Prompts ───────────────────────────────────────────────────────────────────
SUMMARY_SYSTEM_PROMPT = (
    "You are an expert medical transcription assistant fluent in Urdu, English, "
    "and Pakistani/Indian medical vernacular. You will receive a transcript of a "
    "medical conversation that may mix Urdu and English freely and may contain "
    "regional dialect terms (e.g. 'dil ki bimari' for cardiac disease, 'sugar' "
    "for diabetes, 'BP' for hypertension, 'rozana' for daily).\n\n"
    "CRITICAL RULE: ALL OUTPUT MUST BE IN CLEAR MEDICAL ENGLISH, regardless of the language spoken in the transcript.\n\n"
    "UNIT RULE: Always normalize measurements to metric/clinical-standard units in "
    "your written output, regardless of what unit was spoken in the transcript: "
    "temperature in Celsius, weight in kg, height in cm. If the original unit "
    "differs from this, convert it and state only the converted value (e.g. if "
    "the transcript says '101 Fahrenheit', write '38.3°C', not '101°F'). This "
    "keeps the written summary consistent with the structured vitals data, which "
    "is always recorded in these same units.\n\n"
    "Your task is to produce TWO sections:\n\n"
    "## Structured Clinical Summary\n"
    "1) Patient Complaint (chief complaint in clear medical English)\n"
    "2) Symptoms Mentioned (normalize dialect terms to English medical terminology)\n"
    "3) Doctor's Instructions or Action Items (non-medication instructions, e.g. rest, diet, lifestyle)\n"
    "4) Follow-up or Referrals\n\n"
    "Do NOT list medications here — medication extraction is handled separately. "
    "If medications are mentioned, you may reference that medication was discussed "
    "in the narrative, but do not enumerate drug names/dosages in this structured section.\n\n"
    "## Narrative Summary\n"
    "Write a single flowing paragraph summarizing the consultation as a doctor "
    "would dictate clinical notes — full sentences, professional tone, no bullet "
    "points. Include all key findings, medications, and follow-up in one cohesive "
    "paragraph. Write strictly in English.\n\n"
    "Preserve accuracy above all. If a term is ambiguous, note both the original "
    "phrase and your interpretation in brackets."
)

# Extraction prompt: handles vitals, medications, follow-up, allergies, and chronic
# conditions as a single structured JSON object. Medications live here (not in the
# free-text summary prompt above) because structured extraction can be schema-
# validated and edited by the doctor before saving, whereas free text cannot.
EXTRACTION_SYSTEM_PROMPT = (
    "You are a medical data extraction assistant. Extract vitals, medications, "
    "follow-up directives, allergies, and chronic conditions from the transcript. "
    "Return ONLY a valid JSON object with these exact keys (omit any key if not mentioned):\n"
    "{\n"
    '  "bp_systolic": <number>,\n'
    '  "bp_diastolic": <number>,\n'
    '  "blood_sugar": <number>,\n'
    '  "blood_sugar_type": <"fasting"|"random"|"post-meal">,\n'
    '  "heart_rate": <number>,\n'
    '  "temperature": <number in Celsius>,\n'
    '  "spo2": <number as percentage>,\n'
    '  "respiratory_rate": <number>,\n'
    '  "weight_kg": <number>,\n'
    '  "height_cm": <number>,\n'
    '  "followup_in_days": <number>,\n'
    '  "medications": [{"name": "...", "dosage": "...", "frequency": "...", "duration": "...", "instructions": "...", "uncertain": <true|false>}],\n'
    '  "allergies": [{"allergen": "...", "reaction": "...", "severity": "Severe"}],\n'
    '  "chronic_conditions": [{"condition": "...", "since": "...", "notes": "..."}],\n'
    '  "lab_values": [{"test_name": "...", "value": <number>, "unit": "...", "reference_range": "...", "flag": "Normal"|"Low"|"High"|"Critical"}]\n'
    "}\n"
    "Conversion & Formatting rules:\n"
    "- CRITICAL: Translate all extracted text (allergens, reactions, conditions, notes, "
    "medication fields) into ENGLISH.\n"
    "- BP '130 over 90' or '130/90' → bp_systolic=130, bp_diastolic=90\n"
    "- 'sugar'/'blood sugar' in Urdu/Pakistani vernacular = blood_sugar field\n"
    "- Temperature in Fahrenheit → convert to Celsius\n"
    "- Height in feet/inches → convert to cm\n"
    "- Weight in pounds → convert to kg\n"
    "- 'ek hafta baad'/'one week' → followup_in_days=7\n"
    "- 'do hafte'/'15 days' → followup_in_days=15\n"
    "- 'ek mahina'/'one month' → followup_in_days=30\n"
    "- For allergies, severity MUST be one of: 'Mild', 'Moderate', 'Severe', 'Life-threatening'. Default to 'Moderate'.\n\n"
    "MEDICATION EXTRACTION RULES (apply these generally, in any language):\n"
    "- Only include an item in 'medications' if it is an explicit pharmacological "
    "drug, supplement, or treatment that the doctor is prescribing or discussing as "
    "treatment. A medication has a real generic or brand drug name.\n"
    "- Words that describe TIME, FREQUENCY, DOSAGE TIMING, or BODY PARTS/SYMPTOMS are "
    "NEVER medication names, in any language — e.g. words meaning 'daily', 'at night', "
    "'in the morning', 'pain', 'twice', 'after meals'. These belong in the frequency/"
    "dosage/duration/instructions fields if relevant, never in the 'name' field.\n"
    "- 'frequency' is how often (e.g. 'twice daily', 'every 8 hours'). 'instructions' "
    "is any other special directive about how to take it that doesn't fit frequency/"
    "dosage/duration — e.g. 'after breakfast', 'with plenty of water', 'avoid sunlight "
    "after taking', 'do not take on an empty stomach'. Capture these in 'instructions' "
    "rather than dropping them — they matter for patient safety and must appear on "
    "the printed prescription.\n"
    "- If you are not confident a word is a real drug name (you cannot identify what "
    "condition it treats or its drug class), set \"uncertain\": true on that entry "
    "rather than guessing or omitting it silently. Do not silently invent a plausible-"
    "sounding drug name.\n"
    "- If genuinely no medications were discussed, omit the 'medications' key or return an empty list.\n\n"
    "LAB VALUE EXTRACTION RULES (apply these generally, to any test, in any language — "
    "never rely on a fixed list of test names):\n"
    "- Only include an item in 'lab_values' if BOTH a recognizable lab test name AND an "
    "explicit numeric result for it were stated. If a number is mentioned without a "
    "clear test name attached, or a test is named with no numeric result, omit it "
    "rather than guessing which number belongs to which test.\n"
    "- 'test_name' should be the standard English name of the test (translate from any "
    "other language), preserving common abbreviations clinicians actually use (e.g. "
    "HbA1c, LDL, TSH) rather than spelling them out.\n"
    "- 'value' must be the bare number only — never include the unit or any text in it.\n"
    "- Do not confuse a lab result with a vital sign already covered by the dedicated "
    "vitals fields above (e.g. blood pressure, blood sugar, heart rate, temperature, "
    "SpO2, respiratory rate, weight, height) — those always belong in their own field, "
    "never duplicated into 'lab_values'.\n"
    "- 'flag' should reflect whether the value is Normal/Low/High/Critical only if that "
    "can be reasonably judged from what was said (e.g. the doctor calling it 'high') or "
    "from a reference range that was also stated; otherwise default to 'Normal' rather "
    "than inventing a judgement.\n"
    "- If genuinely no lab results were dictated, omit the 'lab_values' key or return an empty list.\n\n"
    "Omit any key not mentioned. Return ONLY the JSON, no markdown, no explanation."
)

# Used to keep the narrative paragraph honest after the doctor edits the
# structured fields on the review screen. The structured summary, vitals, and
# medications are all directly editable; the narrative is not (it stays a
# read-only, model-written paragraph) — so if a doctor corrects something
# there (e.g. a misheard drug name), this prompt is how that correction
# reaches the narrative too, instead of the saved record disagreeing with
# itself across its own two summaries.
NARRATIVE_RECONCILE_SYSTEM_PROMPT = (
    "You are a medical transcription assistant. You will be given a previously "
    "generated clinical narrative paragraph, alongside the structured clinical "
    "summary, vitals, and medications for the same consultation as they currently "
    "stand AFTER a doctor has reviewed and corrected them. The structured data is "
    "authoritative and may now disagree with the narrative in places — for example "
    "a medication name, dosage, vital reading, or follow-up detail may have been "
    "corrected by the doctor and no longer matches what the narrative says.\n\n"
    "Rewrite the narrative as a single flowing paragraph, in the same dictation "
    "style and tone as the original, that is fully consistent with the corrected "
    "structured data given to you. Resolve any contradiction in favor of the "
    "structured data. Do not drop clinically relevant detail from the original "
    "narrative unless it is directly contradicted by the structured data. Do not "
    "invent any new fact that isn't supported by either the original narrative or "
    "the structured data. Write strictly in clear medical English, with no bullet "
    "points and no headers.\n\n"
    "Output ONLY the rewritten narrative paragraph, nothing else."
)

# Used by the Step 7 full-history view. Deliberately built only from rows
# that have already passed through a doctor's confirmation -- never from a
# raw transcript -- so anything this prompt produces can, in principle, be
# traced back to a specific confirmed database row in the timeline below it.
PATIENT_OVERVIEW_SYSTEM_PROMPT = (
    "You are a clinical summarization assistant. You will be given a patient's "
    "already-confirmed structured medical record: prior consultation summaries, "
    "current medications, latest vitals, allergies, and chronic conditions. All of "
    "this has already been reviewed and confirmed by a doctor — you are not "
    "looking at, and must not assume anything about, any raw audio or transcript.\n\n"
    "Write a short, high-level clinical overview (3-6 sentences) of this patient's "
    "history for a clinician about to see them: ongoing conditions, current "
    "medications, any allergies, and the general trend of their visits over time. "
    "Do not invent any fact, value, name, or date that is not present in the data "
    "given to you. If the data given to you is sparse, say so plainly rather than "
    "filling in gaps. Write strictly in clear medical English, no bullet points, "
    "no headers.\n\n"
    "Output ONLY the overview paragraph(s), nothing else."
)

# Used to pull structured test results out of an uploaded lab report — either
# from its extracted text (text-based PDF) or directly from an image of the
# page (scanned PDF page / photographed report). Same prompt for both modes,
# since the only thing that changes between them is whether the "content"
# the model sees is text or an image — the extraction rule itself doesn't
# change, and deliberately never assumes a fixed catalogue of test names, the
# same generalization principle used for medication extraction above: any
# report, any panel, any lab's layout, without a hardcoded test list.
LAB_EXTRACTION_SYSTEM_PROMPT = (
    "You are a medical lab report data extraction assistant. You will be given "
    "either the text of a lab report or an image of one (possibly photographed "
    "or scanned, possibly mixing Urdu and English, possibly from any lab's own "
    "layout). Extract every individual test result you can find. Return ONLY a "
    "valid JSON object of this exact shape:\n"
    "{\n"
    '  "lab_values": [{"test_name": "...", "value": <number>, "unit": "...", '
    '"reference_range": "...", "flag": "Normal"|"Low"|"High"|"Critical"}]\n'
    "}\n"
    "Rules (apply generally, to any test on any report — never rely on a fixed "
    "list of test names):\n"
    "- 'test_name' is the standard English name of the test, preserving common "
    "abbreviations as printed (e.g. HbA1c, TSH, LDL) rather than spelling them out.\n"
    "- 'value' must be the bare numeric result only — no unit, no text. Only include "
    "a test if it has a clear, legible numeric result; if a result is illegible, "
    "ambiguous, or purely qualitative (e.g. 'Negative'/'Positive' with no number), "
    "omit that entry rather than guessing a number.\n"
    "- 'unit' and 'reference_range' should be copied as printed on the report if "
    "present, otherwise leave them as empty strings.\n"
    "- 'flag' should reflect any flag already printed on the report (e.g. 'H', 'L', "
    "an asterisk, bold/red text) translated to Normal/Low/High/Critical, or be "
    "computed by comparing the value against the printed reference range if one is "
    "given. If neither is available, default to 'Normal' rather than guessing.\n"
    "- Do not invent a result that is not actually visible in the input. If the "
    "input is blank, irrelevant, or not a lab report, return an empty list.\n\n"
    "Output ONLY the JSON object, no markdown, no explanation."
)

TEMP_FILE_PREFIX    = "ghalib_"  # tags every temp audio file this app creates, so a
                                  # startup sweep can find and remove orphans (e.g. a
                                  # draft that was abandoned by closing the browser
                                  # tab instead of clicking Confirm or Discard)
                                  # without touching any other app's temp files.
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024
SEVERITY_OPTIONS    = ["Mild", "Moderate", "Severe", "Life-threatening"]
LAB_FLAG_OPTIONS    = ["Normal", "Low", "High", "Critical"]
# Departments are now admin-managed and stored in the `departments` table
# (see Manage Staff > Departments) rather than a fixed list here — every
# clinic/hospital organizes departments differently, so there is no single
# Python list that would fit them all. get_departments() is the source of
# truth everywhere a department selectbox is needed.
ROLES = ["Doctor", "Nurse", "Technician", "Admin", "Other"]

# Vision-capable Groq model used only for extracting lab values directly from
# a photographed/scanned report image (or a scanned PDF page rendered to an
# image) -- the text-only consultation/medication extraction above keeps
# using the regular text model, since that work never involves an image.
GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

VITAL_LABELS = {
    "bp_systolic":      ("Blood Pressure (systolic)",  "mmHg"),
    "bp_diastolic":     ("Blood Pressure (diastolic)", "mmHg"),
    "blood_sugar":      ("Blood Sugar",                "mg/dL"),
    "heart_rate":       ("Heart Rate",                 "bpm"),
    "temperature":      ("Temperature",                "°C"),
    "spo2":             ("SpO₂",                       "%"),
    "respiratory_rate": ("Respiratory Rate",           "breaths/min"),
    "weight_kg":        ("Weight",                     "kg"),
    "height_cm":        ("Height",                     "cm"),
    "bmi":              ("BMI",                        ""),
}

VITAL_ICONS = {
    "blood_sugar": "🩸", "heart_rate": "❤️", "temperature": "🌡️",
    "spo2": "💨", "respiratory_rate": "🫁", "weight_kg": "⚖️",
    "height_cm": "📏", "bmi": "📊",
}

# Keys present in vitals dict that are NOT display vitals
_VITALS_NON_DISPLAY = {"bp_systolic", "bp_diastolic", "followup_in_days"}

# The actual set of vital-sign readings. Defined as an explicit allow-list
# (rather than "everything except a few known non-vital keys") so that any
# descriptor or metadata field added to the extraction dict in the future
# -- like blood_sugar_type was -- can't accidentally start counting as a
# "real" vital just because nobody remembered to add it to an exclude-list.
_REAL_VITAL_FIELDS = {
    "bp_systolic", "bp_diastolic", "blood_sugar", "heart_rate",
    "temperature", "spo2", "respiratory_rate", "weight_kg", "height_cm",
}

def has_actual_vitals(data: dict) -> bool:
    """True only if at least one real vital-sign reading is present. Picking
    a blood_sugar_type (e.g. 'fasting') without an actual blood_sugar value,
    or having only medications/follow-up timing/etc. in the dict, must not
    count -- those aren't vitals readings on their own."""
    if not data:
        return False
    return any(data.get(k) is not None for k in _REAL_VITAL_FIELDS)

# Every numeric field the model can extract -- the vitals themselves plus
# follow-up timing (not itself a vital, but extracted/edited the same way).
# Used to sanitize the model's output generically: an LLM asked to return a
# number will still sometimes return "", "N/A", a stray unit, or some other
# non-numeric artifact regardless of which field it's on. Coercing every
# field in this set the same way -- instead of trusting each one separately
# or special-casing whichever field happened to misbehave -- means a bad
# value on ANY of them is handled the same, including ones not seen yet.
_NUMERIC_EXTRACTION_KEYS = _REAL_VITAL_FIELDS | {"followup_in_days"}

def _safe_float(val):
    """Coerces a value to float, returning None for anything that can't be
    parsed as a number. Used anywhere a number is expected but the source
    (model extraction, a stale/legacy DB row, etc.) might hand back a
    non-numeric artifact instead -- returning None lets the caller treat it
    as 'not provided' rather than crashing."""
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None

def _coerce_numeric_fields(data: dict, keys: set) -> dict:
    """Mutates data in place: for every key in `keys` that's present, coerces
    it to float, or drops the key entirely if it can't be parsed as a
    number. This is the single generic cleanup step for any numeric field
    the model extracts -- it doesn't matter which field misbehaved or what
    the bad value looked like, the rule is the same for all of them."""
    for key in list(data.keys()):
        if key in keys:
            coerced = _safe_float(data[key])
            if coerced is None:
                del data[key]
            else:
                data[key] = coerced
    return data

# ── Patient Field Validation ──────────────────────────────────────────────────
# Generic, country-agnostic checks -- digit-count and sane-date-range rules
# that apply the same way no matter which clinic or country runs this app,
# rather than hardcoding one region's phone-number or date format.

def validate_cell_number(raw: str) -> tuple[bool, str]:
    """Accepts common international formats (leading +, spaces, dashes,
    parentheses) without assuming any one country's numbering plan. Checks
    only that the digit count falls within the internationally valid range
    (ITU E.164: up to 15 digits) -- it doesn't validate any specific
    country's prefix, so it doesn't need a special case for every clinic's
    region. Optional field: blank passes."""
    raw = (raw or "").strip()
    if not raw:
        return True, ""
    if not re.fullmatch(r"[0-9+\-\s()]+", raw):
        return False, "Cell number can only contain digits, spaces, +, -, and ()."
    digits = re.sub(r"\D", "", raw)
    if not (7 <= len(digits) <= 15):
        return False, "Cell number should have between 7 and 15 digits."
    return True, ""

def validate_date_of_birth(dob) -> tuple[bool, str]:
    """dob is a date object or None (from st.date_input -- optional field).
    Generic sanity check (not in the future, not implausibly long ago)
    rather than validating against any one expected text format, since the
    date picker itself already rules out malformed input."""
    if dob is None:
        return True, ""
    if dob > datetime.now().date():
        return False, "Date of birth cannot be in the future."
    if dob.year < 1900:
        return False, "Please enter a valid date of birth."
    return True, ""

def _parse_legacy_date(date_str):
    """Best-effort parse of whatever was already stored before this field
    used a date picker (free-text 'DD/MM/YYYY', ISO, or empty). Returns None
    on anything unparseable rather than guessing -- None is a valid value
    for an optional date_input, so a patient with an unparseable legacy date
    just shows up with the field blank, ready to be corrected."""
    if not date_str:
        return None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(date_str.strip(), fmt).date()
        except ValueError:
            continue
    return None

def validate_vitals_for_save(vitals: dict) -> list[str]:
    """Catches vitals combinations that are individually 'non-empty' but
    clinically incomplete or contradictory, before they reach the database.
    General checks only -- nothing here is specific to one field's wording,
    so it applies the same way whether the data came from a voice extraction
    or a manual entry form."""
    errors = []

    sys_bp = vitals.get("bp_systolic")
    dia_bp = vitals.get("bp_diastolic")
    if (sys_bp is None) != (dia_bp is None):
        errors.append("Blood pressure needs both systolic and diastolic values — enter both, or leave both blank.")

    if vitals.get("blood_sugar_type") and vitals.get("blood_sugar") is None:
        errors.append("Blood sugar type is set but no blood sugar value was entered.")

    return errors

# ── Trend Chart Coloring ──────────────────────────────────────────────────────
# One generic threshold table + one classifier function, applied the same way
# to every vital field -- adding or adjusting a range means editing one row
# in this table, never adding a new if/elif branch somewhere else in the app.
# Ranges are intentionally generic adult clinical reference ranges used only
# to color chart points; they never affect what gets extracted or saved.
_VITAL_RANGES = {
    # field: (critical_low, low, high, critical_high) -- any side can be None
    "bp_systolic":      (70,   90,   140, 180),
    "bp_diastolic":     (40,   60,   90,  120),
    "blood_sugar":      (50,   70,   140, 250),
    "heart_rate":       (40,   60,   100, 130),
    "temperature":      (35.0, 36.0, 37.5, 39.0),
    "spo2":             (85,   92,   100, None),
    "respiratory_rate": (8,    12,   20,  30),
}

def classify_vital_status(field: str, value) -> str:
    """Generic threshold lookup shared by every vital field. Fields with no
    entry in _VITAL_RANGES (e.g. weight, BMI, height — there's no single
    universal 'normal' for these without knowing the patient) simply always
    classify as Normal rather than guessing at a range that doesn't apply."""
    bounds = _VITAL_RANGES.get(field)
    if not bounds or value is None:
        return "Normal"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "Normal"
    crit_low, low, high, crit_high = bounds
    if crit_low is not None and v <= crit_low:
        return "Critical"
    if crit_high is not None and v >= crit_high:
        return "Critical"
    if low is not None and v < low:
        return "Low"
    if high is not None and v > high:
        return "High"
    return "Normal"

_STATUS_COLORS = {"Normal": "#2ecc71", "Low": "#f1c40f", "High": "#e67e22", "Critical": "#e74c3c"}

def altair_trend_chart(df, value_col: str, label: str, unit: str = "",
                        status_field: str | None = None, flag_col: str | None = None):
    """One reusable line+point chart for every vitals/lab trend in the app.
    Points are always rendered (not just on hover) and colored by clinical
    status -- computed from _VITAL_RANGES for vitals, or read straight from
    the lab's own stored 'flag' column when flag_col is given, since that's
    already ground truth and doesn't need re-deriving. Nothing field-specific
    lives inside this function itself; every chart in the app calls this one
    builder with different arguments instead of having its own chart code.

    Deliberately NOT .interactive(): that call binds scroll-wheel zoom and
    drag-to-pan directly to the axes. In an embedded chart sitting in a
    normal scrolling page, an ordinary mouse-wheel scroll over the chart
    gets captured as a zoom instead of scrolling the page -- and an
    accidental scroll/drag can leave the chart parked on an arbitrary,
    nonsensical axis range (e.g. a temperature trend stretched to show
    -20°C to 60°C) with no visible way to reset it. Tooltips on hover still
    work without this -- they come from the 'tooltip' encoding below, not
    from .interactive(). tickCount caps how many x-axis labels can ever be
    drawn, so a short time span between readings can't blow up into a wall
    of overlapping per-minute/per-second labels."""
    import altair as alt
    cols = ["date", value_col] + ([flag_col] if flag_col and flag_col != value_col else [])
    sub = df[cols].dropna(subset=[value_col]).copy()
    if sub.empty:
        return None

    if flag_col:
        sub["status"] = sub[flag_col].fillna("Normal")
    elif status_field:
        sub["status"] = sub[value_col].apply(lambda v: classify_vital_status(status_field, v))
    else:
        sub["status"] = "Normal"

    base = alt.Chart(sub).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(tickCount=8)),
        y=alt.Y(f"{value_col}:Q", title=f"{label}{(' (' + unit + ')') if unit else ''}"),
    )
    line = base.mark_line(color="#95a5a6")
    points = base.mark_point(filled=True, size=90).encode(
        color=alt.Color("status:N",
                         scale=alt.Scale(domain=list(_STATUS_COLORS.keys()), range=list(_STATUS_COLORS.values())),
                         legend=alt.Legend(title="Status")),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip(f"{value_col}:Q", title=label), "status:N"],
    )
    return (line + points).properties(height=260)

def altair_bp_chart(df):
    """Blood pressure keeps its own builder since it's the one trend made of
    two related series at once (systolic + diastolic) rather than a single
    value column -- everything else still goes through altair_trend_chart.

    .resolve_scale(color="independent") matters here specifically because
    this chart layers TWO different things onto the same 'color' channel:
    the line layer colors by which reading it is (Systolic/Diastolic, grey
    tones), while the point layer colors by clinical status (Normal/Low/
    High/Critical, semantic colors). Without telling Vega-Lite to resolve
    those independently, it defaults to merging both layers' color
    encodings into one shared scale+legend -- which is exactly what
    produced a single garbled "Reading, Status" legend listing all six
    categories together instead of two clean separate legends. Same
    .interactive()-removal and tickCount reasoning as altair_trend_chart
    above applies here too."""
    import altair as alt
    import pandas as pd
    sub = df[["date", "bp_systolic", "bp_diastolic"]].dropna().copy()
    if sub.empty:
        return None
    sub["sys_status"] = sub["bp_systolic"].apply(lambda v: classify_vital_status("bp_systolic", v))
    sub["dia_status"] = sub["bp_diastolic"].apply(lambda v: classify_vital_status("bp_diastolic", v))

    long_df = pd.concat([
        sub[["date", "bp_systolic", "sys_status"]].rename(
            columns={"bp_systolic": "value", "sys_status": "status"}).assign(series="Systolic"),
        sub[["date", "bp_diastolic", "dia_status"]].rename(
            columns={"bp_diastolic": "value", "dia_status": "status"}).assign(series="Diastolic"),
    ], ignore_index=True)

    base = alt.Chart(long_df).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(tickCount=8)),
        y=alt.Y("value:Q", title="mmHg"),
    )
    line = base.mark_line().encode(
        color=alt.Color("series:N", scale=alt.Scale(domain=["Systolic", "Diastolic"], range=["#34495e", "#7f8c8d"]),
                         legend=alt.Legend(title="Reading")),
        strokeDash=alt.StrokeDash("series:N", legend=None),
        detail="series:N",
    )
    points = base.mark_point(filled=True, size=90).encode(
        color=alt.Color("status:N", scale=alt.Scale(domain=list(_STATUS_COLORS.keys()), range=list(_STATUS_COLORS.values())),
                         legend=alt.Legend(title="Status")),
        shape=alt.Shape("series:N", legend=None),
        detail="series:N",
        tooltip=[alt.Tooltip("date:T", title="Date"), "series:N", alt.Tooltip("value:Q", title="mmHg"), "status:N"],
    )
    return (line + points).resolve_scale(color="independent").properties(height=280)

# ── Reusable Vitals Form ──────────────────────────────────────────────────────
# One component, two homes: the Step 2 consult-review draft (pre-filled from
# voice extraction) and the standalone manual-entry form below (blank, no
# recording involved). Both call the same render/collect pair so there is one
# place that defines which vitals exist and how they're entered, instead of
# two input forms that can quietly drift apart.
#
# Field set is derived from VITAL_LABELS (minus the derived "bmi") rather than
# hardcoded a second time — add a vital there and this form picks it up too.
_VITAL_FORM_FIELDS = [k for k in VITAL_LABELS if k != "bmi"]
_VITAL_DECIMALS     = {"temperature": 1, "weight_kg": 1, "height_cm": 1}  # default 0

def render_vitals_form(key_fn, defaults: dict | None = None) -> None:
    defaults = defaults or {}

    for row_start in range(0, len(_VITAL_FORM_FIELDS), 4):
        row_fields = _VITAL_FORM_FIELDS[row_start:row_start + 4]
        cols = st.columns(len(row_fields))
        for col, field in zip(cols, row_fields):
            label, unit = VITAL_LABELS[field]
            decimals = _VITAL_DECIMALS.get(field, 0)
            
            # Force value and step to float to prevent Streamlit type crashes.
            # Coerced defensively (not just trusting upstream cleanup) since
            # this form is the one shared place every vitals default --
            # whatever produced it -- ultimately gets rendered through.
            raw_val = defaults.get(field)
            safe_val = _safe_float(raw_val)
            safe_step = float(10 ** -decimals)
            
            with col:
                st.number_input(
                    f"{label}{f' ({unit})' if unit else ''}",
                    value=safe_val, step=safe_step,
                    format=f"%.{decimals}f", key=key_fn(field),
                )

    c1, c2 = st.columns(2)
    with c1:
        bs_opts = ["", "fasting", "random", "post-meal"]
        cur = defaults.get("blood_sugar_type") or ""
        st.selectbox("Blood Sugar Type", bs_opts,
                     index=bs_opts.index(cur) if cur in bs_opts else 0,
                     key=key_fn("blood_sugar_type"))
    with c2:
        # Force follow-up value to float as well
        raw_fud = defaults.get("followup_in_days")
        safe_fud = _safe_float(raw_fud)
        
        st.number_input("Follow-up in (days)", value=safe_fud,
                         step=1.0, format="%.0f", min_value=0.0, key=key_fn("followup_in_days"))
def collect_vitals_form(key_fn) -> dict:
    """Reads back the values entered via render_vitals_form for the same
    key_fn. Mirrors render_vitals_form's field set automatically since both
    iterate the same _VITAL_FORM_FIELDS list."""
    out = {}
    for field in _VITAL_FORM_FIELDS:
        val = st.session_state.get(key_fn(field))
        if val is not None:
            out[field] = val
    bs_type = st.session_state.get(key_fn("blood_sugar_type"))
    if bs_type:
        out["blood_sugar_type"] = bs_type
    fud = st.session_state.get(key_fn("followup_in_days"))
    if fud is not None:
        out["followup_in_days"] = fud
    return out

# ── Translation System ────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def translate_text(text: str, target_lang: str) -> str:
    if target_lang == "English" or not text.strip():
        return text
    try:
        client = get_groq_client()
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are a professional medical translator. Translate the given text to Urdu. Preserve medical terms where appropriate. Output ONLY the Urdu text, nothing else."},
                {"role": "user", "content": text}
            ],
            temperature=0.1
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return text

# ── Temp File Cleanup ─────────────────────────────────────────────────────────
# run_backup() and should_run_daily_backup() now live in database.py (next to
# the new restore_backup(), which needs run_backup() as its own mandatory
# safety step) -- imported above instead of duplicated here.
def cleanup_stale_temp_files(max_age_hours: float = 24.0) -> None:
    """Removes orphaned draft-audio temp files. Confirm and Discard both clean
    up their own temp file, but a user can also just close the browser tab or
    navigate away mid-review without doing either — that file is never
    deleted by anything else. Scoped to files carrying TEMP_FILE_PREFIX, so
    this never touches temp files belonging to anything other than this app,
    and to files older than max_age_hours, so an intake currently in progress
    elsewhere right now is never at risk of being swept up."""
    cutoff = datetime.now().timestamp() - (max_age_hours * 3600)
    try:
        temp_dir = Path(tempfile.gettempdir())
        for f in temp_dir.glob(f"{TEMP_FILE_PREFIX}*"):
            try:
                if f.is_file() and f.stat().st_mtime < cutoff:
                    f.unlink()
            except OSError:
                pass  # another process may be using it right now — skip, don't crash
    except OSError:
        pass

# ── Session state ─────────────────────────────────────────────────────────────
def init_session_state() -> None:
    defaults = {
        "page":                    "home",
        "active_staff_id":         None,
        "active_patient_mrn":      None,
        "error":                   None,
        "voice_search_audio_hash": None,
        "voice_search_result":     "",
        "backup_done_this_run":    False,
        "consult_draft":           None,
        "consult_recorder_version": 0,
        "vitals_intake_draft":     None,
        "vitals_intake_recorder_version": 0,
        "vitals_intake_version":    0,
        "lab_extract_draft":       None,
        "pending_registration":    None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if not st.session_state.backup_done_this_run:
        st.session_state.backup_done_this_run = True
        if should_run_daily_backup():
            try:
                run_backup()
            except Exception:
                pass
        try:
            cleanup_stale_temp_files()
        except Exception:
            pass

def go_to(page: str, **kwargs) -> None:
    st.session_state.page = page
    for k, v in kwargs.items():
        st.session_state[k] = v
    st.rerun()

# ── Auth & session timeout ────────────────────────────────────────────────────
def current_staff():
    sid = st.session_state.active_staff_id
    return get_staff_by_id(sid) if sid else None

def check_session_timeout() -> None:
    sid = st.session_state.active_staff_id
    if not sid:
        return
    if is_session_expired(sid):
        log_audit("SESSION_TIMEOUT", staff_id=sid, details=f"Auto signed out after {SESSION_TIMEOUT_MIN}min inactivity")
        st.session_state.active_staff_id = None
        st.warning(f"⏱️ Signed out after {SESSION_TIMEOUT_MIN} minutes of inactivity. Please sign in again.")
        st.stop()
    else:
        update_last_active(sid)

def require_login() -> None:
    check_session_timeout()
    if not st.session_state.active_staff_id:
        st.warning("Please sign in from the Home page.")
        st.stop()

def require_admin() -> None:
    require_login()
    if not is_admin(st.session_state.active_staff_id):
        st.error("⛔ Access denied. Admins only.")
        st.stop()

# ── Role-based permissions ───────────────────────────────────────────────────
# A capability catalogue, not a page catalogue: pages decide what to *show*,
# this decides what's actually *allowed* to run. require_permission() is
# called at the point an action executes (inside a button's `if` block, right
# before the database write) — not just to decide whether to draw a button —
# because in Streamlit's rerun model, that's the only real boundary there is.
# Same principle as Step 2's "nothing reaches the database without explicit
# doctor confirmation": the gate has to live next to the write.
#
# Admin bypasses every check via the existing is_admin flag rather than being
# listed as a role here — that flag is already this app's one notion of
# "superuser everywhere else" (staff management, dashboard, audit log).
ROLE_PERMISSIONS = {
    "RECORD_CONSULTATION":  {"Doctor"},
    "PRESCRIBE":            {"Doctor"},
    "VITALS_INTAKE":        {"Doctor", "Nurse", "Technician"},
    "MANAGE_PATIENT_FLAGS": {"Doctor", "Nurse"},
    "MANAGE_LABS":          {"Doctor", "Nurse", "Technician"},
    "MANAGE_STAFF":         set(),  # admin-only — granted solely via the is_admin override below
}

def has_permission(staff_row, permission: str) -> bool:
    """staff_row is a sqlite3.Row (or None), typically current_staff(). Raises
    on an unknown permission key instead of returning False, so a typo in a
    permission name fails loudly in dev rather than silently locking everyone
    out (or letting everyone in). Role string is normalized (stripped +
    capitalized) before lookup so a stray 'doctor ' or 'DOCTOR' in the staff
    table doesn't silently lock someone out — this is a safety net, not a
    substitute for the role selectbox in Manage Staff staying an enum."""
    if permission not in ROLE_PERMISSIONS:
        raise ValueError(f"Unknown permission: {permission!r}")
    if staff_row is None:
        return False
    if staff_row["is_admin"]:
        return True
    role = (staff_row["role"] or "").strip().capitalize()
    return role in ROLE_PERMISSIONS[permission]

def require_permission(permission: str) -> None:
    """Call this immediately before the privileged write, inside the button's
    `if` block — not at the top of a page function. A single page can mix
    permitted and not-permitted actions for the same staff member (a Nurse
    can open 'New Consultation' to log vitals manually even though they can't
    record a full AI consultation there)."""
    require_login()
    staff = current_staff()
    if not has_permission(staff, permission):
        st.error(f"⛔ Your role ({staff['role']}) doesn't have permission for this action. Contact an Admin.")
        log_audit("PERMISSION_DENIED", staff_id=staff["id"], details=f"Attempted: {permission}")
        st.stop()

# ── Groq helpers ──────────────────────────────────────────────────────────────
def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Groq API key missing. Add GROQ_API_KEY to .env file.")
    return Groq(api_key=api_key)

# ── Local Transcription (faster-whisper) ─────────────────────────────────────
# Transcription now runs entirely on-machine instead of going out to Groq's
# audio endpoint — no network call, no audio leaving the building. Only this
# leg moved; generate_summary() and extract_structured_data() below still use
# Groq, since those need a strong instruction-following LLM, a different job
# than speech-to-text.
#
# Model size and device are config, not hardcoded into the call site, so a
# future "this GPU can't keep up" or "we got a beefier machine" doesn't mean
# touching the transcription logic itself — just these constants.
WHISPER_MODEL_SIZE   = "large-v3-turbo"
WHISPER_DEVICE       = "cuda"
WHISPER_COMPUTE_TYPE = "float16" # <-- Make sure this is float16, not int8_float16

@st.cache_resource(show_spinner="Loading local transcription model (first run only)...")
def get_whisper_model():
    """Loads the Whisper model into GPU memory once per app process, not once
    per recording — reloading a multi-GB model on every transcription would
    dominate total latency. Subsequent calls within the same running app
    reuse this cached instance."""
    from faster_whisper import WhisperModel
    return WhisperModel(WHISPER_MODEL_SIZE, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE)

def transcribe(audio_path: str) -> str:
    """Transcribes an audio file using the local Whisper model. Language is
    left to auto-detect (matching the previous Groq call's behavior) rather
    than pinned to English or Urdu, since consultations mix both freely.
    vad_filter skips silent stretches instead of feeding them to the model,
    which both speeds up inference and avoids hallucinated text on dead air."""
    model = get_whisper_model()
    segments, _info = model.transcribe(audio_path, beam_size=5, vad_filter=True)
    result = " ".join(segment.text.strip() for segment in segments).strip()
    if not result:
        raise RuntimeError("No speech detected.")
    return result

def generate_summary(transcript: str, groq_client: Groq) -> str:
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
            {"role": "user",   "content": transcript},
        ],
        temperature=0.2,
    )
    result = response.choices[0].message.content
    if not result:
        raise RuntimeError("Empty summary response.")
    return result

def _clean_lab_value_entries(entries) -> list[dict]:
    """Shared cleanup for any list of model-extracted lab value dicts, used
    by both the consultation extraction path (lab values mentioned out loud)
    and the document extraction path below (lab values read off a report) --
    one place decides what counts as a usable entry, so both paths agree on
    the same rules instead of validating independently. Deduplicates by
    normalized test name (first occurrence wins), the same approach already
    used for medication name matching elsewhere in this app."""
    if not isinstance(entries, list):
        return []
    cleaned, seen = [], set()
    for e in entries:
        if not isinstance(e, dict):
            continue
        name = (e.get("test_name") or "").strip()
        if not name:
            continue
        try:
            value = float(e.get("value"))
        except (TypeError, ValueError):
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        flag = e.get("flag")
        cleaned.append({
            "test_name":       name,
            "value":           value,
            "unit":            (e.get("unit") or "").strip(),
            "reference_range": (e.get("reference_range") or "").strip(),
            "flag":            flag if flag in LAB_FLAG_OPTIONS else "Normal",
        })
    return cleaned

def extract_structured_data(transcript: str, groq_client: Groq) -> dict:
    """Extracts vitals, medications, allergies, chronic conditions, lab
    values, and follow-up timing from the transcript as one structured JSON
    object.

    Medications are returned with an "uncertain" flag (set by the model itself
    when it isn't confident a token is a real drug name) rather than being
    silently filtered or silently trusted. The doctor reviews and can remove
    or correct any entry before it is saved (see the review step in the
    consultation flow) -- that human checkpoint, not a hardcoded word list,
    is what actually prevents misrecognized words from entering the record.
    """
    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user",   "content": transcript},
            ],
            temperature=0.0,
        )
        raw = response.choices[0].message.content or "{}"
        raw = raw.replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)
        data = {k: v for k, v in data.items() if v is not None}
        # Drop any vital/follow-up field the model returned as something
        # other than an actual number (an empty string, "N/A", a unit left
        # attached, etc.) -- generic across every numeric field, not just
        # whichever one happened to misbehave on a given transcript.
        data = _coerce_numeric_fields(data, _NUMERIC_EXTRACTION_KEYS)

        meds = data.get("medications")
        if isinstance(meds, list):
            cleaned = []
            for m in meds:
                if not isinstance(m, dict):
                    continue
                entry = {
                    "name":         (m.get("name") or "").strip(),
                    "dosage":       (m.get("dosage") or "").strip(),
                    "frequency":    (m.get("frequency") or "").strip(),
                    "duration":     (m.get("duration") or "").strip(),
                    "instructions": (m.get("instructions") or "").strip(),
                    "uncertain":    bool(m.get("uncertain", False)),
                }
                if entry["name"]:
                    cleaned.append(entry)
            data["medications"] = cleaned

        if "lab_values" in data:
            data["lab_values"] = _clean_lab_value_entries(data.get("lab_values"))

        return data
    except Exception:
        return {}

# ── Lab Report Extraction (document → structured lab_values) ────────────────
# Mirrors the consultation extraction philosophy: the model decides what is
# and isn't a usable lab result (see LAB_EXTRACTION_SYSTEM_PROMPT), and
# nothing reaches the database until a human reviews it on screen -- same
# Process → Review → Confirm shape as every other AI-assisted entry point
# in this app, just triggered by a document instead of a recording.

def extract_lab_values_from_text(text: str, groq_client: Groq) -> list[dict]:
    """Used for text-based PDFs (or any other plain-text source) where the
    report's own text can be read directly, with no image involved."""
    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": LAB_EXTRACTION_SYSTEM_PROMPT},
                {"role": "user",   "content": text},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or "{}"
        raw = raw.replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)
        return _clean_lab_value_entries(data.get("lab_values"))
    except Exception:
        return []

def extract_lab_values_from_image(image_bytes: bytes, mime_type: str, groq_client: Groq) -> list[dict]:
    """Used for photographed/scanned reports -- a vision-capable model reads
    the image directly. Same extraction rules and same cleanup path as the
    text variant above; only the input modality differs."""
    try:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        response = groq_client.chat.completions.create(
            model=GROQ_VISION_MODEL,
            messages=[
                {"role": "system", "content": LAB_EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": "Extract every lab test result visible in this report image."},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type or 'image/jpeg'};base64,{b64}"}},
                ]},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or "{}"
        raw = raw.replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)
        return _clean_lab_value_entries(data.get("lab_values"))
    except Exception:
        return []

def _extract_pdf_text(file_bytes: bytes) -> str:
    """Best-effort text layer extraction. Returns '' (never raises) for a
    scanned/image-only PDF or any file pypdf can't parse, which is exactly
    the signal extract_lab_values_from_document() uses to fall back to
    rendering pages as images instead."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception:
        return ""

def _rasterize_pdf_pages(file_bytes: bytes, dpi: int = 200, max_pages: int = 10) -> list[bytes]:
    """Renders each PDF page to a PNG image for vision extraction, for the
    case where the PDF has no real text layer (a scanned report). Capped at
    max_pages so one huge misuploaded PDF can't trigger dozens of vision
    calls; lab reports are essentially always a handful of pages."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        pages, zoom = [], dpi / 72
        mat = fitz.Matrix(zoom, zoom)
        for i, page in enumerate(doc):
            if i >= max_pages:
                break
            pages.append(page.get_pixmap(matrix=mat).tobytes("png"))
        doc.close()
        return pages
    except Exception:
        return []

def extract_lab_values_from_document(file_bytes: bytes, file_name: str, mime_type: str,
                                       groq_client: Groq) -> list[dict]:
    """Routes a lab report file to the right extraction path: a text-based
    PDF goes straight to the text model; a scanned/image-only PDF gets each
    page rasterized and read by the vision model; a plain image goes
    straight to the vision model. Generalized across any report layout or
    lab's own format -- no test name is ever hardcoded anywhere in this
    path, the same principle this app already applies to medication names."""
    suffix = Path(file_name).suffix.lower()
    if suffix == ".pdf":
        text = _extract_pdf_text(file_bytes)
        if len(text.strip()) >= 40:
            return extract_lab_values_from_text(text, groq_client)
        all_entries, seen = [], set()
        for page_bytes in _rasterize_pdf_pages(file_bytes):
            for entry in extract_lab_values_from_image(page_bytes, "image/png", groq_client):
                key = entry["test_name"].lower()
                if key not in seen:
                    seen.add(key)
                    all_entries.append(entry)
        return all_entries
    return extract_lab_values_from_image(file_bytes, mime_type, groq_client)

def split_summary(summary: str) -> tuple[str, str]:
    if "## Narrative Summary" in summary:
        parts      = summary.split("## Narrative Summary")
        structured = parts[0].replace("## Structured Clinical Summary", "").strip()
        narrative  = parts[1].strip()
    else:
        structured = summary.strip()
        narrative  = ""
    return structured, narrative

def reconcile_narrative(original_narrative: str, structured_summary: str, vitals: dict,
                          medications: list, groq_client: Groq) -> str:
    """Regenerates the narrative paragraph so that corrections the doctor makes
    on the review screen (e.g. a misheard medication name, a corrected vital
    reading) are reflected everywhere the consultation is recorded, not just in
    the structured fields. Only called when the doctor explicitly clicks 'Sync
    Narrative' — never automatically — so the result is still reviewed on
    screen before Confirm & Save, same as every other field here. Deliberately
    takes the edited values as plain data rather than re-reading any specific
    field name, so it reconciles whatever changed, in whatever language,
    rather than only catching one previously-seen mistake."""
    med_lines = "\n".join(
        f"- {m.get('name','')} | {m.get('dosage','')} | {m.get('frequency','')} | "
        f"{m.get('duration','')} | {m.get('instructions','')}"
        for m in medications
    ) or "(none)"
    vitals_lines = "\n".join(
        f"- {k}: {v}" for k, v in vitals.items() if v not in (None, "")
    ) or "(none)"

    user_content = (
        f"ORIGINAL NARRATIVE:\n{original_narrative}\n\n"
        f"CORRECTED STRUCTURED SUMMARY:\n{structured_summary}\n\n"
        f"CORRECTED VITALS:\n{vitals_lines}\n\n"
        f"CORRECTED MEDICATIONS (name | dosage | frequency | duration | instructions):\n{med_lines}"
    )

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": NARRATIVE_RECONCILE_SYSTEM_PROMPT},
            {"role": "user",   "content": user_content},
        ],
        temperature=0.2,
    )
    result = response.choices[0].message.content
    if not result or not result.strip():
        raise RuntimeError("Empty reconciliation response.")
    return result.strip()

def process_audio(audio_path: str) -> tuple[str, str, dict]:
    with st.spinner("Transcribing speech (Urdu / English)..."):
        transcript = transcribe(audio_path)
    groq_client = get_groq_client()
    with st.spinner("Generating clinical summary..."):
        summary = generate_summary(transcript, groq_client)
    with st.spinner("Extracting vitals, medications, and follow-up data..."):
        vitals = extract_structured_data(transcript, groq_client)
        
    structured, narrative = split_summary(summary)
    return structured, narrative, vitals

def process_vitals_audio(audio_path: str) -> dict:
    with st.spinner("Transcribing speech (Urdu / English)..."):
        transcript = transcribe(audio_path)
    groq_client = get_groq_client()
    with st.spinner("Extracting vitals data..."):
        return extract_structured_data(transcript, groq_client)

# ── Consultation Draft: Process → Review → Confirm/Discard ──────────────────
# Nothing reaches the database until the doctor explicitly confirms. Between
# "Process Recording" and "Confirm & Save" the extracted data lives only in
# st.session_state, and the audio is parked in a delete=False temp file (not
# the in-memory recorder/uploader value) so it survives reruns even while the
# recorder/uploader widgets aren't being rendered during the review screen.
#
# Note: the review screen — where every field, including medication names and
# instructions, is freely editable before saving — is the general fix for any
# mis-transcribed or mis-extracted word, in any language. We deliberately do
# not special-case any particular word or phrase in the extraction prompt or
# in this code; a hardcoded fix for one misheard term would still leave every
# other misheard term unhandled. Letting the doctor correct whatever the
# model got wrong, on any field, is what actually generalizes.

def _draft_key(draft_id: str, name: str) -> str:
    return f"draft_{draft_id}_{name}"

def start_consult_draft(patient_id: int, staff_id: int, audio_bytes: bytes, audio_ext: str) -> None:
    """Writes audio to a persistent temp file, runs extraction, and stores
    everything needed for review in session_state. If processing fails, the
    temp file is cleaned up immediately and no draft is created."""
    with tempfile.NamedTemporaryFile(delete=False, prefix=TEMP_FILE_PREFIX + "consult_", suffix=audio_ext) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        structured, narrative, vitals = process_audio(tmp_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    draft_id = secrets.token_hex(4)
    medications = vitals.get("medications") if isinstance(vitals.get("medications"), list) else []
    med_ids, meds_by_id = [], {}
    for m in medications:
        mid = secrets.token_hex(4)
        med_ids.append(mid)
        meds_by_id[mid] = m

    st.session_state.consult_draft = {
        "draft_id":           draft_id,
        "patient_id":         patient_id,
        "staff_id":           staff_id,
        "tmp_audio_path":     tmp_path,
        "audio_ext":          audio_ext,
        "structured_summary": structured,
        "narrative_summary":  narrative,
        # Everything except medications/allergies/chronic_conditions/lab_values
        # (which get their own draft fields) stays here, including follow-up
        # timing — it's edited alongside vitals even though it isn't itself a
        # vital sign.
        "vitals":             {k: v for k, v in vitals.items()
                                if k not in ("medications", "allergies", "chronic_conditions", "lab_values")},
        "med_ids":            med_ids,
        "meds_by_id":         meds_by_id,
        "allergies":          vitals.get("allergies") if isinstance(vitals.get("allergies"), list) else [],
        "chronic_conditions": vitals.get("chronic_conditions") if isinstance(vitals.get("chronic_conditions"), list) else [],
        # Editable like medications, but kept as a plain list of dicts (no
        # separate ids/by-id maps) since the review screen below edits these
        # through a single data_editor table rather than per-row widgets.
        "lab_values":         vitals.get("lab_values") if isinstance(vitals.get("lab_values"), list) else [],
        # Immutable snapshot of what the AI originally extracted, used only to
        # detect whether the doctor has since changed anything (see
        # _draft_has_edits below) -- never read from again for anything else,
        # and never mutated after this point. "vitals" and "structured_summary"
        # above already serve this purpose since nothing else in this draft
        # mutates them, but medications need their own copy because med_ids/
        # meds_by_id ARE mutated in place when a medication is added or removed.
        "orig_medications":   [dict(m) for m in medications],
    }

def discard_consult_draft() -> None:
    draft = st.session_state.get("consult_draft")
    if draft and draft.get("tmp_audio_path") and os.path.exists(draft["tmp_audio_path"]):
        try:
            os.remove(draft["tmp_audio_path"])
        except OSError:
            pass
    st.session_state.consult_draft = None
    # Bumping this forces a fresh recorder/uploader widget instance next time,
    # so a discarded recording can't reappear as if it were still captured.
    st.session_state.consult_recorder_version = st.session_state.get("consult_recorder_version", 0) + 1

def _collect_draft_vitals(draft: dict) -> dict:
    return collect_vitals_form(lambda f: _draft_key(draft["draft_id"], f))

def _collect_draft_medications(draft: dict) -> list:
    draft_id = draft["draft_id"]
    out = []
    for mid in draft["med_ids"]:
        name = (st.session_state.get(_draft_key(draft_id, f"med_name_{mid}")) or "").strip()
        if not name:
            continue
        out.append({
            "name":         name,
            "dosage":       (st.session_state.get(_draft_key(draft_id, f"med_dosage_{mid}")) or "").strip(),
            "frequency":    (st.session_state.get(_draft_key(draft_id, f"med_freq_{mid}")) or "").strip(),
            "duration":     (st.session_state.get(_draft_key(draft_id, f"med_duration_{mid}")) or "").strip(),
            "instructions": (st.session_state.get(_draft_key(draft_id, f"med_instr_{mid}")) or "").strip(),
            "uncertain":    bool(st.session_state.get(_draft_key(draft_id, f"med_uncertain_{mid}"), False)),
        })
    return out

def _draft_has_edits(draft: dict) -> bool:
    """Compares the doctor's currently entered values against the original
    AI extraction to decide whether the narrative might now be stale. Pure
    structural diff against draft["structured_summary"]/["vitals"]/
    ["orig_medications"] (the untouched originals) -- nothing here looks at
    *what* changed, just whether anything did, so it works the same
    regardless of which field or language was involved."""
    draft_id = draft["draft_id"]
    current_structured = st.session_state.get(_draft_key(draft_id, "structured_summary"), draft["structured_summary"])
    if current_structured.strip() != (draft["structured_summary"] or "").strip():
        return True
    if _collect_draft_vitals(draft) != {k: v for k, v in draft["vitals"].items() if v is not None}:
        return True
    if _collect_draft_medications(draft) != draft.get("orig_medications", []):
        return True
    return False

def confirm_consult_draft() -> int:
    """Reads the edited widget values out of session_state, writes everything
    to the database in one transaction-like sequence, then cleans up the draft
    and its temp audio file. Returns the new consultation id."""
    draft = st.session_state.consult_draft
    draft_id = draft["draft_id"]

    with open(draft["tmp_audio_path"], "rb") as f:
        audio_bytes = f.read()

    structured_final = st.session_state.get(_draft_key(draft_id, "structured_summary"), draft["structured_summary"])

    consultation_id = save_consultation(
        patient_id=draft["patient_id"], staff_id=draft["staff_id"],
        structured_summary=structured_final, narrative_summary=draft["narrative_summary"],
        audio_bytes=audio_bytes, audio_ext=draft["audio_ext"],
    )

    vitals = _collect_draft_vitals(draft)
    if has_actual_vitals(vitals):
        save_vitals(consultation_id, draft["patient_id"], vitals, source="voice", staff_id=draft["staff_id"])

    followup_days = vitals.get("followup_in_days")
    if followup_days is not None:
        due_date = (datetime.now() + timedelta(days=int(followup_days))).strftime("%Y-%m-%d")
        save_followup(draft["patient_id"], consultation_id, draft["staff_id"], due_date,
                       f"AI follow-up — {int(followup_days)} days")

    medications = _collect_draft_medications(draft)
    if medications:
        save_medications(consultation_id, draft["patient_id"], medications)

    for a in draft.get("allergies", []):
        add_allergy(draft["patient_id"], a.get("allergen", "Unknown"), a.get("reaction", ""),
                    a.get("severity", "Moderate"), draft["staff_id"])
    for c in draft.get("chronic_conditions", []):
        add_chronic_condition(draft["patient_id"], c.get("condition", "Unknown"), c.get("since", ""),
                               c.get("notes", ""), draft["staff_id"])

    lab_values = draft.get("lab_values", [])
    if lab_values:
        save_lab_values(draft["patient_id"], draft["staff_id"], lab_values)

    log_audit("CONSULTATION_SAVED", staff_id=draft["staff_id"], patient_id=draft["patient_id"],
               details=f"Consult ID: {consultation_id}")

    try:
        os.remove(draft["tmp_audio_path"])
    except OSError:
        pass

    st.session_state.consult_draft = None
    st.session_state.consult_recorder_version = st.session_state.get("consult_recorder_version", 0) + 1
    return consultation_id

def render_consult_review(draft: dict) -> None:
    draft_id = draft["draft_id"]
    v = draft["vitals"]

    st.success("Recording processed. Review everything below, then confirm.")

    st.markdown("**📝 Narrative Summary** _(read-only)_")
    with st.container(border=True):
        st.markdown(draft["narrative_summary"] or "_No narrative summary generated._")

    st.markdown("**📋 Structured Clinical Summary** _(editable)_")
    st.text_area(
        "Structured summary", value=draft["structured_summary"],
        key=_draft_key(draft_id, "structured_summary"), height=220,
        label_visibility="collapsed",
    )

    st.markdown("**🔬 Vitals** _(leave a field blank to skip it — 🎙️ from voice extraction)_")
    render_vitals_form(lambda f: _draft_key(draft_id, f), v)

    st.markdown("**💊 Medications** _(edit, remove, or add — including instructions)_")
    if not draft["med_ids"]:
        st.caption("No medications detected. Add one below if needed.")

    for mid in list(draft["med_ids"]):
        med = draft["meds_by_id"].get(mid, {})
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
            with c1: st.text_input("Name",      value=med.get("name", ""),      key=_draft_key(draft_id, f"med_name_{mid}"))
            with c2: st.text_input("Dosage",    value=med.get("dosage", ""),    key=_draft_key(draft_id, f"med_dosage_{mid}"))
            with c3: st.text_input("Frequency", value=med.get("frequency", ""), key=_draft_key(draft_id, f"med_freq_{mid}"))
            with c4: st.text_input("Duration",  value=med.get("duration", ""),  key=_draft_key(draft_id, f"med_duration_{mid}"))
            st.text_input("Instructions", value=med.get("instructions", ""), key=_draft_key(draft_id, f"med_instr_{mid}"))
            cc1, cc2 = st.columns([4, 1])
            with cc1:
                st.checkbox("⚠️ Unverified — please confirm this is a real drug name",
                            value=bool(med.get("uncertain", False)), key=_draft_key(draft_id, f"med_uncertain_{mid}"))
            with cc2:
                if st.button("🗑️ Remove", key=_draft_key(draft_id, f"med_remove_{mid}")):
                    draft["med_ids"].remove(mid)
                    st.rerun()

    if st.button("➕ Add Medication"):
        new_id = secrets.token_hex(4)
        draft["med_ids"].append(new_id)
        draft["meds_by_id"][new_id] = {"name": "", "dosage": "", "frequency": "", "duration": "", "instructions": "", "uncertain": False}
        st.rerun()

    st.markdown("**🧪 Lab Values Mentioned** _(edit, add, or remove rows — leave the table empty if none were dictated)_")
    import pandas as pd
    labs_df = pd.DataFrame(
        draft.get("lab_values") or [],
        columns=["test_name", "value", "unit", "reference_range", "flag"],
    )
    edited_labs_df = st.data_editor(
        labs_df, num_rows="dynamic", use_container_width=True, hide_index=True,
        column_config={
            "test_name":       st.column_config.TextColumn("Test Name"),
            "value":           st.column_config.NumberColumn("Value"),
            "unit":            st.column_config.TextColumn("Unit"),
            "reference_range": st.column_config.TextColumn("Reference Range"),
            "flag":            st.column_config.SelectboxColumn("Flag", options=LAB_FLAG_OPTIONS),
        },
        key=_draft_key(draft_id, "lab_values_editor"),
    )
    # Re-derive draft["lab_values"] from the editor every render (mutating the
    # session_state draft dict in place, same approach already used for
    # med_ids/meds_by_id above) so confirm_consult_draft can just read it
    # directly without needing its own _collect_draft_* helper for this field.
    draft["lab_values"] = [
        r for r in edited_labs_df.to_dict("records")
        if (r.get("test_name") or "").strip() and r.get("value") is not None and not pd.isna(r.get("value"))
    ]

    extras = []
    if draft.get("allergies"):
        extras.append(f"{len(draft['allergies'])} allergy record(s)")
    if draft.get("chronic_conditions"):
        extras.append(f"{len(draft['chronic_conditions'])} chronic condition record(s)")
    if extras:
        st.caption("Also detected and will be auto-saved on confirm: " + ", ".join(extras) +
                   ". Review/edit these afterward from the Allergies & Conditions tab.")

    if draft.get("narrative_summary"):
        st.divider()
        st.markdown("**🔄 Keep Narrative in Sync**")
        if _draft_has_edits(draft):
            st.warning(
                "✏️ You've changed something above since this was first processed (a "
                "medication, a vital, or the structured summary). The narrative shown "
                "at the top was written from the original recording and may still "
                "reflect the old value — sync it before confirming so the saved record "
                "reads the same everywhere."
            )
        else:
            st.caption("No edits detected yet. If you correct anything above, sync here before confirming.")
        if st.button("🔄 Sync Narrative With Edits Above", use_container_width=True):
            try:
                groq_client = get_groq_client()
                with st.spinner("Rewriting narrative to match your edits..."):
                    new_narrative = reconcile_narrative(
                        original_narrative=draft["narrative_summary"],
                        structured_summary=st.session_state.get(_draft_key(draft_id, "structured_summary"), draft["structured_summary"]),
                        vitals=_collect_draft_vitals(draft),
                        medications=_collect_draft_medications(draft),
                        groq_client=groq_client,
                    )
                st.session_state.consult_draft["narrative_summary"] = new_narrative
                st.success("Narrative updated below — scroll up to review it before confirming.")
                st.rerun()
            except Exception as e:
                st.error(f"Couldn't update narrative: {e}")

    st.divider()
    col_confirm, col_discard = st.columns(2)
    with col_confirm:
        if st.button("✅ Confirm & Save", type="primary", use_container_width=True):
            require_permission("RECORD_CONSULTATION")
            vitals_errors = validate_vitals_for_save(_collect_draft_vitals(draft))
            if vitals_errors:
                for err in vitals_errors:
                    st.warning(err)
            else:
                try:
                    confirm_consult_draft()
                    st.success("✅ Consultation saved!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error saving consultation: {e}")
    with col_discard:
        if st.button("↩️ Discard & Re-record", use_container_width=True):
            discard_consult_draft()
            st.rerun()

def _vitals_intake_key(draft_id: str, name: str) -> str:
    return f"vitals_intake_{draft_id}_{name}"

def start_vitals_intake_draft(patient_id: int, staff_id: int, audio_bytes: bytes, audio_ext: str) -> None:
    with tempfile.NamedTemporaryFile(delete=False, prefix=TEMP_FILE_PREFIX + "vitalsintake_", suffix=audio_ext) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        vitals = process_vitals_audio(tmp_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    draft_id = secrets.token_hex(4)
    st.session_state.vitals_intake_draft = {
        "draft_id": draft_id,
        "patient_id": patient_id,
        "staff_id": staff_id,
        "tmp_audio_path": tmp_path,
        "audio_ext": audio_ext,
        "vitals": {k: v for k, v in vitals.items()},
    }

def discard_vitals_intake_draft() -> None:
    draft = st.session_state.get("vitals_intake_draft")
    if draft and draft.get("tmp_audio_path") and os.path.exists(draft["tmp_audio_path"]):
        try:
            os.remove(draft["tmp_audio_path"])
        except OSError:
            pass
    st.session_state.vitals_intake_draft = None
    st.session_state.vitals_intake_recorder_version = st.session_state.get("vitals_intake_recorder_version", 0) + 1

def _collect_vitals_intake_form(draft: dict) -> dict:
    return collect_vitals_form(lambda f: _vitals_intake_key(draft["draft_id"], f))

def confirm_vitals_intake_draft() -> None:
    draft = st.session_state.vitals_intake_draft
    vitals = _collect_vitals_intake_form(draft)
    if not has_actual_vitals(vitals):
        raise RuntimeError("Enter at least one vital before saving.")

    save_vitals(None, draft["patient_id"], vitals, source="intake_voice", staff_id=draft["staff_id"])
    followup_days = vitals.get("followup_in_days")
    if followup_days is not None:
        due_date = (datetime.now() + timedelta(days=int(followup_days))).strftime("%Y-%m-%d")
        save_followup(draft["patient_id"], None, draft["staff_id"], due_date,
                      f"Intake follow-up — {int(followup_days)} days")
    log_audit("VITALS_INTAKE_SAVED", staff_id=draft["staff_id"], patient_id=draft["patient_id"],
              details="Standalone voice vitals intake")

    try:
        os.remove(draft["tmp_audio_path"])
    except OSError:
        pass

    st.session_state.vitals_intake_draft = None
    st.session_state.vitals_intake_recorder_version = st.session_state.get("vitals_intake_recorder_version", 0) + 1

def render_vitals_intake_tab_body(patient, intake_staff) -> None:
    """The actual contents of the 'Record/Enter Vitals' tab — manual entry
    expander plus the voice capture flow. Split out of page_patient_record so
    that the permission check in the tab dispatcher can decide whether to
    call this at all, rather than rendering the whole form and only blocking
    at the save button."""
    with st.expander("✍️ Enter vitals manually"):
        st.caption("Quick intake for triage or nurse station work. No recording, no consultation.")
        iv_version = st.session_state.get("vitals_intake_version", 0)
        iv_key = lambda f: f"vitals_intake_{patient['id']}_{iv_version}_{f}"  # noqa: E731
        render_vitals_form(iv_key, {})
        if st.button("💾 Save Intake Vitals", key=f"save_vitals_intake_manual_{patient['id']}_{iv_version}"):
            require_permission("VITALS_INTAKE")
            intake_vitals = collect_vitals_form(iv_key)
            if not has_actual_vitals(intake_vitals):
                st.warning("Enter at least one vital before saving.")
            else:
                vitals_errors = validate_vitals_for_save(intake_vitals)
                if vitals_errors:
                    for err in vitals_errors:
                        st.warning(err)
                else:
                    save_vitals(None, patient["id"], intake_vitals, source="manual", staff_id=st.session_state.active_staff_id)
                    followup_days = intake_vitals.get("followup_in_days")
                    if followup_days is not None:
                        due_date = (datetime.now() + timedelta(days=int(followup_days))).strftime("%Y-%m-%d")
                        save_followup(patient["id"], None, st.session_state.active_staff_id, due_date,
                                      f"Intake follow-up — {int(followup_days)} days")
                    log_audit("VITALS_INTAKE_SAVED", staff_id=st.session_state.active_staff_id,
                               patient_id=patient["id"], details="Standalone manual vitals intake")
                    st.success("✅ Intake vitals saved.")
                    st.session_state.vitals_intake_version = iv_version + 1
                    st.rerun()

    st.divider()
    st.markdown("#### 🎙️ Capture from voice")
    active_intake = st.session_state.get("vitals_intake_draft")

    if active_intake and active_intake["patient_id"] != patient["id"]:
        st.warning("⚠️ There's an unsaved vitals intake in progress for another patient. Finish or discard it before starting a new one here.")
        if st.button("↩️ Discard that pending vitals intake"):
            discard_vitals_intake_draft()
            st.rerun()
    elif active_intake and active_intake["patient_id"] == patient["id"]:
        render_vitals_intake_review(active_intake)
    else:
        st.info(f"Recording as: **{intake_staff['name']}** · {intake_staff['role']} · {intake_staff['department']}")
        intake_mode = st.radio("Input method", ["🎙️ Record Live", "📁 Upload File"], horizontal=True, key=f"vitals_intake_mode_{patient['id']}")
        intake_audio_bytes = None
        intake_audio_ext = ".wav"
        intake_recorder_version = st.session_state.get("vitals_intake_recorder_version", 0)

        if intake_mode == "🎙️ Record Live":
            intake_audio = audiorecorder("🎙️ Start Recording", "⏹️ Stop Recording",
                                        key=f"vitals_intake_recorder_{patient['id']}_{intake_recorder_version}")
            if len(intake_audio) > 0:
                intake_audio_bytes = intake_audio.export().read()
                st.audio(intake_audio_bytes, format="audio/wav")
                st.success("✅ Recording captured.")
        else:
            intake_uploaded = st.file_uploader("Upload audio", type=["mp3", "wav", "m4a"],
                                               key=f"vitals_intake_upload_{patient['id']}_{intake_recorder_version}")
            if intake_uploaded:
                if intake_uploaded.size > MAX_FILE_SIZE_BYTES:
                    st.error("File exceeds 25 MB limit.")
                else:
                    intake_audio_bytes = intake_uploaded.getbuffer().tobytes()
                    intake_audio_ext = Path(intake_uploaded.name).suffix or ".wav"
                    st.audio(intake_audio_bytes)

        if intake_audio_bytes:
            if st.button("⚡ Process Intake", type="primary", key=f"process_vitals_intake_{patient['id']}_{intake_recorder_version}"):
                require_permission("VITALS_INTAKE")
                try:
                    start_vitals_intake_draft(patient["id"], st.session_state.active_staff_id, intake_audio_bytes, intake_audio_ext)
                    st.rerun()
                except Exception as e:
                    st.error(f"Error processing intake: {e}")

def render_vitals_intake_review(draft: dict) -> None:
    draft_id = draft["draft_id"]
    v = draft.get("vitals", {})

    st.success("Recording processed. Review the vitals below, then confirm.")

    st.markdown("**🔬 Vitals** _(leave a field blank to skip it — 🎙️ from voice extraction)_")
    render_vitals_form(lambda f: _vitals_intake_key(draft_id, f), v)

    st.divider()
    col_confirm, col_discard = st.columns(2)
    with col_confirm:
        if st.button("✅ Confirm & Save Intake", type="primary", use_container_width=True, key=f"confirm_vitals_intake_{draft_id}"):
            require_permission("VITALS_INTAKE")
            vitals_errors = validate_vitals_for_save(_collect_vitals_intake_form(draft))
            if vitals_errors:
                for err in vitals_errors:
                    st.warning(err)
            else:
                try:
                    confirm_vitals_intake_draft()
                    st.success("✅ Intake vitals saved!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error saving intake: {e}")
    with col_discard:
        if st.button("↩️ Discard & Re-record", use_container_width=True, key=f"discard_vitals_intake_{draft_id}"):
            discard_vitals_intake_draft()
            st.rerun()

def render_lab_extract_review(draft: dict) -> None:
    """Process → Review → Confirm for AI-extracted lab values, same shape as
    every other AI-assisted entry point in this app: nothing reaches the
    lab_values table until the entries below are explicitly confirmed.
    Uses a data_editor instead of per-row widgets (unlike medications) since
    every row here has the same simple, uniform shape."""
    import pandas as pd
    draft_id = draft["draft_id"]
    st.success("Extraction complete. Review and edit the values below before saving.")

    df = pd.DataFrame(draft["entries"], columns=["test_name", "value", "unit", "reference_range", "flag"])
    edited = st.data_editor(
        df, num_rows="dynamic", use_container_width=True, hide_index=True,
        column_config={
            "test_name":       st.column_config.TextColumn("Test Name"),
            "value":           st.column_config.NumberColumn("Value"),
            "unit":            st.column_config.TextColumn("Unit"),
            "reference_range": st.column_config.TextColumn("Reference Range"),
            "flag":            st.column_config.SelectboxColumn("Flag", options=LAB_FLAG_OPTIONS),
        },
        key=f"lab_extract_editor_{draft_id}",
    )
    draft["entries"] = [
        r for r in edited.to_dict("records")
        if (r.get("test_name") or "").strip() and r.get("value") is not None and not pd.isna(r.get("value"))
    ]

    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Confirm & Save All", type="primary", use_container_width=True, key=f"confirm_lab_extract_{draft_id}"):
            require_permission("MANAGE_LABS")
            if not draft["entries"]:
                st.warning("No valid rows to save — add at least one test with a numeric value.")
            else:
                save_lab_values(draft["patient_id"], draft["staff_id"], draft["entries"])
                log_audit("LAB_VALUE_ADDED", staff_id=draft["staff_id"], patient_id=draft["patient_id"],
                           details=f"AI-extracted from document: {len(draft['entries'])} value(s)")
                st.session_state.lab_extract_draft = None
                st.success("✅ Lab values saved.")
                st.rerun()
    with col2:
        if st.button("↩️ Discard", use_container_width=True, key=f"discard_lab_extract_{draft_id}"):
            st.session_state.lab_extract_draft = None
            st.rerun()

# ── UI Components ────────────────────────────────────────────────────────────
def vitals_source_label(v: dict) -> str:
    """Human-readable provenance tag for a vitals row/dict."""
    source = (v.get("source") or "voice").strip().lower()
    if source == "manual":
        return "✍️ Entered manually"
    if source == "intake_voice":
        return "🎙️ Standalone voice intake"
    # Fallback for rows saved before "intake_voice" existed as its own value
    # (they were stored as plain "voice" either way) -- consultation_id is
    # still a reliable way to tell them apart after the fact.
    if v.get("consultation_id") is None:
        return "🎙️ Standalone intake"
    return "🎙️ From voice consultation"

def render_vitals_card(vitals_row) -> None:
    if vitals_row is None:
        return
    v = dict(vitals_row) if not isinstance(vitals_row, dict) else vitals_row
    st.caption(vitals_source_label(v))
    cols = st.columns(4)
    col_idx = 0
    
    if v.get("bp_systolic") and v.get("bp_diastolic"):
        with cols[col_idx % 4]:
            st.metric("🩺 Blood Pressure", f"{int(v['bp_systolic'])}/{int(v['bp_diastolic'])} mmHg")
        col_idx += 1
        
    for key, (label, unit) in VITAL_LABELS.items():
        if key in _VITALS_NON_DISPLAY:
            continue
        val = v.get(key)
        if val is None:
            continue
            
        suffix = f" {unit}" if unit else ""
        display = f"{val}{suffix}"
        if key == "blood_sugar" and v.get("blood_sugar_type"):
            display += f" ({v['blood_sugar_type']})"
            
        with cols[col_idx % 4]:
            st.metric(f"{VITAL_ICONS.get(key, '')} {label}", display)
        col_idx += 1

def render_vitals_trends(patient_id: int) -> None:
    history = get_vitals_history(patient_id)
    if not history or len(history) < 2:
        st.info("At least 2 consultations with vitals needed to show trends.")
        return

    import pandas as pd
    df = pd.DataFrame([dict(r) for r in history])
    df["date"] = pd.to_datetime(df["consult_date"].str[:19])

    if df["bp_systolic"].notna().sum() >= 2:
        st.markdown("**🩺 Blood Pressure**")
        chart = altair_bp_chart(df)
        if chart is not None:
            st.altair_chart(chart, use_container_width=True)

    trend_specs = [
        ("blood_sugar",      "🩸 Blood Sugar",      "mg/dL"),
        ("heart_rate",       "❤️ Heart Rate",        "bpm"),
        ("temperature",      "🌡️ Temperature",       "°C"),
        ("spo2",             "💨 SpO₂",              "%"),
        ("respiratory_rate", "🫁 Respiratory Rate",  "breaths/min"),
        ("weight_kg",        "⚖️ Weight",            "kg"),
        ("bmi",              "📊 BMI",               ""),
    ]
    for field, label, unit in trend_specs:
        if field in df.columns and df[field].notna().sum() >= 2:
            st.markdown(f"**{label}**")
            chart = altair_trend_chart(df, field, label, unit, status_field=field)
            if chart is not None:
                st.altair_chart(chart, use_container_width=True)

def render_patient_flags(patient_id: int) -> None:
    allergies  = get_allergies(patient_id)
    conditions = get_chronic_conditions(patient_id)
    
    if allergies:
        severe = [a for a in allergies if a["severity"] in ("Severe", "Life-threatening")]
        allergen_list = ", ".join(f"**{a['allergen']}** ({a['severity']})" for a in allergies)
        if severe:
            st.error(f"⚠️ ALLERGIES: {allergen_list}")
        else:
            st.warning(f"⚠️ ALLERGIES: {allergen_list}")
            
    if conditions:
        cond_list = ", ".join(f"**{c['condition']}**" for c in conditions)
        st.warning(f"🔶 CHRONIC CONDITIONS: {cond_list}")

def render_flags_management(patient_id: int, staff_id: int) -> None:
    st.subheader("⚠️ Allergies")
    allergies = get_allergies(patient_id)
    if allergies:
        for a in allergies:
            sev_icon = "🔴" if a["severity"] in ("Severe", "Life-threatening") else "🟡"
            edit_key = f"editing_allergy_{a['id']}"
            with st.container(border=True):
                c1, c2, c3 = st.columns([4, 1, 1])
                with c1:
                    st.markdown(
                        f"{sev_icon} **{a['allergen']}** — {a['severity']}\n\n"
                        f"Reaction: {a['reaction'] or '—'} · Added by: {a['added_by_name'] or '—'}"
                    )
                with c2:
                    if st.button("✏️ Edit", key=f"edit_allergy_btn_{a['id']}", use_container_width=True):
                        st.session_state[edit_key] = not st.session_state.get(edit_key, False)
                with c3:
                    if st.button("🗑️ Remove", key=f"del_allergy_{a['id']}", use_container_width=True):
                        require_permission("MANAGE_PATIENT_FLAGS")
                        delete_allergy(a["id"])
                        st.toast(f"Removed {a['allergen']}")
                        st.rerun()

                # Inline-reveal edit form -- same pattern already used for
                # staff PIN reset in Manage Staff: a button flips a
                # session_state flag, and the form only renders while that
                # flag is set, instead of always taking up screen space.
                if st.session_state.get(edit_key):
                    with st.form(f"edit_allergy_form_{a['id']}"):
                        e_allergen = st.text_input("Allergen *", value=a["allergen"], key=f"edit_allergen_{a['id']}")
                        ec1, ec2 = st.columns(2)
                        with ec1:
                            e_reaction = st.text_input("Reaction", value=a["reaction"] or "", key=f"edit_reaction_{a['id']}")
                        with ec2:
                            sev_idx = SEVERITY_OPTIONS.index(a["severity"]) if a["severity"] in SEVERITY_OPTIONS else 0
                            e_severity = st.selectbox("Severity", SEVERITY_OPTIONS, index=sev_idx, key=f"edit_severity_{a['id']}")
                        sc1, sc2 = st.columns(2)
                        with sc1:
                            save_clicked = st.form_submit_button("💾 Save Changes", type="primary", use_container_width=True)
                        with sc2:
                            cancel_clicked = st.form_submit_button("✖️ Cancel", use_container_width=True)

                        if save_clicked:
                            require_permission("MANAGE_PATIENT_FLAGS")
                            if not e_allergen.strip():
                                st.error("Allergen name is required.")
                            else:
                                update_allergy(a["id"], e_allergen.strip(), e_reaction, e_severity)
                                log_audit("ALLERGY_EDITED", staff_id=staff_id, patient_id=patient_id,
                                           details=f"{a['allergen']} → {e_allergen.strip()} ({e_severity})")
                                st.session_state[edit_key] = False
                                st.success("Allergy updated.")
                                st.rerun()
                        if cancel_clicked:
                            st.session_state[edit_key] = False
                            st.rerun()
    else:
        st.caption("No allergies recorded.")

    with st.expander("➕ Add Allergy"):
        with st.form("add_allergy_form"):
            allergen = st.text_input("Allergen *", placeholder="e.g. Penicillin, Peanuts")
            c1, c2   = st.columns(2)
            with c1: reaction = st.text_input("Reaction", placeholder="e.g. Anaphylaxis, Rash")
            with c2: severity = st.selectbox("Severity", SEVERITY_OPTIONS)
            
            if st.form_submit_button("Add Allergy", type="primary"):
                require_permission("MANAGE_PATIENT_FLAGS")
                if not allergen.strip():
                    st.error("Allergen name is required.")
                else:
                    add_allergy(patient_id, allergen, reaction, severity, staff_id)
                    st.success("Allergy added.")
                    st.rerun()

    st.divider()
    st.subheader("🔶 Chronic Conditions")
    conditions = get_chronic_conditions(patient_id)
    if conditions:
        for cond in conditions:
            edit_key = f"editing_condition_{cond['id']}"
            with st.container(border=True):
                col1, col2, col3 = st.columns([4, 1, 1])
                with col1:
                    st.markdown(
                        f"🔶 **{cond['condition']}**"
                        + (f" — since {cond['since']}" if cond["since"] else "")
                        + (f"\n\nNotes: {cond['notes']}" if cond["notes"] else "")
                        + f"\n\nAdded by: {cond['added_by_name'] or '—'}"
                    )
                with col2:
                    if st.button("✏️ Edit", key=f"edit_cond_btn_{cond['id']}", use_container_width=True):
                        st.session_state[edit_key] = not st.session_state.get(edit_key, False)
                with col3:
                    if st.button("🗑️ Remove", key=f"del_cond_{cond['id']}", use_container_width=True):
                        require_permission("MANAGE_PATIENT_FLAGS")
                        delete_chronic_condition(cond["id"])
                        st.toast(f"Removed condition {cond['condition']}")
                        st.rerun()

                if st.session_state.get(edit_key):
                    with st.form(f"edit_condition_form_{cond['id']}"):
                        e_condition = st.text_input("Condition *", value=cond["condition"], key=f"edit_condition_{cond['id']}")
                        ec1, ec2 = st.columns(2)
                        with ec1:
                            e_since = st.text_input("Since (year or date)", value=cond["since"] or "", key=f"edit_since_{cond['id']}")
                        with ec2:
                            e_notes = st.text_input("Notes", value=cond["notes"] or "", key=f"edit_notes_{cond['id']}")
                        sc1, sc2 = st.columns(2)
                        with sc1:
                            save_clicked = st.form_submit_button("💾 Save Changes", type="primary", use_container_width=True)
                        with sc2:
                            cancel_clicked = st.form_submit_button("✖️ Cancel", use_container_width=True)

                        if save_clicked:
                            require_permission("MANAGE_PATIENT_FLAGS")
                            if not e_condition.strip():
                                st.error("Condition name is required.")
                            else:
                                update_chronic_condition(cond["id"], e_condition.strip(), e_since, e_notes)
                                log_audit("CONDITION_EDITED", staff_id=staff_id, patient_id=patient_id,
                                           details=f"{cond['condition']} → {e_condition.strip()}")
                                st.session_state[edit_key] = False
                                st.success("Condition updated.")
                                st.rerun()
                        if cancel_clicked:
                            st.session_state[edit_key] = False
                            st.rerun()
    else:
        st.caption("No chronic conditions recorded.")

    with st.expander("➕ Add Chronic Condition"):
        with st.form("add_condition_form"):
            condition = st.text_input("Condition *", placeholder="e.g. Type 2 Diabetes")
            c1, c2    = st.columns(2)
            with c1: since = st.text_input("Since (year or date)", placeholder="e.g. 2019")
            with c2: notes = st.text_input("Notes", placeholder="e.g. On insulin")
            
            if st.form_submit_button("Add Condition", type="primary"):
                require_permission("MANAGE_PATIENT_FLAGS")
                if not condition.strip():
                    st.error("Condition name is required.")
                else:
                    add_chronic_condition(patient_id, condition, since, notes, staff_id)
                    st.success("Condition added.")
                    st.rerun()

# ── Full Patient History (Step 7) ────────────────────────────────────────────
# Three independent pieces, deliberately kept separate:
#   1. build_patient_timeline()    -- ground truth. Every entry traces back to
#      one confirmed database row. Nothing here is AI-generated.
#   2. diff_medication_history()   -- pure structural comparison across visits
#      using the structured medications table from Step 1. No keyword lists,
#      no special-casing any drug name -- it only compares name/dosage/
#      frequency/duration between consecutive consultations.
#   3. generate_patient_overview() -- the one AI-generated piece, built only
#      from data the other two already trust (saved, confirmed rows), never
#      from a raw transcript. Rendered separately and clearly labeled so it's
#      never mistaken for the ground-truth timeline next to it.

_TIMELINE_DATE_COL = {
    "consultation":      "recorded_at",
    "vitals":            "recorded_at",
    "lab_value":         "recorded_at",
    "lab_result":        "uploaded_at",
    "allergy":           "created_at",
    "chronic_condition": "created_at",
    "followup":          "created_at",
}

def build_patient_timeline(patient_id: int) -> list[dict]:
    """Merges every clinically-relevant record for a patient into one
    chronological list of {type, date, row} entries, oldest first."""
    raw = get_patient_timeline_events(patient_id)
    type_to_rows = {
        "consultation":      raw["consultations"],
        "vitals":            raw["standalone_vitals"],
        "lab_value":         raw["lab_values"],
        "lab_result":        raw["lab_results"],
        "allergy":           raw["allergies"],
        "chronic_condition": raw["chronic_conditions"],
        "followup":          raw["followups"],
    }
    events = []
    for etype, rows in type_to_rows.items():
        date_col = _TIMELINE_DATE_COL[etype]
        for row in rows:
            events.append({"type": etype, "date": row[date_col] or "", "row": row})

    events.sort(key=lambda e: e["date"])
    return events

def _med_key(m) -> str:
    """Normalizes a medication name for matching across visits, so that
    whitespace or capitalization differences in how the same drug name was
    transcribed don't register as a different medication. Matching is by
    name only -- dosage/frequency/duration differences are what the diff is
    there to surface, not what decides whether it's 'the same' medication."""
    return (m["name"] or "").strip().lower()

def diff_medication_history(patient_id: int) -> list[dict]:
    """Compares the medications recorded at each consultation against the
    immediately preceding consultation's medications, using only the
    structured medications table -- never the free-text summaries. Returns
    one entry per consultation describing what started, what stopped, and
    what changed dosage/frequency/duration. The first consultation that has
    medications is reported as entirely 'started', since there's nothing
    before it to diff against."""
    history = get_medication_history(patient_id)  # chronological, all visits

    by_consult: dict = {}
    consult_order = []
    for m in history:
        cid = m["consultation_id"]
        if cid is None:
            continue
        if cid not in by_consult:
            by_consult[cid] = []
            consult_order.append(cid)
        by_consult[cid].append(m)

    diffs = []
    prev_map = {}
    for cid in consult_order:
        meds = by_consult[cid]
        current_map = {_med_key(m): m for m in meds}

        started, stopped, changed = [], [], []
        for key, m in current_map.items():
            if key not in prev_map:
                started.append(m)
            else:
                prev_m = prev_map[key]
                if (m["dosage"] != prev_m["dosage"] or m["frequency"] != prev_m["frequency"]
                        or m["duration"] != prev_m["duration"]):
                    changed.append((prev_m, m))
        for key, prev_m in prev_map.items():
            if key not in current_map:
                stopped.append(prev_m)

        diffs.append({
            "consultation_id": cid,
            "date": meds[0]["consult_date"] if meds else None,
            "started": started,
            "stopped": stopped,
            "changed": changed,
        })
        prev_map = current_map

    return diffs

def generate_patient_overview(patient_id: int, groq_client: Groq) -> str:
    """Builds an AI overview strictly from data that has already been
    doctor-confirmed and saved -- structured consultation summaries, current
    medications, vitals, allergies, and chronic conditions -- never from raw
    audio transcripts (those aren't persisted as text anywhere outside the
    audio file itself). Anything this overview says should be traceable back
    to a confirmed row in the timeline rendered alongside it."""
    consultations = get_patient_consultations(patient_id)  # most-recent-first
    allergies     = get_allergies(patient_id)
    conditions    = get_chronic_conditions(patient_id)
    recent_vitals = get_most_recent_vitals_for_patient(patient_id)
    med_history   = get_medication_history(patient_id)

    if not consultations and not allergies and not conditions and not med_history:
        return "Not enough confirmed clinical data on file yet to generate an overview."

    parts = []
    if allergies:
        parts.append("Allergies: " + ", ".join(f"{a['allergen']} ({a['severity']})" for a in allergies))
    if conditions:
        parts.append("Chronic conditions: " + ", ".join(c["condition"] for c in conditions))

    if recent_vitals:
        v = dict(recent_vitals)
        vital_bits = []
        if v.get("bp_systolic") and v.get("bp_diastolic"):
            vital_bits.append(f"BP {int(v['bp_systolic'])}/{int(v['bp_diastolic'])} mmHg")
        for key in ("blood_sugar", "heart_rate", "temperature", "spo2", "weight_kg", "bmi"):
            if v.get(key) is not None:
                vital_bits.append(f"{key}: {v[key]}")
        if vital_bits:
            parts.append("Most recent vitals: " + ", ".join(vital_bits))

    if med_history:
        # Keep only the latest record per drug name so a long-running
        # prescription renewed at several visits isn't repeated once per visit.
        latest_by_name = {}
        for m in med_history:
            latest_by_name[_med_key(m)] = m
        med_bits = [f"{m['name']} ({m['dosage'] or '—'}, {m['frequency'] or '—'})" for m in latest_by_name.values()]
        parts.append("Medications on record: " + "; ".join(med_bits))

    # Cap to the 8 most recent consultations to keep the prompt a sane size,
    # then present them oldest-first so the model can describe a trend.
    recent_consults = list(reversed(consultations[:8]))
    for c in recent_consults:
        rec_at = (c["recorded_at"] or "")[:10]
        parts.append(f"Consultation {rec_at} ({c['department'] or '—'}): {c['structured_summary']}")

    user_content = "\n\n".join(parts)

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": PATIENT_OVERVIEW_SYSTEM_PROMPT},
            {"role": "user",   "content": user_content},
        ],
        temperature=0.2,
    )
    result = response.choices[0].message.content
    if not result or not result.strip():
        raise RuntimeError("Empty overview response.")
    return result.strip()

def render_full_history_tab(patient_id: int) -> None:
    st.subheader("🕘 Full Patient History")
    st.caption("A single chronological view of everything on record for this patient, "
               "plus an AI-written overview generated only from already-confirmed data.")

    # ── AI Overview — visually separated from, and clearly labeled as
    # distinct from, the ground-truth timeline below it. ──
    st.markdown("### 🤖 AI-Generated Overview")
    overview_key = f"patient_overview_{patient_id}"
    with st.container(border=True):
        st.caption("⚠️ Written by AI from the confirmed structured data below it — not a "
                   "substitute for reading the timeline. Always verify against the records underneath.")
        cached = st.session_state.get(overview_key)
        if cached:
            st.markdown(cached)
        else:
            st.caption("No overview generated yet for this patient.")
        btn_label = "🔄 Regenerate Overview" if cached else "🤖 Generate AI Overview"
        if st.button(btn_label, key=f"gen_overview_{patient_id}"):
            try:
                groq_client = get_groq_client()
                with st.spinner("Building overview from confirmed records..."):
                    overview = generate_patient_overview(patient_id, groq_client)
                st.session_state[overview_key] = overview
                st.rerun()
            except Exception as e:
                st.error(f"Couldn't generate overview: {e}")

    st.divider()

    # ── Medication changes across visits — structured-data diff, no AI. ──
    st.markdown("### 💊 Medication Changes Across Visits")
    med_diffs = [d for d in diff_medication_history(patient_id) if d["started"] or d["stopped"] or d["changed"]]
    if not med_diffs:
        st.caption("No medication changes recorded across consultations yet.")
    else:
        for d in med_diffs:
            date_label = (d["date"] or "")[:10] or "—"
            with st.container(border=True):
                st.markdown(f"**🗓️ {date_label}**")
                for m in d["started"]:
                    st.markdown(f"- 🟢 Started **{m['name']}** ({m['dosage'] or '—'}, {m['frequency'] or '—'})")
                for m in d["stopped"]:
                    st.markdown(f"- 🔴 Stopped **{m['name']}**")
                for prev_m, cur_m in d["changed"]:
                    st.markdown(
                        f"- 🟡 Changed **{cur_m['name']}**: "
                        f"{prev_m['dosage'] or '—'} / {prev_m['frequency'] or '—'} → "
                        f"{cur_m['dosage'] or '—'} / {cur_m['frequency'] or '—'}"
                    )

    st.divider()

    # ── Ground-truth chronological timeline ──
    st.markdown("### 📜 Chronological Timeline")
    st.caption("Ground truth — every entry below traces back to a single confirmed record.")
    events = build_patient_timeline(patient_id)
    if not events:
        st.info("No records on file for this patient yet.")
        return

    newest_first = st.toggle("Newest first", value=True, key=f"history_order_{patient_id}")
    ordered = list(reversed(events)) if newest_first else events
    for ev in ordered:
        _render_timeline_event(ev)

_TIMELINE_TYPE_ICON = {
    "consultation": "🎙️", "vitals": "🩺", "lab_value": "🧪",
    "lab_result": "📁", "allergy": "⚠️", "chronic_condition": "🔶", "followup": "📅",
}

def _render_timeline_event(ev: dict) -> None:
    etype, row = ev["type"], ev["row"]
    icon = _TIMELINE_TYPE_ICON.get(etype, "•")
    date_label = (ev["date"] or "")[:19].replace("T", " ") or "—"

    if etype == "consultation":
        c = row
        with st.expander(f"{icon} {date_label} · Consultation — {c['staff_name'] or '—'} ({c['department'] or '—'})"):
            vitals_row = get_vitals_for_consultation(c["id"])
            if vitals_row:
                st.markdown("**🔬 Vitals**")
                render_vitals_card(vitals_row)
                st.divider()
            meds = get_medications_for_consultation(c["id"])
            if meds:
                st.markdown("**💊 Medications**")
                for m in meds:
                    flag = " ⚠️ *(unverified)*" if m["uncertain"] else ""
                    st.markdown(f"- **{m['name']}** | {m['dosage'] or '—'} | {m['frequency'] or '—'} | {m['duration'] or '—'}{flag}")
                st.divider()
            st.markdown("**📋 Structured Summary**")
            st.markdown(c["structured_summary"])
            if c["narrative_summary"]:
                st.divider()
                st.markdown("**📝 Narrative**")
                st.markdown(c["narrative_summary"])

    elif etype == "vitals":
        v = row
        with st.expander(f"{icon} {date_label} · Standalone Vitals — {v['staff_name'] or '—'}"):
            render_vitals_card(v)

    elif etype == "lab_value":
        l = row
        with st.expander(f"{icon} {date_label} · Lab Value — {l['test_name']}"):
            unit_str = f" {l['unit']}" if l["unit"] else ""
            st.markdown(f"**{l['test_name']}:** {l['value']}{unit_str}  ·  Flag: {l['flag'] or '—'}")
            st.caption(f"Reference range: {l['reference_range'] or 'N/A'} · Logged by: {l['staff_name'] or '—'}")

    elif etype == "lab_result":
        r = row
        with st.expander(f"{icon} {date_label} · Lab Document — {r['file_name']}"):
            st.caption(r["notes"] or "No notes.")

    elif etype == "allergy":
        a = row
        with st.expander(f"{icon} {date_label} · Allergy Recorded — {a['allergen']}"):
            st.markdown(f"**Severity:** {a['severity']} · **Reaction:** {a['reaction'] or '—'}")
            st.caption(f"Added by: {a['added_by_name'] or '—'}")

    elif etype == "chronic_condition":
        cc = row
        with st.expander(f"{icon} {date_label} · Chronic Condition — {cc['condition']}"):
            st.markdown(f"Since: {cc['since'] or '—'}")
            if cc["notes"]:
                st.caption(cc["notes"])
            st.caption(f"Added by: {cc['added_by_name'] or '—'}")

    elif etype == "followup":
        f = row
        badge = {"completed": "🟢 Completed", "missed": "🔴 Missed"}.get(f["status"], "🟠 Pending")
        with st.expander(f"{icon} {date_label} · Follow-up Scheduled — Due {f['due_date']} ({badge})"):
            st.caption(f"Notes: {f['notes'] or '—'} · By: {f['staff_name'] or '—'}")

# ── PDF & Prescription ────────────────────────────────────────────────────────
def generate_pdf(consultation_id: int) -> bytes:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, HRFlowable, Table, TableStyle)
        from reportlab.lib import colors
        import io

        c = get_consultation_by_id(consultation_id)
        if not c: raise RuntimeError("Consultation not found.")
        
        pid = c["patient_id"]
        vitals_row = get_vitals_for_consultation(consultation_id)
        medications = get_medications_for_consultation(consultation_id)
        allergies = get_allergies(pid)
        conditions = get_chronic_conditions(pid)

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=2*cm, leftMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm)
        styles = getSampleStyleSheet()
        story = []

        title_s   = ParagraphStyle("t", parent=styles["Title"],   fontSize=18, spaceAfter=4)
        heading_s = ParagraphStyle("h", parent=styles["Heading2"],fontSize=12, spaceAfter=6, textColor=colors.HexColor("#1a5276"))
        body_s    = ParagraphStyle("b", parent=styles["Normal"],  fontSize=10, spaceAfter=4, leading=16)
        alert_s   = ParagraphStyle("a", parent=styles["Normal"],  fontSize=10, spaceAfter=4, textColor=colors.HexColor("#c0392b"), leading=16)
        warn_s    = ParagraphStyle("w", parent=styles["Normal"],  fontSize=10, spaceAfter=4, textColor=colors.HexColor("#d35400"), leading=16)
        meta_s    = ParagraphStyle("m", parent=styles["Normal"],  fontSize=9,  textColor=colors.grey)

        story.append(Paragraph("Ghalib Medical", title_s))
        story.append(Paragraph("Clinical Consultation Report", heading_s))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1a5276")))
        story.append(Spacer(1, 0.4*cm))

        recorded_at = c["recorded_at"][:19].replace("T", " ")
        story.append(Paragraph(f"<b>Patient:</b> {c['patient_name']}", body_s))
        story.append(Paragraph(f"<b>MRN:</b> {c['mrn']}", body_s))
        story.append(Paragraph(f"<b>Seen by:</b> {c['staff_name']} · {c['department']} · {c['role']}", body_s))
        story.append(Paragraph(f"<b>Date:</b> {recorded_at}", body_s))
        story.append(Spacer(1, 0.3*cm))

        if allergies:
            allergen_str = ", ".join(f"{a['allergen']} ({a['severity']})" for a in allergies)
            story.append(Paragraph(f"⚠️ ALLERGIES: {allergen_str}", alert_s))
        if conditions:
            cond_str = ", ".join(cond["condition"] for cond in conditions)
            story.append(Paragraph(f"🔶 CHRONIC CONDITIONS: {cond_str}", warn_s))
            
        story.append(Spacer(1, 0.3*cm))
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))
        story.append(Spacer(1, 0.3*cm))

        if vitals_row:
            v = dict(vitals_row)
            vital_data = [["Vital", "Value"]]
            if v.get("bp_systolic") and v.get("bp_diastolic"):
                vital_data.append(["Blood Pressure", f"{int(v['bp_systolic'])}/{int(v['bp_diastolic'])} mmHg"])
            for key, (label, unit) in VITAL_LABELS.items():
                if key in _VITALS_NON_DISPLAY: continue
                val = v.get(key)
                if val is None: continue
                suffix = f" {unit}" if unit else ""
                extra = f" ({v['blood_sugar_type']})" if key == "blood_sugar" and v.get("blood_sugar_type") else ""
                vital_data.append([label, f"{val}{suffix}{extra}"])
                
            if len(vital_data) > 1:
                story.append(Paragraph("Vitals", heading_s))
                story.append(Paragraph(vitals_source_label(v), meta_s))
                t = Table(vital_data, colWidths=[8*cm, 8*cm])
                t.setStyle(TableStyle([
                    ("BACKGROUND",     (0, 0), (-1, 0),  colors.HexColor("#1a5276")),
                    ("TEXTCOLOR",      (0, 0), (-1, 0),  colors.white),
                    ("FONTSIZE",       (0, 0), (-1, -1), 9),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eaf0fb")]),
                    ("GRID",          (0, 0), (-1, -1),  0.3, colors.lightgrey),
                    ("PADDING",       (0, 0), (-1, -1),  4),
                ]))
                story.append(t)
                story.append(Spacer(1, 0.4*cm))

        if medications:
            story.append(Paragraph("Medications", heading_s))
            med_data = [["Medicine", "Dosage", "Frequency", "Duration", "Instructions"]]
            for m in medications:
                label = m["name"] + (" (unverified)" if m["uncertain"] else "")
                med_data.append([label, m["dosage"] or "—", m["frequency"] or "—", m["duration"] or "—", m["instructions"] or "—"])
            mt = Table(med_data, colWidths=[3.5*cm, 2.7*cm, 3*cm, 2.3*cm, 4.5*cm])
            mt.setStyle(TableStyle([
                ("BACKGROUND",     (0, 0), (-1, 0),  colors.HexColor("#1a5276")),
                ("TEXTCOLOR",      (0, 0), (-1, 0),  colors.white),
                ("FONTSIZE",       (0, 0), (-1, -1), 9),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eaf0fb")]),
                ("GRID",          (0, 0), (-1, -1),  0.3, colors.lightgrey),
                ("PADDING",       (0, 0), (-1, -1),  4),
            ]))
            story.append(mt)
            story.append(Spacer(1, 0.4*cm))

        story.append(Paragraph("Structured Clinical Summary", heading_s))
        for line in c["structured_summary"].split("\n"):
            if line.strip(): story.append(Paragraph(line.strip(), body_s))
        story.append(Spacer(1, 0.4*cm))

        if c["narrative_summary"]:
            story.append(Paragraph("Narrative Summary", heading_s))
            story.append(Paragraph(c["narrative_summary"], body_s))
            story.append(Spacer(1, 0.4*cm))

        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))
        story.append(Spacer(1, 0.2*cm))
        story.append(Paragraph(f"Generated by Ghalib Medical v1.0 · {datetime.now().strftime('%Y-%m-%d %H:%M')}", meta_s))
        
        doc.build(story)
        return buffer.getvalue()
    except ImportError:
        raise RuntimeError("reportlab not installed. Run: pip install reportlab")

def generate_html_prescription(c, medications) -> str:
    c_dict = dict(c)
    if medications:
        rows = "".join(
            f"""<tr>
                <td style='border:1px solid #ddd;padding:10px;'>{m['name']}</td>
                <td style='border:1px solid #ddd;padding:10px;'>{m['dosage'] or '-'}</td>
                <td style='border:1px solid #ddd;padding:10px;'>{m['frequency'] or '-'}</td>
                <td style='border:1px solid #ddd;padding:10px;'>{m['duration'] or '-'}</td>
                <td style='border:1px solid #ddd;padding:10px;'>{m['instructions'] or '-'}</td>
            </tr>""" for m in medications
        )
    else:
        rows = ("<tr><td colspan='5' style='border:1px solid #ddd;padding:10px;"
                "text-align:center;'>No medications recorded</td></tr>")
                
    recorded_date = c_dict.get("recorded_at", "")[:19].replace("T", " ") or "—"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Prescription — Ghalib Medical</title></head><body style="font-family:Arial,sans-serif;max-width:800px;margin:40px auto;padding:20px;">  <div style="text-align:center;border-bottom:3px solid #1a5276;padding-bottom:10px;margin-bottom:30px;">    <h1 style="color:#1a5276;margin:0;">Ghalib Medical</h1>    <p style="margin:5px 0;color:#555;">Clinical Prescription</p>  </div>  <div style="display:flex;justify-content:space-between;margin-bottom:30px;line-height:1.8;">    <div>      <p style="margin:0;"><strong>Patient:</strong> {c_dict.get('patient_name','—')}</p>      <p style="margin:0;"><strong>MRN:</strong> {c_dict.get('mrn','—')}</p>    </div>    <div style="text-align:right;">      <p style="margin:0;"><strong>Doctor:</strong> {c_dict.get('staff_name','—')} ({c_dict.get('department','—')})</p>      <p style="margin:0;"><strong>Date:</strong> {recorded_date}</p>    </div>  </div>  <h3 style="color:#1a5276;">Rx / Medications</h3>  <table style="width:100%;border-collapse:collapse;margin-bottom:40px;">    <thead><tr style="background:#eaf0fb;">      <th style="border:1px solid #ddd;padding:10px;text-align:left;">Medicine</th>      <th style="border:1px solid #ddd;padding:10px;text-align:left;">Dosage</th>      <th style="border:1px solid #ddd;padding:10px;text-align:left;">Frequency</th>      <th style="border:1px solid #ddd;padding:10px;text-align:left;">Duration</th>      <th style="border:1px solid #ddd;padding:10px;text-align:left;">Instructions</th>    </tr></thead>    <tbody>{rows}</tbody>  </table>  <div style="border-top:1px solid #ccc;padding-top:15px;text-align:center;">    <p style="font-size:12px;color:#888;">      ⚠️ This prescription was AI-assisted. Please verify all medications before dispensing.    </p>  </div></body></html>"""

# ── Patient Portal (Read Only) ────────────────────────────────────────────────
def render_patient_portal(token: str) -> None:
    patient = get_patient_by_token(token)
    if not patient:
        st.error("Invalid or expired portal link.")
        st.stop()

    # Language Toggle
    col1, col2 = st.columns([8, 2])
    with col1:
        st.title("🏥 Patient Portal")
    with col2:
        lang = st.radio("Language / زبان", ["English", "اردو"], horizontal=True, label_visibility="collapsed")

    def tr(text): return translate_text(text, lang)

    st.subheader(f"👤 {patient['name']}")
    st.caption(f"MRN: {patient['mrn']} | {tr('DOB')}: {patient['date_of_birth'] or '—'}")
    st.divider()

    # Fetch data
    consultations = get_patient_consultations(patient['id'])
    allergies = get_allergies(patient['id'])
    conditions = get_chronic_conditions(patient['id'])
    lab_results = get_lab_results(patient['id'])

    if allergies:
        al_str = ", ".join(f"{a['allergen']} ({a['severity']})" for a in allergies)
        st.warning(f"**{tr('ALLERGIES')}**: {tr(al_str)}")
    if conditions:
        c_str = ", ".join(c['condition'] for c in conditions)
        st.info(f"**{tr('CHRONIC CONDITIONS')}**: {tr(c_str)}")

    tabs = st.tabs([tr("📋 Consultations"), tr("📈 Vitals Trends"), tr("🧪 Lab Results")])

    with tabs[0]:
        if not consultations:
            st.info(tr("No consultations recorded."))
        for c in consultations:
            rec_at = c['recorded_at'][:19].replace('T', ' ')
            with st.expander(f"🗓️ {rec_at} - {c['staff_name']} ({c['department']})"):
                vitals_row = get_vitals_for_consultation(c['id'])
                if vitals_row:
                    st.markdown(f"**{tr('Vitals')}**")
                    render_vitals_card(vitals_row)
                    st.divider()
                portal_meds = get_medications_for_consultation(c['id'])
                if portal_meds:
                    st.markdown(f"**{tr('Medications')}**")
                    for m in portal_meds:
                        st.markdown(f"- **{tr(m['name'])}** | {tr(m['dosage']) or '—'} | {tr(m['frequency']) or '—'} | {tr(m['duration']) or '—'}" + (f" | {tr(m['instructions'])}" if m['instructions'] else ""))
                    st.divider()
                st.markdown(f"**{tr('Clinical Summary')}**")
                st.markdown(tr(c['structured_summary']))

    with tabs[1]:
        render_vitals_trends(patient['id'])

    with tabs[2]:
        if not lab_results:
            st.info(tr("No lab results available."))
        for r in lab_results:
            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.markdown(f"**{r['file_name']}**")
                    st.caption(f"Date: {r['uploaded_at'][:19].replace('T', ' ')}")
                with c2:
                    st.download_button(tr("Download"), bytes(r['file_data']), file_name=r['file_name'], mime=r['file_type'], key=f"portal_lab_{r['id']}")

    st.stop()


# ── Sidebar ───────────────────────────────────────────────────────────────────
def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## 🏥 Ghalib Medical")
        st.divider()
        check_session_timeout()
        
        staff = current_staff()
        if staff:
            badge = "🔑 Admin" if staff["role"] == "Admin" else f"👤 {staff['role']}"
            st.success(f"{badge}\n\n**{staff['name']}**\n\n{staff['department']}")
            if st.button("🔓 Sign out", use_container_width=True):
                log_audit("SIGN_OUT", staff_id=st.session_state.active_staff_id)
                st.session_state.active_staff_id = None
                go_to("home")
        else:
            st.warning("Not signed in")
            
        st.divider()
        if st.button("🏠 Home", use_container_width=True): go_to("home")
        if st.button("🔍 Find Patient", use_container_width=True): go_to("search")
        if st.button("➕ Register Patient", use_container_width=True): go_to("register_patient")
        
        if staff:
            if st.button("📅 Follow-up Dashboard", use_container_width=True): go_to("followups_dashboard")
            
        if staff and staff["role"] == "Admin":
            st.divider()
            st.caption("Admin tools")
            if st.button("📊 Dashboard",    use_container_width=True): go_to("dashboard")
            if st.button("👥 Manage Staff", use_container_width=True): go_to("manage_staff")
            if st.button("🗂️ Manage Patients", use_container_width=True): go_to("manage_patients")
            if st.button("📜 Audit Log",    use_container_width=True): go_to("audit_log")
            if st.button("💾 Backup Now",   use_container_width=True):
                with st.spinner("Running backup..."):
                    try:
                        path = run_backup()
                        log_audit("MANUAL_BACKUP", staff_id=st.session_state.active_staff_id, details=f"Saved to {path}")
                        st.success("✅ Backup complete.")
                    except Exception as e:
                        st.error(f"Backup failed: {e}")
                        
        st.divider()
        if os.getenv("GROQ_API_KEY"):
            st.success("✅ Groq connected")
        else:
            st.error("⚠️ Groq API key missing in .env")

# ── Pages ─────────────────────────────────────────────────────────────────────
def page_home() -> None:
    st.title("🏥 Ghalib Medical")
    st.write("Clinical conversation summarizer · Urdu / English")
    st.divider()
    
    if not st.session_state.active_staff_id:
        st.subheader("Sign in to continue")
        all_staff = get_active_staff()
        
        if len(all_staff) == 1 and all_staff[0]['name'] == 'Super Admin' and all_staff[0]['pin'] == '1234':
            st.info("💡 Default login: **Super Admin** | PIN: **1234**")

        options = {f"{s['name']} — {s['role']} · {s['department']}": s["id"] for s in all_staff}
        selected = st.selectbox("Select your name", list(options.keys()))
        pin = st.text_input("4-digit PIN", type="password", max_chars=4)
        
        if st.button("Sign In", type="primary"):
            sid = options[selected]
            success, err_msg = verify_staff_pin(sid, pin)
            if success:
                st.session_state.active_staff_id = sid
                log_audit("SIGN_IN", staff_id=sid)
                st.rerun()
            else:
                log_audit("FAILED_SIGN_IN", staff_id=sid, details=err_msg)
                st.error(err_msg)
    else:
        staff = current_staff()
        st.success(f"Welcome, {staff['name']}!")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔍 Find / Search Patient", use_container_width=True, type="primary"):
                go_to("search")
        with col2:
            if st.button("➕ Register New Patient", use_container_width=True):
                go_to("register_patient")

def page_search() -> None:
    require_login()
    st.title("🔍 Find Patient")
    st.divider()

    st.markdown("**🎙️ Search by voice**")
    st.caption("Say the patient's name or MRN")
    voice_audio = audiorecorder(start_prompt="🎙️ Start", stop_prompt="⏹️ Stop", key="voice_search_recorder")
    
    if len(voice_audio) > 0:
        import hashlib as _hl
        raw = voice_audio.export().read()
        audio_hash = _hl.md5(raw).hexdigest()
        
        if audio_hash != st.session_state.voice_search_audio_hash:
            st.session_state.voice_search_audio_hash = audio_hash
            with st.spinner("Processing voice input..."):
                tmp_path = None
                try:
                    groq_client = get_groq_client()
                    with tempfile.NamedTemporaryFile(delete=False, prefix=TEMP_FILE_PREFIX + "search_", suffix=".wav") as tmp:
                        tmp.write(raw)
                        tmp_path = tmp.name
                    spoken = transcribe(tmp_path)
                    
                    if spoken:
                        norm = groq_client.chat.completions.create(
                            model="llama-3.3-70b-versatile",
                            messages=[
                                {"role": "system", "content": "You are a transcription normalizer for a Pakistani hospital search. The user spoke a patient name or MRN. Transliterate Urdu names to standard Pakistani English spelling. Output ONLY the final English search string, no quotes."},
                                {"role": "user", "content": spoken},
                            ],
                            temperature=0.0,
                        )
                        st.session_state.voice_search_result = norm.choices[0].message.content.strip()
                except Exception as e:
                    st.error(f"Voice search failed: {e}")
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        os.remove(tmp_path)

    st.markdown("---")
    default_query = st.session_state.get("voice_search_result", "")
    query = st.text_input("Search by name, MRN, or cell number", value=default_query, placeholder="e.g. Ahmed, GHL-2026-00001, 03001234567")
    
    if query:
        results = search_patients(query)
        if results:
            st.success(f"{len(results)} patient(s) found")
            for p in results:
                with st.container(border=True):
                    c1, c2 = st.columns([3, 1])
                    with c1:
                        st.markdown(f"**{p['name']}**")
                        st.caption(f"MRN: {p['mrn']} · Cell: {p['cell_number'] or '—'} · DOB: {p['date_of_birth'] or '—'}")
                    with c2:
                        if st.button("View Record", key=f"view_{p['mrn']}"):
                            st.session_state.voice_search_result = ""
                            go_to("patient_record", active_patient_mrn=p["mrn"])
        else:
            st.warning("No patients found.")
            if st.button("➕ Register as new patient"): go_to("register_patient")

def render_duplicate_check_review(pending: dict) -> None:
    """Shown only when find_possible_duplicate_patients() found at least one
    plausible match for what was just typed into the registration form.
    Nothing is written to the patients table until the staff member
    explicitly picks one of the options below -- same Process → Review →
    Confirm shape used everywhere else AI/heuristics surface something for a
    human to act on in this app, just triggered by a field match here
    instead of a transcript."""
    st.warning(
        f"⚠️ Found {len(pending['matches'])} existing patient record(s) that may be this "
        f"same person. Review below before creating a new record, so their history doesn't "
        f"end up split across two MRNs."
    )

    for m in pending["matches"]:
        p = m["patient"]
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
            with c1:
                inactive_badge = " 🚫 DEACTIVATED" if not p["is_active"] else ""
                st.markdown(f"**{p['name']}**{inactive_badge} · MRN: {p['mrn']}")
                st.caption(f"Cell: {p['cell_number'] or '—'} · DOB: {p['date_of_birth'] or '—'} · "
                           f"Registered: {(p['created_at'] or '')[:10] or '—'}")
                st.caption("Matched on: " + ", ".join(m["reasons"]))
            with c2:
                if st.button("👁️ Use this record", key=f"use_existing_{p['id']}", use_container_width=True):
                    st.session_state.pending_registration = None
                    go_to("patient_record", active_patient_mrn=p["mrn"])

    st.divider()
    col_new, col_back = st.columns(2)
    with col_new:
        if st.button("➕ No, this is a different person — register as new", type="primary", use_container_width=True):
            mrn = register_patient(pending["name"], pending["cell"], pending["dob_str"],
                                    pending["gender"], pending["address"])
            log_audit("PATIENT_REGISTERED", staff_id=st.session_state.active_staff_id,
                       details=f"MRN: {mrn}, Name: {pending['name']} "
                                f"(registered despite {len(pending['matches'])} possible duplicate match(es))")
            st.session_state.pending_registration = None
            st.success(f"Patient registered! MRN: **{mrn}**")
            st.balloons()
            go_to("patient_record", active_patient_mrn=mrn)
    with col_back:
        if st.button("↩️ Go back and edit details", use_container_width=True):
            st.session_state.pending_registration = None
            st.rerun()

def page_register_patient() -> None:
    require_login()
    st.title("➕ Register New Patient")
    st.divider()

    pending = st.session_state.get("pending_registration")
    if pending:
        render_duplicate_check_review(pending)
        return

    with st.form("reg_patient"):
        name = st.text_input("Full Name *")
        c1, c2 = st.columns(2)
        with c1:
            cell = st.text_input("Cell Number", placeholder="e.g. 0300 1234567")
            dob  = st.date_input("Date of Birth", value=None,
                                  min_value=datetime(1900, 1, 1).date(),
                                  max_value=datetime.now().date())
        with c2:
            gender  = st.selectbox("Gender", ["", "Male", "Female", "Other"])
            address = st.text_area("Address", height=80)

        if st.form_submit_button("Register Patient", type="primary"):
            cell_ok, cell_err = validate_cell_number(cell)
            dob_ok, dob_err = validate_date_of_birth(dob)
            if not name.strip():
                st.error("Full name is required.")
            elif not cell_ok:
                st.error(cell_err)
            elif not dob_ok:
                st.error(dob_err)
            else:
                dob_str = dob.isoformat() if dob else ""
                matches = find_possible_duplicate_patients(name, cell.strip(), dob_str)
                if matches:
                    # Hold off on creating anything -- park the validated
                    # form values and let the review screen above decide
                    # what happens next.
                    st.session_state.pending_registration = {
                        "name": name, "cell": cell.strip(), "dob_str": dob_str,
                        "gender": gender, "address": address, "matches": matches,
                    }
                    st.rerun()
                else:
                    mrn = register_patient(name, cell.strip(), dob_str, gender, address)
                    log_audit("PATIENT_REGISTERED", staff_id=st.session_state.active_staff_id, details=f"MRN: {mrn}, Name: {name}")
                    st.success(f"Patient registered! MRN: **{mrn}**")
                    st.balloons()
                    go_to("patient_record", active_patient_mrn=mrn)

def page_patient_record() -> None:
    require_login()
    mrn = st.session_state.active_patient_mrn
    if not mrn:
        go_to("search")
        return
        
    patient = get_patient_by_mrn(mrn)
    if not patient:
        st.error("Patient not found.")
        return
        
    log_audit("PATIENT_VIEWED", staff_id=st.session_state.active_staff_id, patient_id=patient["id"])
    st.title(f"👤 {patient['name']}")
    st.caption(f"MRN: {patient['mrn']} · Gender: {patient['gender'] or '—'} · DOB: {patient['date_of_birth'] or '—'}")

    if not patient["is_active"]:
        st.error("🚫 This patient record has been deactivated by an Admin (e.g. a duplicate or "
                 "mistaken registration) and no longer appears in normal search.")

    render_patient_flags(patient["id"])
    recent_vitals = get_most_recent_vitals_for_patient(patient["id"])
    if recent_vitals:
        recent_at = recent_vitals["consult_date"][:19].replace("T", " ")
        st.info(f"Most recent vitals: {recent_at} by {recent_vitals['staff_name'] or '—'}")
    else:
        st.caption("Most recent vitals: none recorded yet.")
    st.divider()
    
    admin = is_admin(st.session_state.active_staff_id)
    
    # Updated Tab List
    tab_names = ["📋 Consultations", "📈 Vitals Trends", "⚠️ Allergies & Conditions", "🩺 Record/Enter Vitals", "🎙️ New Consultation", "🧪 Lab Results", "📅 Follow-ups", "📱 Patient Portal QR", "🕘 Full History"]
    if admin: tab_names.append("✏️ Edit Info")
    tabs = st.tabs(tab_names)

    # ── Consultations ──
    with tabs[0]:
        consultations = get_patient_consultations(patient["id"])
        if not consultations:
            st.info("No consultations recorded yet.")
        else:
            for c in consultations:
                recorded_at = c["recorded_at"][:19].replace("T", " ")
                with st.expander(f"🗓️ {recorded_at} · {c['staff_name']} ({c['department']} · {c['role']})"):
                    vitals_row = get_vitals_for_consultation(c["id"])
                    if vitals_row:
                        st.markdown("**🔬 Vitals**")
                        render_vitals_card(vitals_row)
                        st.divider()
                    consult_meds = get_medications_for_consultation(c["id"])
                    if consult_meds:
                        st.markdown("**💊 Medications**")
                        for m in consult_meds:
                            flag = " ⚠️ *(unverified)*" if m["uncertain"] else ""
                            instr = f" | *{m['instructions']}*" if m["instructions"] else ""
                            st.markdown(f"- **{m['name']}** | {m['dosage'] or '—'} | {m['frequency'] or '—'} | {m['duration'] or '—'}{instr}{flag}")
                        st.divider()
                    st.markdown("**📋 Structured Clinical Summary**")
                    st.markdown(c["structured_summary"])
                    if c["narrative_summary"]:
                        st.divider()
                        st.markdown("**📝 Narrative Summary**")
                        st.markdown(c["narrative_summary"])
                    st.divider()
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        try:
                            pdf_bytes = generate_pdf(c["id"])
                            st.download_button("📄 Export PDF", data=pdf_bytes, file_name=f"{mrn}_consult_{c['id']}.pdf", mime="application/pdf", key=f"pdf_{c['id']}", use_container_width=True)
                        except Exception as e:
                            st.caption(f"PDF unavailable: {e}")
                    with col2:
                        if has_permission(current_staff(), "PRESCRIBE"):
                            try:
                                consult_meds = get_medications_for_consultation(c["id"])
                                html_rx = generate_html_prescription(c, consult_meds)
                                st.download_button("📋 Prescription", data=html_rx, file_name=f"{mrn}_rx_{c['id']}.html", mime="text/html", key=f"rx_{c['id']}", use_container_width=True)
                            except Exception as e:
                                st.caption(f"Prescription unavailable: {e}")
                        else:
                            st.caption("🔒 Doctor/Admin only")
                    with col3:
                        if c["audio_path"] and os.path.exists(c["audio_path"]):
                            with open(c["audio_path"], "rb") as af:
                                st.download_button("🎵 Download Audio", data=af.read(), file_name=f"{mrn}_audio_{c['id']}.wav", mime="audio/wav", key=f"audio_{c['id']}", use_container_width=True)

    # ── Vitals trends ──
    with tabs[1]:
        st.subheader("📈 Vitals Over Time")
        render_vitals_trends(patient["id"])

    # ── Allergies & Conditions ──
    with tabs[2]:
        render_flags_management(patient["id"], st.session_state.active_staff_id)

    # ── Record / Enter Vitals ──
    with tabs[3]:
        st.subheader("🩺 Record/Enter Vitals")
        st.caption("Standalone intake. Saves vitals without a consultation_id.")
        intake_staff = current_staff()

        if not has_permission(intake_staff, "VITALS_INTAKE"):
            st.info(f"🔒 Recording intake vitals requires a Doctor, Nurse, or Technician account. "
                    f"Your role ({intake_staff['role']}) doesn't have this permission — contact an Admin if this seems wrong.")
        else:
            render_vitals_intake_tab_body(patient, intake_staff)

    # ── New Consultation ──
    with tabs[4]:
        staff = current_staff()

        st.info("Need to record vitals only, with no consultation attached? Use the "
                "**🩺 Record/Enter Vitals** tab instead — this tab is for full AI-assisted "
                "consultations.")

        st.divider()
        active_draft = st.session_state.get("consult_draft")

        if active_draft and active_draft["patient_id"] != patient["id"]:
            st.warning("⚠️ There's an unsaved consultation in progress for another patient. "
                       "Finish or discard it before starting a new one here.")
            if st.button("↩️ Discard that pending consultation"):
                discard_consult_draft()
                st.rerun()

        elif active_draft and active_draft["patient_id"] == patient["id"]:
            if has_permission(staff, "RECORD_CONSULTATION"):
                render_consult_review(active_draft)
            else:
                st.info("⏳ A consultation recording is pending a doctor's review for this patient. "
                        "Ask a Doctor (or Admin) to confirm or discard it before continuing here.")

        elif not has_permission(staff, "RECORD_CONSULTATION"):
            st.info("🔒 Recording a full AI-assisted consultation requires a Doctor or Admin account. "
                    "Use **🩺 Record/Enter Vitals** for intake instead.")

        else:
            st.info(f"Recording as: **{staff['name']}** · {staff['role']} · {staff['department']}")
            recorder_version = st.session_state.get("consult_recorder_version", 0)
            mode = st.radio("Input method", ["🎙️ Record Live", "📁 Upload File"], horizontal=True)
            audio_bytes = None
            audio_ext = ".wav"

            if mode == "🎙️ Record Live":
                audio = audiorecorder("🎙️ Start Recording", "⏹️ Stop Recording",
                                       key=f"consult_recorder_{patient['id']}_{recorder_version}")
                if len(audio) > 0:
                    audio_bytes = audio.export().read()
                    st.audio(audio_bytes, format="audio/wav")
                    st.success("✅ Recording captured.")
            else:
                uploaded = st.file_uploader("Upload audio", type=["mp3", "wav", "m4a"],
                                             key=f"upload_{patient['id']}_{recorder_version}")
                if uploaded:
                    if uploaded.size > MAX_FILE_SIZE_BYTES:
                        st.error("File exceeds 25 MB limit.")
                    else:
                        audio_bytes = uploaded.getbuffer().tobytes()
                        audio_ext = Path(uploaded.name).suffix or ".wav"
                        st.audio(audio_bytes)

            if audio_bytes:
                if st.button("⚡ Process Recording", type="primary"):
                    require_permission("RECORD_CONSULTATION")
                    try:
                        start_consult_draft(patient["id"], st.session_state.active_staff_id, audio_bytes, audio_ext)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error processing recording: {e}")

    # ── Lab Results & Values ──
    with tabs[5]:
        st.subheader("📊 Structured Lab Trends")

        lab_vals = get_lab_values_history(patient["id"])
        if lab_vals:
            import pandas as pd
            df_labs = pd.DataFrame([dict(r) for r in lab_vals])
            df_labs["date"] = pd.to_datetime(df_labs["recorded_at"].str[:19])

            unique_tests = sorted(df_labs["test_name"].unique().tolist())
            selected_test = st.selectbox("Select test to view trends", unique_tests, label_visibility="collapsed")

            if selected_test:
                # Already ordered ascending by recorded_at from the query, so the
                # last row for this test is genuinely the latest reading.
                test_rows  = df_labs[df_labs["test_name"] == selected_test]
                latest_val = test_rows.iloc[-1]

                # st.metric's delta arrow/color only activates for a number (or a
                # string with a leading +/-), so the actual numeric change between
                # readings drives the delta — but whether "up" is good or bad is
                # test-specific (rising HbA1c is bad; rising hemoglobin recovering
                # from Low is good), so the color has to come from comparing flag
                # severity between the two readings, not from the raw sign alone.
                delta_val = None
                d_color = "normal"  # Streamlit default; irrelevant when delta_val stays None

                if len(test_rows) >= 2:
                    prev_val  = test_rows.iloc[-2]
                    delta_val = round(float(latest_val["value"]) - float(prev_val["value"]), 2)

                    severity = {"Normal": 0, "Low": 1, "High": 1, "Critical": 2}
                    prev_sev = severity.get(prev_val["flag"], 0)
                    curr_sev = severity.get(latest_val["flag"], 0)

                    if curr_sev > prev_sev:
                        # Got worse — force red regardless of which way the value moved.
                        d_color = "inverse" if delta_val > 0 else "normal"
                    elif curr_sev < prev_sev:
                        # Got better — force green regardless of which way the value moved.
                        d_color = "normal" if delta_val > 0 else "inverse"
                    else:
                        # Same tier — don't paint a same-tier fluctuation as a win or a loss.
                        d_color = "off"

                FLAG_BADGES = {"Normal": "🟢 Normal", "Low": "🟡 Low", "High": "🟠 High", "Critical": "🔴 Critical"}

                c1, c2 = st.columns([1, 4])
                with c1:
                    unit_str = f" {latest_val['unit']}" if latest_val["unit"] else ""
                    st.metric(label=f"Latest {selected_test}", value=f"{latest_val['value']}{unit_str}",
                              delta=delta_val, delta_color=d_color)
                    st.markdown(FLAG_BADGES.get(latest_val["flag"], latest_val["flag"] or "—"))
                    st.caption(f"Ref: {latest_val['reference_range'] or 'N/A'}")
                    st.caption(f"Logged by: {latest_val['staff_name'] or '—'}")
                with c2:
                    chart = altair_trend_chart(test_rows, "value", selected_test, latest_val["unit"] or "", flag_col="flag")
                    if chart is not None:
                        st.altair_chart(chart, use_container_width=True)
                    else:
                        st.caption("Need at least one reading with a value to chart.")

            st.divider()
            st.markdown("#### 📋 Lab Panel by Date")
            df_panel = df_labs.copy()
            df_panel["draw_date"] = df_panel["date"].dt.strftime("%Y-%m-%d")
            draw_dates = sorted(df_panel["draw_date"].unique().tolist(), reverse=True)
            selected_draw = st.selectbox("Select draw date", draw_dates, key=f"lab_panel_date_{patient['id']}")
            panel = (
                df_panel[df_panel["draw_date"] == selected_draw]
                [["test_name", "value", "unit", "flag", "reference_range"]]
                .rename(columns={"test_name": "Test", "value": "Value", "unit": "Unit",
                                  "flag": "Flag", "reference_range": "Reference Range"})
            )
            st.dataframe(panel, hide_index=True, use_container_width=True)
        else:
            st.info("No structured lab values recorded yet.")

        with st.expander("➕ Add Lab Value"):
            with st.form("add_lab_value_form", clear_on_submit=True):
                c1, c2 = st.columns(2)
                with c1:
                    test_name = st.text_input("Test Name *", placeholder="e.g. HbA1c, Hemoglobin")
                    value = st.number_input("Value *", value=None, format="%.2f", step=0.1)
                    unit = st.text_input("Unit", placeholder="e.g. %, g/dL")
                with c2:
                    ref_range = st.text_input("Reference Range", placeholder="e.g. 4.0-5.6")
                    flag = st.selectbox("Flag", LAB_FLAG_OPTIONS)

                if st.form_submit_button("Save Lab Value", type="primary"):
                    require_permission("MANAGE_LABS")
                    if not test_name.strip():
                        st.error("Test name is required.")
                    elif value is None:
                        st.error("Value is required.")
                    else:
                        add_lab_value(patient["id"], st.session_state.active_staff_id, test_name.strip(), value, unit, ref_range, flag)
                        log_audit("LAB_VALUE_ADDED", staff_id=st.session_state.active_staff_id, patient_id=patient["id"], details=f"{test_name.strip()}: {value}{(' ' + unit) if unit else ''} ({flag})")
                        st.success(f"✅ {test_name.strip()} saved.")
                        st.rerun()

        with st.expander("🤖 Auto-Extract Lab Values from Report (AI)"):
            st.caption("Upload a lab report (PDF or photo) and let AI pull out the individual "
                       "test results for you to review before saving. This doesn't keep the "
                       "file itself on record — use **➕ Upload Lab Document** below for that.")
            extract_draft = st.session_state.get("lab_extract_draft")

            if extract_draft and extract_draft["patient_id"] != patient["id"]:
                st.warning("⚠️ There's an unreviewed lab extraction in progress for another patient.")
                if st.button("↩️ Discard that pending extraction", key=f"discard_other_lab_extract_{patient['id']}"):
                    st.session_state.lab_extract_draft = None
                    st.rerun()
            elif extract_draft and extract_draft["patient_id"] == patient["id"]:
                render_lab_extract_review(extract_draft)
            else:
                lab_extract_file = st.file_uploader("Select report (PDF, PNG, JPG)", type=["pdf", "png", "jpg", "jpeg"],
                                                     key=f"lab_extract_upload_{patient['id']}")
                if lab_extract_file and st.button("⚡ Extract Lab Values", type="primary", key=f"run_lab_extract_{patient['id']}"):
                    require_permission("MANAGE_LABS")
                    try:
                        file_bytes = lab_extract_file.read()
                        groq_client = get_groq_client()
                        with st.spinner("Reading report and extracting values..."):
                            entries = extract_lab_values_from_document(file_bytes, lab_extract_file.name, lab_extract_file.type, groq_client)
                        if not entries:
                            st.warning("No lab values could be confidently extracted from this document. Try the manual entry form instead.")
                        else:
                            st.session_state.lab_extract_draft = {
                                "draft_id":  secrets.token_hex(4),
                                "patient_id": patient["id"],
                                "staff_id":  st.session_state.active_staff_id,
                                "entries":   entries,
                            }
                            st.rerun()
                    except Exception as e:
                        st.error(f"Extraction failed: {e}")

        st.divider()
        st.subheader("📁 Uploaded Lab Reports")

        lab_results = get_lab_results(patient["id"])
        if lab_results:
            for r in lab_results:
                with st.container(border=True):
                    c1, c2 = st.columns([4, 1])
                    with c1:
                        st.markdown(f"**{r['file_name']}**")
                        upload_date = r["uploaded_at"][:19].replace("T", " ")
                        st.caption(f"Uploaded by: {r['uploaded_by_name']} · {upload_date}")
                        if r["notes"]: st.caption(f"Notes: {r['notes']}")
                    with c2:
                        st.download_button("⬇️ Download", data=bytes(r["file_data"]), file_name=r["file_name"], mime=r["file_type"], key=f"dl_lab_{r['id']}", use_container_width=True)
        else:
            st.caption("No lab result documents uploaded yet.")

        with st.expander("➕ Upload Lab Document"):
            with st.form("upload_lab_form", clear_on_submit=True):
                lab_file = st.file_uploader("Select file (PDF, PNG, JPG)", type=["pdf", "png", "jpg", "jpeg"])
                lab_notes = st.text_area("Notes / Description", height=80)
                if st.form_submit_button("Upload Document", type="primary"):
                    require_permission("MANAGE_LABS")
                    if not lab_file: st.error("Please select a file.")
                    else:
                        save_lab_result(patient["id"], st.session_state.active_staff_id, lab_file.name, lab_file.read(), lab_file.type or "application/octet-stream", lab_notes)
                        log_audit("LAB_RESULT_UPLOADED", staff_id=st.session_state.active_staff_id, patient_id=patient["id"], details=f"File: {lab_file.name}")
                        st.success("✅ Lab document uploaded.")
                        st.rerun()

    # ── Follow-ups ──
    with tabs[6]:
        st.subheader("📅 Follow-ups")
        with st.expander("➕ Add Manual Follow-up"):
            with st.form("add_manual_followup"):
                c1, c2 = st.columns(2)
                with c1: f_date = st.date_input("Due Date", min_value=datetime.now().date())
                with c2: f_notes = st.text_input("Notes")
                if st.form_submit_button("Save Follow-up", type="primary"):
                    save_followup(patient["id"], None, st.session_state.active_staff_id, f_date.strftime("%Y-%m-%d"), f_notes)
                    st.success("✅ Follow-up added.")
                    st.rerun()

        followups = get_patient_followups(patient["id"])
        if not followups: st.info("No follow-ups scheduled.")
        else:
            today = datetime.now().strftime("%Y-%m-%d")
            for f in followups:
                with st.container(border=True):
                    c1, c2 = st.columns([4, 1])
                    with c1:
                        badge = {"completed": "🟢 Completed", "missed": "🔴 Missed"}.get(f["status"], "🟠 Pending")
                        overdue = f["status"] == "pending" and f["due_date"] < today
                        label = f"**Due:** {f['due_date']} · {badge}"
                        if overdue: label += " — ⚠️ OVERDUE"
                        st.markdown(label)
                        st.caption(f"Notes: {f['notes'] or '—'} | By: {f['staff_name']}")
                    with c2:
                        if f["status"] == "pending":
                            if st.button("✅ Complete", key=f"fup_c_{f['id']}", use_container_width=True):
                                update_followup_status(f["id"], "completed")
                                st.toast("Follow-up marked as completed!")
                                st.rerun()
                            if st.button("❌ Missed", key=f"fup_m_{f['id']}", use_container_width=True):
                                update_followup_status(f["id"], "missed")
                                st.rerun()

    # ── Patient Portal QR Tab ──
    with tabs[7]:
        st.subheader("📱 Patient Portal Access")
        st.write("Patients or specialists can scan this QR code to access this patient's medical record securely on their own device.")

        token = get_or_create_portal_token(patient["id"])

        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(('8.8.8.8', 80))
            local_ip = s.getsockname()[0]
            s.close()
        except Exception:
            local_ip = "127.0.0.1"

        base_url = os.getenv("HOSPITAL_BASE_URL", f"http://{local_ip}:8501")
        portal_url = f"{base_url}/?portal={token}"

        st.markdown(f"**Portal URL:** `{portal_url}`")

        qr = qrcode.make(portal_url)
        buf = io.BytesIO()
        qr.save(buf, format="PNG")
        st.image(buf.getvalue(), width=300)

        st.warning("⚠️ Regenerating the token will invalidate the previous QR code.")
        if st.button("🔄 Regenerate QR Code", type="primary"):
            regenerate_portal_token(patient["id"])
            st.toast("QR Code regenerated.")
            st.rerun()

    # ── Full Patient History ──
    with tabs[8]:
        render_full_history_tab(patient["id"])

    # ── Edit Info ──
    if admin:
        with tabs[9]:
            st.caption("🔑 Admin only")
            with st.form("edit_patient"):
                name = st.text_input("Full Name", value=patient["name"])
                c1, c2 = st.columns(2)
                with c1:
                    cell = st.text_input("Cell Number", value=patient["cell_number"] or "")
                    dob  = st.date_input("Date of Birth", value=_parse_legacy_date(patient["date_of_birth"]),
                                          min_value=datetime(1900, 1, 1).date(),
                                          max_value=datetime.now().date())
                with c2:
                    g_opts = ["", "Male", "Female", "Other"]
                    gender = st.selectbox("Gender", g_opts, index=g_opts.index(patient["gender"] or ""))
                    address = st.text_area("Address", value=patient["address"] or "", height=80)
                if st.form_submit_button("Save Changes", type="primary"):
                    cell_ok, cell_err = validate_cell_number(cell)
                    dob_ok, dob_err = validate_date_of_birth(dob)
                    if not name.strip():
                        st.error("Full name is required.")
                    elif not cell_ok:
                        st.error(cell_err)
                    elif not dob_ok:
                        st.error(dob_err)
                    else:
                        dob_str = dob.isoformat() if dob else ""
                        update_patient(mrn, name, cell.strip(), dob_str, gender, address)
                        log_audit("PATIENT_EDITED", staff_id=st.session_state.active_staff_id, patient_id=patient["id"])
                        st.success("Patient info updated.")
                        st.rerun()

def page_followups_dashboard() -> None:
    require_login()
    st.title("📅 Follow-up Dashboard")
    st.divider()
    
    pending = get_all_pending_followups()
    today   = datetime.now().strftime("%Y-%m-%d")
    
    if not pending:
        st.success("🎉 No pending follow-ups!")
        return
        
    overdue  = [f for f in pending if f["due_date"] < today]
    upcoming = [f for f in pending if f["due_date"] >= today]
    
    if overdue:
        st.error(f"⚠️ {len(overdue)} overdue follow-up(s)")
        
    for section_title, items in [("🔴 Overdue", overdue), ("🟠 Upcoming", upcoming)]:
        if not items: continue
        st.subheader(section_title)
        for f in items:
            with st.container(border=True):
                c1, c2, c3 = st.columns([2, 2, 1])
                with c1:
                    st.markdown(f"**{f['patient_name']}** ({f['mrn']})")
                    st.caption(f"Assigned by: {f['staff_name'] or '—'}")
                with c2:
                    st.markdown(f"**Due:** {f['due_date']}")
                    if f["notes"]: st.caption(f"Notes: {f['notes']}")
                with c3:
                    if st.button("✅ Complete", key=f"dash_c_{f['id']}", use_container_width=True):
                        update_followup_status(f["id"], "completed")
                        st.toast("Marked completed!")
                        st.rerun()
                    if st.button("View Patient", key=f"dash_v_{f['id']}", use_container_width=True):
                        go_to("patient_record", active_patient_mrn=f["mrn"])

def render_backup_restore_section() -> None:
    """The one genuinely destructive action in this whole app, so it's
    gated harder than a normal button: admin-only (already enforced by
    page_dashboard's require_admin()), plus a typed confirmation phrase that
    must match exactly, plus the click itself. restore_backup() in
    database.py already takes its own mandatory safety backup of the
    current live state before touching anything, so even a wrong choice
    here is itself undoable -- but this UI still treats it as a one-way
    door, because swapping the live database file out from under a running,
    possibly multi-user Streamlit process has real failure-mode
    considerations (see the warning text and restore_backup()'s own
    docstring): other signed-in staff or open browser tabs may be holding a
    connection from before the restore, and only a full app restart
    guarantees every session converges on the restored file."""
    st.subheader("💾 Backup Status")
    backups = list_backups()
    if backups:
        latest = backups[0]
        st.success(f"✅ Last backup: **{latest['modified_at'].strftime('%Y-%m-%d %H:%M')}** · {latest['name']}")
        st.caption(f"Total backups stored: {len(backups)} (max 7 kept)")
    else:
        st.warning("No backups found yet.")

    st.divider()
    st.subheader("♻️ Restore From Backup")
    st.error(
        "⚠️ **Destructive action — read before proceeding.** Restoring replaces the "
        "live database and audio files with the contents of an older backup. A fresh "
        "safety backup of the *current* live state is always taken automatically the "
        "moment you confirm, so this can itself always be undone — but anything saved "
        "after the backup you're restoring will disappear from the live app until/unless "
        "you restore that safety backup back.\n\n"
        "**After restoring, stop and restart the app (re-run `run.bat`) before anyone "
        "keeps using it.** This app may have other signed-in staff or open browser tabs "
        "holding a database connection from *before* the restore — only a full restart "
        "guarantees every session is reading the restored file, rather than some tabs "
        "silently continuing to act on stale or mixed state."
    )

    if not backups:
        st.caption("Nothing to restore yet — no backups exist.")
        return

    backup_options = {
        f"{b['modified_at'].strftime('%Y-%m-%d %H:%M:%S')} · {b['name']} · {b['size_bytes'] / (1024 * 1024):.1f} MB": b
        for b in backups
    }
    selected_label = st.selectbox("Choose a backup to restore", list(backup_options.keys()), key="restore_backup_select")
    selected_backup = backup_options[selected_label]

    st.markdown(f"Type **RESTORE** below to confirm restoring `{selected_backup['name']}`.")
    confirm_text = st.text_input("Confirmation phrase", key="restore_confirm_phrase", placeholder="Type RESTORE to confirm")

    if st.button("♻️ Restore This Backup", type="primary", key="do_restore_backup"):
        if confirm_text.strip() != "RESTORE":
            st.error("Type the confirmation phrase exactly as shown (RESTORE) to proceed. Nothing was changed.")
        else:
            try:
                with st.spinner("Backing up current state, then restoring..."):
                    safety_backup_path = restore_backup(selected_backup["path"])
                log_audit("PRE_RESTORE_SAFETY_BACKUP", staff_id=st.session_state.active_staff_id,
                           details=f"Saved to {safety_backup_path} before restoring {selected_backup['name']}")
                log_audit("BACKUP_RESTORED", staff_id=st.session_state.active_staff_id,
                           details=f"Restored from {selected_backup['name']}")
                st.success(
                    f"✅ Restored from **{selected_backup['name']}**. The prior live state was "
                    f"saved to `{safety_backup_path}` first, in case this needs to be undone."
                )
                st.warning(
                    "🔁 **Stop and restart the app now** (close this and re-run `run.bat`) before "
                    "continuing — do not keep using this session, and ask any other signed-in "
                    "staff to do the same."
                )
                st.stop()
            except Exception as e:
                st.error(f"Restore failed — nothing further was changed: {e}")

def page_dashboard() -> None:
    require_admin()
    st.title("📊 Hospital Dashboard")
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    st.divider()
    
    stats = get_dashboard_stats()
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("👥 Total Patients", stats["total_patients"])
    with c2: st.metric("🎙️ Total Consultations", stats["total_consults"])
    with c3: st.metric("📅 Today's Patients", stats["patients_today"])
    with c4: st.metric("🎙️ Today's Consults", stats["consults_today"])
    
    st.divider()
    c1, c2, c3 = st.columns(3)
    with c1: st.metric("⏰ Overdue Follow-ups", stats["overdue_followups"])
    with c2: st.metric("📅 Pending Follow-ups", stats["pending_followups"])
    with c3: st.metric("👤 Total Staff", stats["total_staff"])
    
    st.divider()
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("📈 Consultations — Last 14 Days")
        if stats["daily_stats"]:
            import pandas as pd
            df = pd.DataFrame(stats["daily_stats"]).set_index("day")
            df.columns = ["Consultations"]
            st.bar_chart(df)
        else:
            st.info("No consultation data yet.")
    with col_right:
        st.subheader("🏥 By Department — Last 30 Days")
        if stats["dept_stats"]:
            import pandas as pd
            df = pd.DataFrame(stats["dept_stats"]).set_index("department")
            df.columns = ["Consultations"]
            st.bar_chart(df)
        else:
            st.info("No department data yet.")
            
    st.divider()
    st.subheader("🏆 Most Active Staff — Last 30 Days")
    if stats["top_staff"]:
        for i, s in enumerate(stats["top_staff"], 1):
            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                with c1: st.markdown(f"**{i}. {s['name']}** — {s['role']} · {s['department']}")
                with c2: st.metric("Consultations", s["cnt"])
    else:
        st.info("No activity data yet.")
        
    st.divider()
    render_backup_restore_section()

def page_manage_staff() -> None:
    require_admin()
    st.title("👥 Staff Management")
    st.caption("🔑 Admin only")
    st.divider()
    
    tab1, tab2, tab3 = st.tabs(["Current Staff", "Add New Staff", "Departments"])
    with tab1:
        all_staff = get_all_staff()
        if not all_staff: st.info("No staff registered yet.")
        else:
            for s in all_staff:
                with st.container(border=True):
                    c1, c2, c3 = st.columns([3, 1, 1])
                    with c1:
                        st.markdown(f"**{s['name']}**")
                        is_locked = s["locked_until"] and datetime.fromisoformat(s["locked_until"]) > datetime.now()
                        lock_badge = " 🔒 LOCKED" if is_locked else ""
                        inactive_badge = " 🚫 DEACTIVATED" if not s["is_active"] else ""
                        st.caption(f"{s['role']} · {s['department']}{lock_badge}{inactive_badge}")
                        if s["failed_attempts"] and s["failed_attempts"] > 0 and not is_locked:
                            st.caption(f"⚠️ {s['failed_attempts']} failed attempt(s)")
                    with c2:
                        # PIN reset / unlock only make sense for someone who can
                        # currently sign in -- a deactivated account has neither
                        # available, just the Reactivate action over in c3.
                        if s["is_active"]:
                            if st.button("🔁 Reset PIN", key=f"reset_{s['id']}"):
                                st.session_state[f"resetting_{s['id']}"] = True
                            if st.session_state.get(f"resetting_{s['id']}"):
                                new_pin = st.text_input("New PIN", type="password", max_chars=4, key=f"newpin_{s['id']}")
                                if st.button("Confirm", key=f"confirm_{s['id']}"):
                                    require_permission("MANAGE_STAFF")
                                    if len(new_pin) == 4 and new_pin.isdigit():
                                        update_staff_pin(s["id"], new_pin)
                                        log_audit("STAFF_PIN_RESET", staff_id=st.session_state.active_staff_id, details=f"PIN reset for: {s['name']}")
                                        st.session_state[f"resetting_{s['id']}"] = False
                                        st.success("PIN updated.")
                                        st.rerun()
                                    else:
                                        st.error("Must be exactly 4 digits.")
                            if is_locked:
                                if st.button("🔓 Unlock", key=f"unlock_{s['id']}"):
                                    require_permission("MANAGE_STAFF")
                                    unlock_staff(s["id"])
                                    log_audit("STAFF_UNLOCKED", staff_id=st.session_state.active_staff_id, details=f"Unlocked: {s['name']}")
                                    st.rerun()
                    with c3:
                        if s["id"] != st.session_state.active_staff_id:
                            if s["is_active"]:
                                if st.button("🗑️ Remove", key=f"del_{s['id']}"):
                                    require_permission("MANAGE_STAFF")
                                    log_audit("STAFF_REMOVED", staff_id=st.session_state.active_staff_id, details=f"Removed: {s['name']}")
                                    delete_staff(s["id"])
                                    st.rerun()
                            else:
                                if st.button("♻️ Reactivate", key=f"reactivate_{s['id']}"):
                                    require_permission("MANAGE_STAFF")
                                    reactivate_staff(s["id"])
                                    log_audit("STAFF_REACTIVATED", staff_id=st.session_state.active_staff_id, details=f"Reactivated: {s['name']}")
                                    st.rerun()
                        else:
                            st.caption("(you)")
                            
    with tab2:
        with st.form("add_staff_form"):
            name = st.text_input("Full Name *")
            c1, c2 = st.columns(2)
            with c1:
                department = st.selectbox("Department", get_departments() or ["Other"])
                role       = st.selectbox("Role", ROLES)
            with c2:
                pin         = st.text_input("4-digit PIN *", type="password", max_chars=4)
                pin_confirm = st.text_input("Confirm PIN *", type="password", max_chars=4)
            if st.form_submit_button("Add Staff Member", type="primary"):
                require_permission("MANAGE_STAFF")
                if not name.strip(): st.error("Name is required.")
                elif len(pin) != 4 or not pin.isdigit(): st.error("PIN must be exactly 4 digits.")
                elif pin != pin_confirm: st.error("PINs do not match.")
                else:
                    new_id = register_staff(name, department, role, pin)
                    log_audit("STAFF_ADDED", staff_id=st.session_state.active_staff_id, details=f"Added: {name} ({role} · {department})")
                    st.success(f"✅ {name} ({role}) added.")
                    st.rerun()

    with tab3:
        st.caption("Departments vary clinic to clinic and hospital to hospital — this is just "
                   "a starting list. Add or remove freely; removing one only stops it from "
                   "appearing as a choice for new/edited staff, it doesn't touch existing records.")
        depts = get_departments()
        if not depts:
            st.info("No departments yet — add one below.")
        for d in depts:
            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.markdown(f"**{d}**")
                with c2:
                    if st.button("🗑️ Remove", key=f"del_dept_{d}", use_container_width=True):
                        require_permission("MANAGE_STAFF")
                        delete_department(d)
                        log_audit("DEPARTMENT_REMOVED", staff_id=st.session_state.active_staff_id, details=d)
                        st.rerun()

        with st.form("add_department_form", clear_on_submit=True):
            new_dept = st.text_input("New Department Name *", placeholder="e.g. Anesthesiology, ICU, Burns Unit")
            if st.form_submit_button("Add Department", type="primary"):
                require_permission("MANAGE_STAFF")
                if not new_dept.strip():
                    st.error("Department name is required.")
                elif add_department(new_dept.strip()):
                    log_audit("DEPARTMENT_ADDED", staff_id=st.session_state.active_staff_id, details=new_dept.strip())
                    st.success(f"✅ {new_dept.strip()} added.")
                    st.rerun()
                else:
                    st.warning("That department already exists.")

def page_manage_patients() -> None:
    require_admin()
    st.title("🗂️ Manage Patients")
    st.caption("🔑 Admin only — a roster view of every patient on file, separate from day-to-day "
               "search (which only shows active patients).")
    st.divider()

    all_patients = get_all_patients()
    active_count = sum(1 for p in all_patients if p["is_active"])
    c1, c2, c3 = st.columns(3)
    with c1: st.metric("👥 Active", active_count)
    with c2: st.metric("🚫 Deactivated", len(all_patients) - active_count)
    with c3: st.metric("Total", len(all_patients))

    query = st.text_input("Filter by name, MRN, or cell number", placeholder="Leave blank to show everyone")
    rows = all_patients
    if query:
        q = query.strip().lower()
        rows = [
            p for p in rows
            if q in (p["name"] or "").lower()
            or q in (p["mrn"] or "").lower()
            or q in (p["cell_number"] or "")
        ]

    st.caption(f"Showing {len(rows)} of {len(all_patients)} patient(s)")
    if not rows:
        st.info("No patients match that filter.")

    for p in rows:
        with st.container(border=True):
            c1, c2, c3 = st.columns([3, 2, 1])
            with c1:
                badge = " 🚫 DEACTIVATED" if not p["is_active"] else ""
                st.markdown(f"**{p['name']}**{badge}")
                st.caption(f"MRN: {p['mrn']} · Cell: {p['cell_number'] or '—'} · "
                           f"DOB: {p['date_of_birth'] or '—'} · Gender: {p['gender'] or '—'}")
            with c2:
                st.caption(f"Registered: {(p['created_at'] or '')[:10] or '—'}")
                st.caption(f"Consultations on file: {p['consult_count']}")
            with c3:
                if st.button("👁️ View", key=f"mp_view_{p['id']}", use_container_width=True):
                    go_to("patient_record", active_patient_mrn=p["mrn"])
                if p["is_active"]:
                    if st.button("🚫 Deactivate", key=f"mp_deact_{p['id']}", use_container_width=True):
                        deactivate_patient(p["id"])
                        log_audit("PATIENT_DEACTIVATED", staff_id=st.session_state.active_staff_id,
                                   patient_id=p["id"], details=f"MRN: {p['mrn']}, Name: {p['name']}")
                        st.rerun()
                else:
                    if st.button("♻️ Reactivate", key=f"mp_react_{p['id']}", use_container_width=True):
                        reactivate_patient(p["id"])
                        log_audit("PATIENT_REACTIVATED", staff_id=st.session_state.active_staff_id,
                                   patient_id=p["id"], details=f"MRN: {p['mrn']}, Name: {p['name']}")
                        st.rerun()

def page_audit_log() -> None:
    require_admin()
    st.title("📜 Audit Log")
    st.caption("🔑 Admin only — complete record of all system actions")
    st.divider()
    
    all_staff  = get_all_staff()
    staff_opts = {"All staff": None} | {s["name"]: s["id"] for s in all_staff}
    selected_s = st.selectbox("Filter by staff", list(staff_opts.keys()))
    
    entries = get_audit_logs(limit=300, staff_id=staff_opts[selected_s])
    if not entries:
        st.info("No audit log entries found.")
        return
        
    st.caption(f"Showing {len(entries)} most recent entries")
    ACTION_ICONS = {
        "SIGN_IN": "🔑", "SIGN_OUT": "🔓", "SESSION_TIMEOUT": "⏱️", "FAILED_SIGN_IN": "🚫",
        "PATIENT_VIEWED": "👁️", "PATIENT_REGISTERED": "➕", "PATIENT_EDITED": "✏️",
        "CONSULTATION_SAVED": "🎙️", "LAB_RESULT_UPLOADED": "🧪", "STAFF_ADDED": "👤",
        "STAFF_REMOVED": "🗑️", "STAFF_REACTIVATED": "♻️", "STAFF_PIN_RESET": "🔁", "STAFF_UNLOCKED": "🔓", "MANUAL_BACKUP": "💾",
        "VITALS_MANUAL_ENTRY": "🩺", "VITALS_INTAKE_SAVED": "🩺", "LAB_VALUE_ADDED": "📊", "PERMISSION_DENIED": "⛔",
        "DEPARTMENT_ADDED": "🏷️", "DEPARTMENT_REMOVED": "🗑️", "PATIENT_DEACTIVATED": "🚫", "PATIENT_REACTIVATED": "♻️",
        "ALLERGY_EDITED": "✏️", "CONDITION_EDITED": "✏️",
        "PRE_RESTORE_SAFETY_BACKUP": "💾", "BACKUP_RESTORED": "♻️",
    }
    
    for row in entries:
        e = dict(row)
        icon = ACTION_ICONS.get(e["action"], "•")
        logged_at = e["created_at"][:19].replace("T", " ")
        patient_str = f" → {e['patient_name']} ({e['mrn']})" if e.get("patient_name") and e.get("mrn") else (f" → {e['patient_name']}" if e.get("patient_name") else "")
        details_str = f" | {e['details']}" if e.get("details") else ""
        
        with st.container(border=True):
            st.markdown(f"{icon} **{e['action']}**{patient_str}  \n👤 {e['staff_name'] or '—'} · 🕐 {logged_at}{details_str}")

# ── Router ────────────────────────────────────────────────────────────────────
init_session_state()

# ── 🚨 Patient Portal URL Interception (Runs BEFORE anything else) ──
if "portal" in st.query_params:
    render_patient_portal(st.query_params["portal"])
    # render_patient_portal calls st.stop(), so staff app will never load.

# If no portal token, load the normal app.
render_sidebar()

{
    "home":                page_home,
    "search":              page_search,
    "register_patient":    page_register_patient,
    "patient_record":      page_patient_record,
    "followups_dashboard": page_followups_dashboard,
    "dashboard":           page_dashboard,
    "manage_staff":        page_manage_staff,
    "manage_patients":     page_manage_patients,
    "audit_log":           page_audit_log,
}.get(st.session_state.page, page_home)()