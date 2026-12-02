import sqlite3
import os
import shutil
import secrets
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

DB_PATH = "ghalib_medical.db"
AUDIO_DIR = "audio_records"
BACKUP_DIR = "backups"
SESSION_TIMEOUT_MIN = 30

# Just a starting point seeded once on first run -- every clinic/hospital
# organizes departments differently, so the real, editable list lives in the
# `departments` table and admins manage it from the UI (add/remove freely).
_DEFAULT_DEPARTMENTS = [
    "Administration", "General Medicine", "Cardiology", "Neurology",
    "Orthopedics", "Pediatrics", "Gynecology", "Surgery", "Emergency",
    "Psychiatry", "Dermatology", "ENT", "Ophthalmology", "Radiology",
    "Pathology", "Anesthesiology", "ICU", "CCU", "NICU", "Oncology",
    "Urology", "Nephrology", "Other",
]

def get_connection():
    # timeout=10.0: under Streamlit's concurrent request model, two staff can
    # write at the same instant (e.g. a nurse saving vitals while a doctor
    # confirms a consultation). SQLite serializes writes with a lock; without
    # a timeout, the second writer gets an immediate "database is locked"
    # error instead of just waiting the (usually sub-second) moment it takes
    # for the first write to finish.
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the database schema and creates a default Admin if empty."""
    os.makedirs(AUDIO_DIR, exist_ok=True)
    conn = get_connection()
    cur = conn.cursor()

    # Tables Creation (Clean, final schema)
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS staff (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            department TEXT,
            role TEXT,
            pin TEXT NOT NULL,
            locked_until TEXT,
            failed_attempts INTEGER DEFAULT 0,
            is_admin INTEGER DEFAULT 0,
            is_active INTEGER DEFAULT 1,
            last_active TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            mrn TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            cell_number TEXT,
            date_of_birth TEXT,
            gender TEXT,
            address TEXT,
            portal_token TEXT UNIQUE,
            is_active INTEGER DEFAULT 1,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS consultations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            staff_id INTEGER,
            structured_summary TEXT,
            narrative_summary TEXT,
            audio_path TEXT,
            recorded_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS vitals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            consultation_id INTEGER,
            patient_id INTEGER NOT NULL,
            staff_id INTEGER,
            bp_systolic REAL,
            bp_diastolic REAL,
            blood_sugar REAL,
            blood_sugar_type TEXT,
            heart_rate REAL,
            temperature REAL,
            spo2 REAL,
            respiratory_rate REAL,
            weight_kg REAL,
            height_cm REAL,
            bmi REAL,
            source TEXT DEFAULT 'voice',
            recorded_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS medications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            consultation_id INTEGER,
            patient_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            dosage TEXT,
            frequency TEXT,
            duration TEXT,
            instructions TEXT,
            uncertain INTEGER DEFAULT 0,
            recorded_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS allergies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            allergen TEXT NOT NULL,
            reaction TEXT,
            severity TEXT,
            added_by INTEGER,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS chronic_conditions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            condition TEXT NOT NULL,
            since TEXT,
            notes TEXT,
            added_by INTEGER,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS lab_values (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            staff_id INTEGER,
            test_name TEXT NOT NULL,
            value REAL NOT NULL,
            unit TEXT,
            reference_range TEXT,
            flag TEXT,
            recorded_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS lab_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            staff_id INTEGER,
            file_name TEXT NOT NULL,
            file_data BLOB NOT NULL,
            file_type TEXT,
            notes TEXT,
            uploaded_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS followups (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            consultation_id INTEGER,
            staff_id INTEGER,
            due_date TEXT NOT NULL,
            notes TEXT,
            status TEXT DEFAULT 'pending',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            action TEXT NOT NULL,
            staff_id INTEGER,
            patient_id INTEGER,
            details TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        -- Departments are clinic-specific (a small clinic and a big hospital
        -- need different lists), so the set of valid departments lives in
        -- the database and is admin-editable at runtime, instead of being a
        -- fixed list baked into the application code.
        CREATE TABLE IF NOT EXISTS departments (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT UNIQUE NOT NULL,
            created_at  TEXT DEFAULT CURRENT_TIMESTAMP
        );
    """)

    # ── Lightweight migrations for installs created before this column existed ──
    # CREATE TABLE IF NOT EXISTS does not alter existing tables, so columns added
    # after a table was first created need an explicit ALTER TABLE here.
    existing_med_cols = {row[1] for row in cur.execute("PRAGMA table_info(medications)").fetchall()}
    if existing_med_cols and "instructions" not in existing_med_cols:
        cur.execute("ALTER TABLE medications ADD COLUMN instructions TEXT")

    # Every vitals row before this column existed came from a voice consultation
    # (manual entry didn't exist yet) — 'voice' is the historically accurate
    # default for preexisting rows, not just a placeholder.
    existing_vitals_cols = {row[1] for row in cur.execute("PRAGMA table_info(vitals)").fetchall()}
    if existing_vitals_cols and "staff_id" not in existing_vitals_cols:
        cur.execute("ALTER TABLE vitals ADD COLUMN staff_id INTEGER")
    if existing_vitals_cols and "source" not in existing_vitals_cols:
        cur.execute("ALTER TABLE vitals ADD COLUMN source TEXT DEFAULT 'voice'")

    # Every staff row before this column existed is, by definition, still on
    # the active roster (deactivation didn't exist yet as a concept) -- 1 is
    # the historically accurate default, not just a placeholder.
    existing_staff_cols = {row[1] for row in cur.execute("PRAGMA table_info(staff)").fetchall()}
    if existing_staff_cols and "is_active" not in existing_staff_cols:
        cur.execute("ALTER TABLE staff ADD COLUMN is_active INTEGER DEFAULT 1")

    # Same reasoning as staff.is_active: every patient row that predates this
    # column is, by definition, still on the active roster.
    existing_patient_cols = {row[1] for row in cur.execute("PRAGMA table_info(patients)").fetchall()}
    if existing_patient_cols and "is_active" not in existing_patient_cols:
        cur.execute("ALTER TABLE patients ADD COLUMN is_active INTEGER DEFAULT 1")

    # Inject Default Admin if no staff exists
    if cur.execute("SELECT COUNT(*) FROM staff").fetchone()[0] == 0:
        cur.execute("""
            INSERT INTO staff (name, department, role, pin, is_admin)
            VALUES ('Super Admin', 'Administration', 'Admin', '1234', 1)
        """)

    # Seed a starting department list only if the table is empty -- this is a
    # starting point, not a fixed list. Admins add/remove from here on via the
    # Manage Staff > Departments UI, since real clinics and hospitals all
    # organize departments differently and a hardcoded Python list can't
    # cover that generally.
    if cur.execute("SELECT COUNT(*) FROM departments").fetchone()[0] == 0:
        for dept_name in _DEFAULT_DEPARTMENTS:
            cur.execute("INSERT OR IGNORE INTO departments (name) VALUES (?)", (dept_name,))

    conn.commit()
    conn.close()

# ── Staff Operations ────────────────────────────────────────────────────────

def register_staff(name, department, role, pin):
    conn = get_connection()
    is_admin_flag = 1 if role == 'Admin' else 0
    cur = conn.execute("""
        INSERT INTO staff (name, department, role, pin, is_admin)
        VALUES (?, ?, ?, ?, ?)
    """, (name, department, role, pin, is_admin_flag))
    conn.commit()
    return cur.lastrowid

def verify_staff_pin(staff_id, pin):
    conn = get_connection()
    staff = conn.execute("SELECT * FROM staff WHERE id = ?", (staff_id,)).fetchone()
    if not staff:
        return False, "Staff member not found."

    # Enforced here (not just by hiding deactivated staff from the sign-in
    # list) so a deactivated account is rejected no matter how its staff_id
    # reached this call -- the same "server-side, not just UI-level" rule
    # this app already applies to role permissions.
    if not staff['is_active']:
        return False, "This account has been deactivated. Contact an Admin."

    if staff['locked_until'] and datetime.fromisoformat(staff['locked_until']) > datetime.now():
        return False, "Account locked due to multiple failed attempts. Contact an Admin."

    if staff['pin'] == pin:
        conn.execute("""
            UPDATE staff SET failed_attempts = 0, locked_until = NULL, last_active = ? 
            WHERE id = ?
        """, (datetime.now().isoformat(), staff_id))
        conn.commit()
        return True, ""
    else:
        attempts = (staff['failed_attempts'] or 0) + 1
        if attempts >= 5:
            lock_time = (datetime.now() + timedelta(minutes=15)).isoformat()
            conn.execute("UPDATE staff SET failed_attempts = ?, locked_until = ? WHERE id = ?", 
                         (attempts, lock_time, staff_id))
            msg = "Account locked for 15 minutes due to multiple failed attempts."
        else:
            conn.execute("UPDATE staff SET failed_attempts = ? WHERE id = ?", (attempts, staff_id))
            msg = f"Invalid PIN. {5 - attempts} attempt(s) remaining."
        conn.commit()
        return False, msg

def get_all_staff():
    """Everyone who has ever been on staff, active or not -- used by Manage
    Staff (which needs to show and let admins reactivate deactivated people)
    and the Audit Log filter (which needs to keep filtering by a former
    staff member's past actions). Use get_active_staff() instead anywhere
    that must only offer people who can currently sign in."""
    return get_connection().execute("SELECT * FROM staff ORDER BY name ASC").fetchall()

def get_active_staff():
    """Staff who can currently sign in. This is the list the Home page
    sign-in selector must use -- a deactivated person should not even be
    offered as an option, even though verify_staff_pin() above would also
    reject them server-side if somehow selected anyway."""
    return get_connection().execute("SELECT * FROM staff WHERE is_active = 1 ORDER BY name ASC").fetchall()

def get_staff_by_id(staff_id):
    return get_connection().execute("SELECT * FROM staff WHERE id = ?", (staff_id,)).fetchone()

def is_admin(staff_id):
    row = get_connection().execute("SELECT is_admin FROM staff WHERE id = ?", (staff_id,)).fetchone()
    return bool(row and row['is_admin'])

def delete_staff(staff_id):
    """Soft-deletes a staff member -- flips is_active off rather than
    removing the row. Tables like consultations, vitals, lab_values,
    followups, and audit_logs only store staff_id and rely on a LEFT JOIN to
    show the staff member's name; a hard delete would retroactively turn
    every one of those historical records' "seen by" into None. Keeping the
    row preserves that history while still locking the person out (see
    verify_staff_pin and get_active_staff)."""
    conn = get_connection()
    conn.execute("UPDATE staff SET is_active = 0 WHERE id = ?", (staff_id,))
    conn.commit()

def reactivate_staff(staff_id):
    conn = get_connection()
    conn.execute("UPDATE staff SET is_active = 1 WHERE id = ?", (staff_id,))
    conn.commit()

def update_staff_pin(staff_id, new_pin):
    conn = get_connection()
    conn.execute("UPDATE staff SET pin = ?, failed_attempts = 0, locked_until = NULL WHERE id = ?", 
                 (new_pin, staff_id))
    conn.commit()

def unlock_staff(staff_id):
    conn = get_connection()
    conn.execute("UPDATE staff SET failed_attempts = 0, locked_until = NULL WHERE id = ?", (staff_id,))
    conn.commit()

def update_last_active(staff_id):
    conn = get_connection()
    conn.execute("UPDATE staff SET last_active = ? WHERE id = ?", (datetime.now().isoformat(), staff_id))
    conn.commit()

def is_session_expired(staff_id):
    row = get_connection().execute("SELECT last_active FROM staff WHERE id = ?", (staff_id,)).fetchone()
    if not row or not row['last_active']:
        return True
    last_active = datetime.fromisoformat(row['last_active'])
    return (datetime.now() - last_active).total_seconds() > SESSION_TIMEOUT_MIN * 60

# ── Departments ──────────────────────────────────────────────────────────────
# Deliberately just name + created_at, with no foreign key from staff.department
# to this table -- staff.department stays a free TEXT column so removing a
# department here never breaks an existing staff row that already used it,
# it just stops appearing as a choice for new/edited staff going forward.

def get_departments():
    rows = get_connection().execute("SELECT name FROM departments ORDER BY name ASC").fetchall()
    return [r["name"] for r in rows]

def add_department(name):
    name = (name or "").strip()
    if not name:
        return False
    conn = get_connection()
    try:
        conn.execute("INSERT INTO departments (name) VALUES (?)", (name,))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        conn.rollback()
        return False  # already exists
    finally:
        conn.close()

def delete_department(name):
    conn = get_connection()
    conn.execute("DELETE FROM departments WHERE name = ?", (name,))
    conn.commit()

# ── Patient Operations ──────────────────────────────────────────────────────

def find_possible_duplicate_patients(name, cell_number, date_of_birth):
    """Looks for already-registered patients that plausibly match the person
    currently being entered, so the front desk can be offered the existing
    record instead of accidentally splitting one person's history across two
    MRNs. Two independent, generic signals -- nothing here is tuned to any
    specific name or number:
      - an exact cell number match: a phone number is specific enough on its
        own to flag, regardless of what name came with it.
      - an exact name + date-of-birth match: name alone is far too common in
        any population to flag by itself (lots of unrelated people share a
        name), but name *and* date of birth matching together is a strong
        combined signal.
    Returns one entry per matched patient, each carrying every reason it
    matched (a patient can match on both signals at once), so the caller can
    show *why* a record was surfaced rather than just that it was."""
    conn = get_connection()
    matches: dict[int, tuple] = {}  # patient_id -> (row, set-of-reasons)

    cell = (cell_number or "").strip()
    if cell:
        for row in conn.execute(
            "SELECT * FROM patients WHERE cell_number = ?", (cell,)
        ).fetchall():
            matches.setdefault(row["id"], (row, set()))[1].add("Same cell number")

    name_clean = (name or "").strip()
    dob_clean = (date_of_birth or "").strip()
    if name_clean and dob_clean:
        for row in conn.execute(
            "SELECT * FROM patients WHERE LOWER(TRIM(name)) = LOWER(?) AND date_of_birth = ?",
            (name_clean, dob_clean),
        ).fetchall():
            matches.setdefault(row["id"], (row, set()))[1].add("Same name & date of birth")

    return [
        {"patient": row, "reasons": sorted(reasons)}
        for row, reasons in matches.values()
    ]

def register_patient(name, cell_number, date_of_birth, gender, address):
    conn = get_connection()
    cur = conn.cursor()
    year = datetime.now().year
    
    # Generate sequential MRN: GHL-YYYY-XXXXX
    cur.execute("SELECT COUNT(*) FROM patients WHERE mrn LIKE ?", (f"GHL-{year}-%",))
    count = cur.fetchone()[0] + 1
    mrn = f"GHL-{year}-{count:05d}"
    
    token = secrets.token_urlsafe(32)
    
    cur.execute("""
        INSERT INTO patients (mrn, name, cell_number, date_of_birth, gender, address, portal_token)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (mrn, name, cell_number, date_of_birth, gender, address, token))
    conn.commit()
    return mrn

def search_patients(query):
    """Day-to-day clinical lookup -- deliberately excludes deactivated
    patients (e.g. a duplicate registration that's since been resolved), so
    staff searching for a patient never land on a record an admin has
    already retired. Manage Patients (get_all_patients) is the one place
    that still needs to see deactivated records, same split as
    get_active_staff() vs get_all_staff()."""
    conn = get_connection()
    q = f"%{query}%"
    return conn.execute("""
        SELECT * FROM patients
        WHERE is_active = 1 AND (name LIKE ? OR mrn LIKE ? OR cell_number LIKE ?)
        ORDER BY created_at DESC
    """, (q, q, q)).fetchall()

def get_all_patients():
    """Every patient ever registered, active or not -- used by the admin
    Manage Patients roster. Includes a consultation count per patient so
    the roster carries some useful context without an extra round trip."""
    return get_connection().execute("""
        SELECT p.*, (SELECT COUNT(*) FROM consultations c WHERE c.patient_id = p.id) AS consult_count
        FROM patients p
        ORDER BY p.created_at DESC
    """).fetchall()

def deactivate_patient(patient_id):
    """Soft-deactivates a patient record (e.g. a duplicate or mistaken
    registration) -- same reasoning as staff: consultations, vitals,
    medications, etc. all reference patient_id directly, so a hard delete
    would either cascade-destroy real clinical history or orphan it.
    Deactivating just hides the record from day-to-day search."""
    conn = get_connection()
    conn.execute("UPDATE patients SET is_active = 0 WHERE id = ?", (patient_id,))
    conn.commit()

def reactivate_patient(patient_id):
    conn = get_connection()
    conn.execute("UPDATE patients SET is_active = 1 WHERE id = ?", (patient_id,))
    conn.commit()

def get_patient_by_mrn(mrn):
    return get_connection().execute("SELECT * FROM patients WHERE mrn = ?", (mrn,)).fetchone()

def update_patient(mrn, name, cell_number, date_of_birth, gender, address):
    conn = get_connection()
    conn.execute("""
        UPDATE patients
        SET name=?, cell_number=?, date_of_birth=?, gender=?, address=?
        WHERE mrn=?
    """, (name, cell_number, date_of_birth, gender, address, mrn))
    conn.commit()

# ── Patient Portal Operations ───────────────────────────────────────────────

def get_patient_by_token(token):
    return get_connection().execute("SELECT * FROM patients WHERE portal_token = ?", (token,)).fetchone()

def get_or_create_portal_token(patient_id):
    conn = get_connection()
    row = conn.execute("SELECT portal_token FROM patients WHERE id = ?", (patient_id,)).fetchone()
    if row and row['portal_token']:
        return row['portal_token']
    
    new_token = secrets.token_urlsafe(32)
    conn.execute("UPDATE patients SET portal_token = ? WHERE id = ?", (new_token, patient_id))
    conn.commit()
    return new_token

def regenerate_portal_token(patient_id):
    conn = get_connection()
    new_token = secrets.token_urlsafe(32)
    conn.execute("UPDATE patients SET portal_token = ? WHERE id = ?", (new_token, patient_id))
    conn.commit()
    return new_token

# ── Consultations & Vitals ──────────────────────────────────────────────────

def save_consultation(patient_id, staff_id, structured_summary, narrative_summary, audio_bytes, audio_ext):
    conn = get_connection()
    cur = conn.cursor()
    
    audio_path = None
    if audio_bytes:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"consult_{patient_id}_{timestamp}{audio_ext}"
        audio_path = os.path.join(AUDIO_DIR, filename)
        with open(audio_path, "wb") as f:
            f.write(audio_bytes)
            
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute("""
        INSERT INTO consultations (patient_id, staff_id, structured_summary, narrative_summary, audio_path, recorded_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (patient_id, staff_id, structured_summary, narrative_summary, audio_path, now_str))
    
    consult_id = cur.lastrowid
    conn.commit()
    return consult_id

def get_patient_consultations(patient_id):
    return get_connection().execute("""
        SELECT c.*, s.name as staff_name, s.department, s.role, p.name as patient_name, p.mrn
        FROM consultations c
        LEFT JOIN staff s ON c.staff_id = s.id
        JOIN patients p ON c.patient_id = p.id
        WHERE c.patient_id = ?
        ORDER BY c.recorded_at DESC, c.id DESC
    """, (patient_id,)).fetchall()

def get_consultation_by_id(consultation_id):
    return get_connection().execute("""
        SELECT c.*, s.name as staff_name, s.department, s.role, p.name as patient_name, p.mrn
        FROM consultations c
        LEFT JOIN staff s ON c.staff_id = s.id
        JOIN patients p ON c.patient_id = p.id
        WHERE c.id = ?
    """, (consultation_id,)).fetchone()

def save_vitals(consultation_id, patient_id, vitals, source="voice", staff_id=None):
    conn = get_connection()
    
    w = vitals.get("weight_kg")
    h = vitals.get("height_cm")
    bmi = None
    if w and h:
        try:
            bmi = round(float(w) / ((float(h)/100)**2), 1)
        except ZeroDivisionError:
            pass

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute("""
        INSERT INTO vitals (
            consultation_id, patient_id, staff_id, bp_systolic, bp_diastolic,
            blood_sugar, blood_sugar_type, heart_rate, temperature,
            spo2, respiratory_rate, weight_kg, height_cm, bmi, source, recorded_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        consultation_id, patient_id, staff_id,
        vitals.get("bp_systolic"), vitals.get("bp_diastolic"),
        vitals.get("blood_sugar"), vitals.get("blood_sugar_type"), vitals.get("heart_rate"),
        vitals.get("temperature"), vitals.get("spo2"), vitals.get("respiratory_rate"),
        w, h, bmi, source, now_str
    ))
    conn.commit()


def get_vitals_for_consultation(consultation_id):
    return get_connection().execute("SELECT * FROM vitals WHERE consultation_id = ?", (consultation_id,)).fetchone()

def get_vitals_history(patient_id):
    return get_connection().execute("""
        SELECT v.*, COALESCE(c.recorded_at, v.recorded_at) as consult_date
        FROM vitals v
        LEFT JOIN consultations c ON v.consultation_id = c.id
        WHERE v.patient_id = ?
        ORDER BY consult_date ASC, v.id ASC
    """, (patient_id,)).fetchall()

def get_most_recent_vitals_for_patient(patient_id):
    return get_connection().execute("""
        SELECT
            v.*,
            COALESCE(vs.name, cs.name) AS staff_name,
            COALESCE(c.recorded_at, v.recorded_at) AS consult_date
        FROM vitals v
        LEFT JOIN consultations c ON v.consultation_id = c.id
        LEFT JOIN staff vs ON v.staff_id = vs.id
        LEFT JOIN staff cs ON c.staff_id = cs.id
        WHERE v.patient_id = ?
        ORDER BY datetime(COALESCE(c.recorded_at, v.recorded_at)) DESC, v.id DESC
        LIMIT 1
    """, (patient_id,)).fetchone()

# ── Medications ──────────────────────────────────────────────────────────────

def save_medications(consultation_id, patient_id, medications):
    """Saves a list of medication dicts (name, dosage, frequency, duration,
    instructions, uncertain) for a consultation. Replaces structured-JSON-in-
    markdown parsing with a real table, so medications can be displayed,
    edited, and queried (e.g. for cross-visit medication history) without
    re-parsing free text."""
    if not medications:
        return
    conn = get_connection()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for m in medications:
        conn.execute("""
            INSERT INTO medications (consultation_id, patient_id, name, dosage, frequency, duration, instructions, uncertain, recorded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            consultation_id, patient_id, (m.get("name") or "").strip(),
            (m.get("dosage") or "").strip(), (m.get("frequency") or "").strip(),
            (m.get("duration") or "").strip(), (m.get("instructions") or "").strip(),
            1 if m.get("uncertain") else 0, now_str
        ))
    conn.commit()

def get_medications_for_consultation(consultation_id):
    return get_connection().execute(
        "SELECT * FROM medications WHERE consultation_id = ? ORDER BY id ASC", (consultation_id,)
    ).fetchall()

def get_medication_history(patient_id):
    """All medications across all of a patient's consultations, in chronological
    order, for building cross-visit medication change views. Ordered by the
    owning consultation's (recorded_at, id) rather than the medication row's
    own recorded_at -- every medication saved alongside one consultation
    shares that single timestamp (see save_medications), so it can't tell two
    different visits apart if they happen to land in the same second; the
    consultation's own id can."""
    return get_connection().execute("""
        SELECT m.*, c.recorded_at as consult_date
        FROM medications m
        LEFT JOIN consultations c ON m.consultation_id = c.id
        WHERE m.patient_id = ?
        ORDER BY c.recorded_at ASC, c.id ASC, m.id ASC
    """, (patient_id,)).fetchall()

# ── Patient Records (Allergies, Conditions, Labs, Follow-ups) ───────────────

def add_allergy(patient_id, allergen, reaction, severity, staff_id):
    conn = get_connection()
    conn.execute("""
        INSERT INTO allergies (patient_id, allergen, reaction, severity, added_by)
        VALUES (?, ?, ?, ?, ?)
    """, (patient_id, allergen, reaction, severity, staff_id))
    conn.commit()

def get_allergies(patient_id):
    return get_connection().execute("""
        SELECT a.*, s.name as added_by_name 
        FROM allergies a
        LEFT JOIN staff s ON a.added_by = s.id
        WHERE a.patient_id = ?
        ORDER BY a.created_at DESC, a.id DESC
    """, (patient_id,)).fetchall()

def delete_allergy(allergy_id):
    conn = get_connection()
    conn.execute("DELETE FROM allergies WHERE id = ?", (allergy_id,))
    conn.commit()

def update_allergy(allergy_id, allergen, reaction, severity):
    """Edits an existing allergy record in place. Deliberately leaves
    added_by/created_at untouched -- correcting a typo'd allergen name,
    reaction, or severity doesn't change who originally flagged this
    allergy or when, so a real edit (this function) is what preserves that
    provenance, where the old delete-and-re-add approach silently lost it."""
    conn = get_connection()
    conn.execute("""
        UPDATE allergies SET allergen = ?, reaction = ?, severity = ?
        WHERE id = ?
    """, (allergen, reaction, severity, allergy_id))
    conn.commit()

def add_chronic_condition(patient_id, condition, since, notes, staff_id):
    conn = get_connection()
    conn.execute("""
        INSERT INTO chronic_conditions (patient_id, condition, since, notes, added_by)
        VALUES (?, ?, ?, ?, ?)
    """, (patient_id, condition, since, notes, staff_id))
    conn.commit()

def get_chronic_conditions(patient_id):
    return get_connection().execute("""
        SELECT c.*, s.name as added_by_name 
        FROM chronic_conditions c
        LEFT JOIN staff s ON c.added_by = s.id
        WHERE c.patient_id = ?
        ORDER BY c.created_at DESC, c.id DESC
    """, (patient_id,)).fetchall()

def delete_chronic_condition(condition_id):
    conn = get_connection()
    conn.execute("DELETE FROM chronic_conditions WHERE id = ?", (condition_id,))
    conn.commit()

def update_chronic_condition(condition_id, condition, since, notes):
    """Same reasoning as update_allergy() above -- added_by/created_at stay
    exactly as originally recorded; only the fields a doctor/nurse can get
    wrong while transcribing get changed."""
    conn = get_connection()
    conn.execute("""
        UPDATE chronic_conditions SET condition = ?, since = ?, notes = ?
        WHERE id = ?
    """, (condition, since, notes, condition_id))
    conn.commit()

def save_lab_result(patient_id, staff_id, file_name, file_data, file_type, notes):
    conn = get_connection()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute("""
        INSERT INTO lab_results (patient_id, staff_id, file_name, file_data, file_type, notes, uploaded_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (patient_id, staff_id, file_name, sqlite3.Binary(file_data), file_type, notes, now_str))
    conn.commit()

def get_lab_results(patient_id):
    return get_connection().execute("""
        SELECT l.*, s.name as uploaded_by_name 
        FROM lab_results l
        LEFT JOIN staff s ON l.staff_id = s.id
        WHERE l.patient_id = ?
        ORDER BY l.uploaded_at DESC, l.id DESC
    """, (patient_id,)).fetchall()

def add_lab_value(patient_id, staff_id, test_name, value, unit, reference_range, flag):
    conn = get_connection()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute("""
        INSERT INTO lab_values (patient_id, staff_id, test_name, value, unit, reference_range, flag, recorded_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (patient_id, staff_id, test_name, value, unit, reference_range, flag, now_str))
    conn.commit()

def save_lab_values(patient_id, staff_id, lab_values):
    """Batch-inserts a list of lab value dicts (test_name, value, unit,
    reference_range, flag) recorded at the same moment -- used by both the
    AI document-extraction review and the consultation lab-mention review,
    so both paths write through one place instead of each rolling its own
    insert loop. Mirrors save_medications' shape for consistency."""
    if not lab_values:
        return
    conn = get_connection()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for lv in lab_values:
        conn.execute("""
            INSERT INTO lab_values (patient_id, staff_id, test_name, value, unit, reference_range, flag, recorded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            patient_id, staff_id, (lv.get("test_name") or "").strip(),
            lv.get("value"), (lv.get("unit") or "").strip(),
            (lv.get("reference_range") or "").strip(), lv.get("flag") or "Normal", now_str
        ))
    conn.commit()

def get_lab_values_history(patient_id):
    return get_connection().execute("""
        SELECT l.*, s.name as staff_name 
        FROM lab_values l
        LEFT JOIN staff s ON l.staff_id = s.id
        WHERE l.patient_id = ?
        ORDER BY l.recorded_at ASC, l.id ASC
    """, (patient_id,)).fetchall()

def save_followup(patient_id, consultation_id, staff_id, due_date, notes):
    conn = get_connection()
    conn.execute("""
        INSERT INTO followups (patient_id, consultation_id, staff_id, due_date, notes)
        VALUES (?, ?, ?, ?, ?)
    """, (patient_id, consultation_id, staff_id, due_date, notes))
    conn.commit()

def get_patient_followups(patient_id):
    return get_connection().execute("""
        SELECT f.*, s.name as staff_name 
        FROM followups f
        LEFT JOIN staff s ON f.staff_id = s.id
        WHERE f.patient_id = ?
        ORDER BY f.due_date DESC
    """, (patient_id,)).fetchall()

def get_all_pending_followups():
    return get_connection().execute("""
        SELECT f.*, p.name as patient_name, p.mrn, s.name as staff_name 
        FROM followups f
        JOIN patients p ON f.patient_id = p.id
        LEFT JOIN staff s ON f.staff_id = s.id
        WHERE f.status = 'pending'
        ORDER BY f.due_date ASC
    """).fetchall()

def update_followup_status(followup_id, status):
    conn = get_connection()
    conn.execute("UPDATE followups SET status = ? WHERE id = ?", (status, followup_id))
    conn.commit()

# ── Patient History / Timeline (Step 7) ─────────────────────────────────────

def get_patient_timeline_events(patient_id):
    """Fetches every source row needed to build a patient's full chronological
    history: consultations, standalone vitals (consultation_id IS NULL —
    vitals tied to a consultation are shown nested under that consultation
    instead, so they don't appear twice), lab values, uploaded lab documents,
    allergies, chronic conditions, and follow-ups. Returns raw rows grouped
    by source; merging everything into one chronological list is a display
    concern handled by the caller, not a query concern."""
    conn = get_connection()

    consultations = conn.execute("""
        SELECT c.*, s.name as staff_name, s.department, s.role
        FROM consultations c
        LEFT JOIN staff s ON c.staff_id = s.id
        WHERE c.patient_id = ?
        ORDER BY c.recorded_at ASC, c.id ASC
    """, (patient_id,)).fetchall()

    standalone_vitals = conn.execute("""
        SELECT v.*, s.name as staff_name
        FROM vitals v
        LEFT JOIN staff s ON v.staff_id = s.id
        WHERE v.patient_id = ? AND v.consultation_id IS NULL
        ORDER BY v.recorded_at ASC, v.id ASC
    """, (patient_id,)).fetchall()

    lab_values = conn.execute("""
        SELECT l.*, s.name as staff_name
        FROM lab_values l
        LEFT JOIN staff s ON l.staff_id = s.id
        WHERE l.patient_id = ?
        ORDER BY l.recorded_at ASC, l.id ASC
    """, (patient_id,)).fetchall()

    # file_data (BLOB) deliberately excluded — the timeline only needs to
    # know a document was uploaded, not carry its bytes through the merge.
    lab_results = conn.execute("""
        SELECT id, patient_id, staff_id, file_name, file_type, notes, uploaded_at
        FROM lab_results
        WHERE patient_id = ?
        ORDER BY uploaded_at ASC, id ASC
    """, (patient_id,)).fetchall()

    allergies = conn.execute("""
        SELECT a.*, s.name as added_by_name
        FROM allergies a
        LEFT JOIN staff s ON a.added_by = s.id
        WHERE a.patient_id = ?
        ORDER BY a.created_at ASC, a.id ASC
    """, (patient_id,)).fetchall()

    chronic_conditions = conn.execute("""
        SELECT c.*, s.name as added_by_name
        FROM chronic_conditions c
        LEFT JOIN staff s ON c.added_by = s.id
        WHERE c.patient_id = ?
        ORDER BY c.created_at ASC, c.id ASC
    """, (patient_id,)).fetchall()

    followups = conn.execute("""
        SELECT f.*, s.name as staff_name
        FROM followups f
        LEFT JOIN staff s ON f.staff_id = s.id
        WHERE f.patient_id = ?
        ORDER BY f.created_at ASC, f.id ASC
    """, (patient_id,)).fetchall()

    return {
        "consultations":      consultations,
        "standalone_vitals":  standalone_vitals,
        "lab_values":         lab_values,
        "lab_results":        lab_results,
        "allergies":          allergies,
        "chronic_conditions": chronic_conditions,
        "followups":          followups,
    }

# ── Audit & Dashboard ───────────────────────────────────────────────────────

def log_audit(action, staff_id, patient_id=None, details=None):
    conn = get_connection()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute("""
        INSERT INTO audit_logs (action, staff_id, patient_id, details, created_at)
        VALUES (?, ?, ?, ?, ?)
    """, (action, staff_id, patient_id, details, now_str))
    conn.commit()

def get_audit_logs(limit=300, staff_id=None):
    conn = get_connection()
    query = """
        SELECT a.*, s.name as staff_name, p.name as patient_name, p.mrn
        FROM audit_logs a
        LEFT JOIN staff s ON a.staff_id = s.id
        LEFT JOIN patients p ON a.patient_id = p.id
    """
    params = []
    if staff_id:
        query += " WHERE a.staff_id = ?"
        params.append(staff_id)
    query += " ORDER BY a.created_at DESC, a.id DESC LIMIT ?"
    params.append(limit)
    return conn.execute(query, params).fetchall()

def get_patient_count():
    """Deliberately separate from get_dashboard_stats() below -- that bundle
    computes a lot more (daily/department breakdowns, top staff) and is only
    meant for the admin-only Dashboard page. Any page that just needs a
    quick total (e.g. the home page, visible to every signed-in role) can
    call this single COUNT instead of paying for the rest of that bundle."""
    return get_connection().execute("SELECT COUNT(*) FROM patients").fetchone()[0]

def get_dashboard_stats():
    conn = get_connection()
    today_str = datetime.now().strftime("%Y-%m-%d")
    
    stats = {}
    stats['total_patients'] = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
    stats['total_consults'] = conn.execute("SELECT COUNT(*) FROM consultations").fetchone()[0]
    stats['patients_today'] = conn.execute("SELECT COUNT(*) FROM patients WHERE date(created_at) = ?", (today_str,)).fetchone()[0]
    stats['consults_today'] = conn.execute("SELECT COUNT(*) FROM consultations WHERE date(recorded_at) = ?", (today_str,)).fetchone()[0]
    stats['overdue_followups'] = conn.execute("SELECT COUNT(*) FROM followups WHERE status='pending' AND due_date < ?", (today_str,)).fetchone()[0]
    stats['pending_followups'] = conn.execute("SELECT COUNT(*) FROM followups WHERE status='pending'").fetchone()[0]
    stats['total_staff'] = conn.execute("SELECT COUNT(*) FROM staff WHERE is_active = 1").fetchone()[0]

    daily = conn.execute("""
        SELECT date(recorded_at) as day, COUNT(*) as cnt
        FROM consultations
        WHERE date(recorded_at) >= date(?, '-14 days')
        GROUP BY day ORDER BY day
    """, (today_str,)).fetchall()
    stats['daily_stats'] = [dict(r) for r in daily]

    dept = conn.execute("""
        SELECT s.department, COUNT(c.id) as cnt
        FROM consultations c
        LEFT JOIN staff s ON c.staff_id = s.id
        WHERE date(c.recorded_at) >= date(?, '-30 days')
        GROUP BY s.department
    """, (today_str,)).fetchall()
    stats['dept_stats'] = [dict(r) for r in dept]

    top = conn.execute("""
        SELECT s.name, s.role, s.department, COUNT(c.id) as cnt
        FROM consultations c
        LEFT JOIN staff s ON c.staff_id = s.id
        WHERE date(c.recorded_at) >= date(?, '-30 days')
        GROUP BY s.id
        ORDER BY cnt DESC LIMIT 5
    """, (today_str,)).fetchall()
    stats['top_staff'] = [dict(r) for r in top]

    return stats

# ── Backup & Restore ─────────────────────────────────────────────────────────
# Backups are plain timestamped directories under BACKUP_DIR holding a copy
# of the live db file plus the audio_records folder -- no separate backup
# format or index file to keep in sync with the schema itself, so anything
# that can browse a filesystem can also inspect or copy a backup by hand.
#
# This used to live in app.py (UI-adjacent), but restore_backup() below needs
# to call it as its own mandatory safety step, so both now live together
# here as one source of truth for "what a backup contains" -- app.py imports
# all three instead of keeping its own copy.

def run_backup() -> str:
    """Copies the current live database and audio folder into a new
    timestamped backup directory, then prunes down to the most recent 7
    backups. Used by the nightly auto-backup check, the admin 'Backup Now'
    button, and as the mandatory safety step inside restore_backup() below
    -- one function, every caller agrees on exactly what a 'backup'
    contains.

    Guards against two calls landing on the same directory name (e.g. a
    manual 'Backup Now' click immediately followed by restore_backup()'s
    own mandatory safety backup, both within the same second) by appending
    a numeric suffix until the name is free, generically -- this has
    nothing to do with *why* two backups happened close together, only that
    a collision must never silently overwrite an earlier backup's contents
    with whatever is live at the time of the second call."""
    Path(BACKUP_DIR).mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    base_backup_path = os.path.join(BACKUP_DIR, f"backup_{timestamp}")
    backup_path = base_backup_path
    suffix = 0
    while os.path.exists(backup_path):
        suffix += 1
        backup_path = f"{base_backup_path}-{suffix}"
    os.makedirs(backup_path, exist_ok=True)

    if os.path.exists(DB_PATH):
        shutil.copy2(DB_PATH, os.path.join(backup_path, "ghalib_medical.db"))
    if os.path.exists(AUDIO_DIR):
        shutil.copytree(AUDIO_DIR, os.path.join(backup_path, "audio_records"), dirs_exist_ok=True)

    all_backups = sorted(
        [d for d in Path(BACKUP_DIR).iterdir() if d.is_dir()],
        key=lambda d: d.stat().st_mtime
    )
    for old in all_backups[:-7]:
        shutil.rmtree(old, ignore_errors=True)

    return backup_path

def should_run_daily_backup() -> bool:
    """True once per calendar day -- checked at app startup so a clinic that
    leaves the app running for days doesn't silently go without backups,
    without needing an actual scheduler/cron process alongside it."""
    today = datetime.now().strftime("%Y-%m-%d")
    if not Path(BACKUP_DIR).exists():
        return True
    return not any(
        d.is_dir() and d.name.startswith(f"backup_{today}")
        for d in Path(BACKUP_DIR).iterdir()
    )

def list_backups() -> list[dict]:
    """Filesystem listing of every backup folder currently on disk, newest
    first -- each entry carries enough to display and act on it (folder
    name, full path for restore_backup(), last-modified time, total size on
    disk). Pure read, no caching: backups change rarely (at most a few times
    a day) and a full directory walk over a handful of small backup folders
    is cheap, so there's no staleness risk worth a cache layer here."""
    bp = Path(BACKUP_DIR)
    if not bp.exists():
        return []
    backups = []
    for d in bp.iterdir():
        if not d.is_dir():
            continue
        try:
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            mtime = d.stat().st_mtime
        except OSError:
            continue  # a backup folder being touched by something else right now -- skip it, don't crash
        backups.append({
            "name":         d.name,
            "path":         str(d),
            "modified_at":  datetime.fromtimestamp(mtime),
            "size_bytes":   size,
        })
    backups.sort(key=lambda b: b["modified_at"], reverse=True)
    return backups

def restore_backup(backup_path: str) -> str:
    """Restores the live database and audio folder from a previously-created
    backup directory (see run_backup() above).

    MANDATORY SAFETY STEP: this always takes a fresh backup of the current
    live state via run_backup() before touching anything else, and returns
    that backup's path. Restoring the wrong backup, or one that turns out to
    be bad, is therefore itself always undoable by restoring that safety
    backup right back -- the same "never actually destroy data" principle
    already used by every soft-delete in this app (staff, patients), applied
    to the one place in the app where data really does get overwritten on
    disk.

    FILE-SWAP MECHANICS (read this before assuming a restore "just works"):
    Files are swapped in with os.replace() -- an atomic rename -- rather than
    being copied directly on top of the live files. This matters because
    Streamlit serves a clinic-wide, multi-user app: at the exact moment an
    admin clicks Restore, some other signed-in staff member, in a different
    browser tab/session, could plausibly have an sqlite3 connection open for
    a read or write. An in-place overwrite (writing new bytes into the
    existing file) could hand that connection a half-written, torn file
    mid-read. An atomic rename instead swaps the whole file in one
    filesystem operation: on Unix, any connection that already has the old
    file open keeps reading/writing the old (now-unlinked) file undisturbed
    until it closes that handle; only connections opened *after* the rename
    see the restored file. On Windows, this still relies on the existing
    handle having been opened with delete-sharing enabled (SQLite's default
    Windows VFS does this), so the rename can typically proceed even with
    the db "open" elsewhere -- but if some handle doesn't allow it, this
    function will raise rather than silently corrupt anything.

    WHAT THIS DOES **NOT** DO: it does not reach into another session's
    already-open connection and make it instantly aware of the restored
    data, and it cannot recover a write that a concurrent session was in the
    middle of committing at that exact instant. That's why the UI calling
    this function should make the admin restart the app afterward (stop and
    relaunch the Streamlit process) before anyone keeps using it, rather
    than assuming every active session adjusts itself automatically the
    moment this function returns.
    """
    src = Path(backup_path)
    if not src.exists() or not src.is_dir():
        raise FileNotFoundError(f"Backup not found: {backup_path}")

    src_db = src / "ghalib_medical.db"
    if not src_db.exists():
        raise FileNotFoundError(f"No database file inside backup: {backup_path}")

    # Take the mandatory safety backup of whatever is live RIGHT NOW, before
    # a single byte of the restore below touches anything.
    safety_backup_path = run_backup()

    # ── Database file: copy into a temp file alongside it, then atomically
    # rename that temp file into place. ──
    db_dir = str(Path(DB_PATH).parent) or "."
    tmp_fd, tmp_path = tempfile.mkstemp(prefix=".restore_tmp_", dir=db_dir)
    os.close(tmp_fd)
    try:
        shutil.copy2(src_db, tmp_path)
        os.replace(tmp_path, DB_PATH)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    # ── Audio folder: build the restored copy fully in a sibling temp
    # directory first, then swap directories in -- so a failure partway
    # through a large copy never leaves the live audio_records folder
    # half-replaced (some old files gone, some new files missing). ──
    src_audio = src / "audio_records"
    if src_audio.exists():
        tmp_audio_dir = f"{AUDIO_DIR}.restore_tmp"
        old_audio_dir = f"{AUDIO_DIR}.restore_old"
        for stale in (tmp_audio_dir, old_audio_dir):
            if os.path.exists(stale):
                shutil.rmtree(stale, ignore_errors=True)

        shutil.copytree(src_audio, tmp_audio_dir)

        if os.path.exists(AUDIO_DIR):
            os.replace(AUDIO_DIR, old_audio_dir)
        os.replace(tmp_audio_dir, AUDIO_DIR)
        shutil.rmtree(old_audio_dir, ignore_errors=True)
    # If this particular backup has no audio_records folder at all (e.g. a
    # very old backup predating any recordings), the live audio folder is
    # left untouched rather than being deleted -- restoring an old db
    # snapshot should not destroy audio recorded since.

    return safety_backup_path