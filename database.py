"""
database.py
-----------
SQLite persistence layer for the Knee OA Analysis & Implant Sizing platform.

Tables
------
users      : login credentials for clinicians/researchers using the app
patients   : master record for each patient (one row per patient, unique MRN)
analyses   : one row per analysis run (an "episode"), linked to a patient

This module intentionally uses only the Python standard library (sqlite3)
so that it has no extra runtime dependency beyond what is already listed
in requirements.txt.
"""

import sqlite3
import json
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager

DB_PATH = Path(__file__).parent / "data" / "knee_oa.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


@contextmanager
def get_connection():
    """Yield a SQLite connection with foreign keys enforced and Row access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    """Create all tables if they do not already exist."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                username        TEXT UNIQUE NOT NULL,
                password_hash   TEXT NOT NULL,
                salt            TEXT NOT NULL,
                full_name       TEXT,
                role            TEXT DEFAULT 'clinician',
                created_at      TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS patients (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                mrn             TEXT UNIQUE NOT NULL,       -- Medical Record Number / Patient ID
                full_name       TEXT NOT NULL,
                age             INTEGER,
                sex             TEXT,                       -- 'M' or 'F'
                contact         TEXT,
                notes           TEXT,
                created_by      TEXT,
                created_at      TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analyses (
                id                      INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id              INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
                created_by              TEXT,
                created_at              TEXT NOT NULL,
                image_name              TEXT,
                modality                TEXT,
                pixel_spacing_mm        REAL,
                meniscus_avg_mm         REAL,
                meniscus_min_mm         REAL,
                meniscus_max_mm         REAL,
                meniscus_profile_json   TEXT,      -- list of {location, thickness_mm}
                oa_risk_label           TEXT,
                oa_risk_prob            REAL,
                femoral_width_mm        REAL,
                femoral_ap_mm           REAL,
                tibial_width_mm         REAL,
                tibial_ap_mm            REAL,
                implant_recommendation_json TEXT,  -- ranked list of implant matches
                lifestyle_advice_json   TEXT,
                notes                   TEXT
            );
            """
        )


# ---------------------------------------------------------------------------
# User management
# ---------------------------------------------------------------------------

def create_user(username, password_hash, salt, full_name="", role="clinician"):
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO users (username, password_hash, salt, full_name, role, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (username, password_hash, salt, full_name, role, datetime.utcnow().isoformat()),
        )


def get_user(username):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        return dict(row) if row else None


def username_exists(username):
    return get_user(username) is not None


# ---------------------------------------------------------------------------
# Patient management
# ---------------------------------------------------------------------------

def create_patient(mrn, full_name, age, sex, contact, notes, created_by):
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO patients (mrn, full_name, age, sex, contact, notes, created_by, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (mrn, full_name, age, sex, contact, notes, created_by, datetime.utcnow().isoformat()),
        )
        return cur.lastrowid


def mrn_exists(mrn):
    with get_connection() as conn:
        row = conn.execute("SELECT id FROM patients WHERE mrn = ?", (mrn,)).fetchone()
        return row is not None


def get_patient_by_mrn(mrn):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM patients WHERE mrn = ?", (mrn,)).fetchone()
        return dict(row) if row else None


def get_patient_by_id(patient_id):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
        return dict(row) if row else None


def search_patients(query):
    """Search by MRN or name (case-insensitive, partial match)."""
    like = f"%{query.strip()}%"
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM patients WHERE mrn LIKE ? OR full_name LIKE ? ORDER BY created_at DESC",
            (like, like),
        ).fetchall()
        return [dict(r) for r in rows]


def list_all_patients():
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM patients ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Analysis history
# ---------------------------------------------------------------------------

def save_analysis(patient_id, created_by, result: dict):
    """Persist one completed analysis 'episode' for a patient."""
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO analyses (
                patient_id, created_by, created_at, image_name, modality, pixel_spacing_mm,
                meniscus_avg_mm, meniscus_min_mm, meniscus_max_mm, meniscus_profile_json,
                oa_risk_label, oa_risk_prob,
                femoral_width_mm, femoral_ap_mm, tibial_width_mm, tibial_ap_mm,
                implant_recommendation_json, lifestyle_advice_json, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                patient_id,
                created_by,
                datetime.utcnow().isoformat(),
                result.get("image_name"),
                result.get("modality"),
                result.get("pixel_spacing_mm"),
                result.get("meniscus_avg_mm"),
                result.get("meniscus_min_mm"),
                result.get("meniscus_max_mm"),
                json.dumps(result.get("meniscus_profile", [])),
                result.get("oa_risk_label"),
                result.get("oa_risk_prob"),
                result.get("femoral_width_mm"),
                result.get("femoral_ap_mm"),
                result.get("tibial_width_mm"),
                result.get("tibial_ap_mm"),
                json.dumps(result.get("implant_recommendation", [])),
                json.dumps(result.get("lifestyle_advice", [])),
                result.get("notes", ""),
            ),
        )


def get_patient_history(patient_id):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM analyses WHERE patient_id = ? ORDER BY created_at DESC", (patient_id,)
        ).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            d["meniscus_profile"] = json.loads(d.pop("meniscus_profile_json") or "[]")
            d["implant_recommendation"] = json.loads(d.pop("implant_recommendation_json") or "[]")
            d["lifestyle_advice"] = json.loads(d.pop("lifestyle_advice_json") or "[]")
            results.append(d)
        return results
