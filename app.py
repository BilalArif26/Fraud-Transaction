import os
import json
import sqlite3
import streamlit as st

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError:
    psycopg2 = None
    RealDictCursor = None


def get_database_url() -> str:
    try:
        if "DATABASE_URL" in st.secrets and st.secrets["DATABASE_URL"]:
            return str(st.secrets["DATABASE_URL"]).strip()
    except Exception:
        pass
    return os.environ.get("DATABASE_URL", "").strip()


DATABASE_URL = get_database_url()
USE_POSTGRES = bool(DATABASE_URL and psycopg2 is not None)


def get_conn():
    if USE_POSTGRES:
        return psycopg2.connect(DATABASE_URL, sslmode="require")
    return sqlite3.connect("verifyhire.db", check_same_thread=False)


def _ph() -> str:
    return "%s" if USE_POSTGRES else "?"


def init_db():
    conn = get_conn()
    cur = conn.cursor()

    if USE_POSTGRES:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id SERIAL PRIMARY KEY,
                title TEXT,
                company TEXT,
                source_url TEXT,
                input_type TEXT,
                risk_score INTEGER,
                verdict TEXT,
                reasons_json TEXT,
                recommendation TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                id SERIAL PRIMARY KEY,
                company TEXT,
                job_title TEXT,
                platform TEXT,
                contact_info TEXT,
                evidence_notes TEXT,
                status TEXT DEFAULT 'Pending Review',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS verified_companies (
                id SERIAL PRIMARY KEY,
                company_name TEXT UNIQUE NOT NULL,
                official_domain TEXT NOT NULL,
                careers_url TEXT,
                sector TEXT,
                notes TEXT
            )
        """)
    else:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT,
                company TEXT,
                source_url TEXT,
                input_type TEXT,
                risk_score INTEGER,
                verdict TEXT,
                reasons_json TEXT,
                recommendation TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                company TEXT,
                job_title TEXT,
                platform TEXT,
                contact_info TEXT,
                evidence_notes TEXT,
                status TEXT DEFAULT 'Pending Review',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS verified_companies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                company_name TEXT UNIQUE NOT NULL,
                official_domain TEXT NOT NULL,
                careers_url TEXT,
                sector TEXT,
                notes TEXT
            )
        """)

    # Default verified employers seed (sirf tab insert honge jab mojood na hon)
    seed_companies = [
        ("Systems Limited", "systemsltd.com", "https://www.systemsltd.com/careers", "IT & Software", "Official corporate domain"),
        ("NetSol Technologies", "netsoltech.com", "https://netsoltech.com/careers", "IT & Software", "Official corporate domain"),
        ("Jazz", "jazz.com.pk", "https://careers.jazz.com.pk", "Telecom", "Official corporate domain"),
        ("Zong 4G", "zong.com.pk", "https://www.zong.com.pk/careers", "Telecom", "Official corporate domain"),
        ("HBL", "hbl.com", "https://www.hbl.com/careers", "Banking", "Official corporate domain"),
        ("Meezan Bank", "meezanbank.com", "https://www.meezanbank.com/careers", "Banking", "Official corporate domain"),
        ("Engro Corporation", "engro.com", "https://www.engro.com/careers", "Conglomerate", "Official corporate domain"),
    ]
    ph = _ph()
    if USE_POSTGRES:
        cur.executemany(
            f"""
            INSERT INTO verified_companies (company_name, official_domain, careers_url, sector, notes)
            VALUES ({ph}, {ph}, {ph}, {ph}, {ph})
            ON CONFLICT (company_name) DO NOTHING
            """,
            seed_companies,
        )
    else:
        cur.executemany(
            f"""
            INSERT OR IGNORE INTO verified_companies (company_name, official_domain, careers_url, sector, notes)
            VALUES ({ph}, {ph}, {ph}, {ph}, {ph})
            """,
            seed_companies,
        )

    conn.commit()
    cur.close()
    conn.close()


def save_scan(title, company, source_url, input_type, risk_score, verdict, reasons, recommendation):
    conn = get_conn()
    cur = conn.cursor()
    ph = _ph()
    cur.execute(
        f"""
        INSERT INTO scans (title, company, source_url, input_type, risk_score, verdict, reasons_json, recommendation)
        VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
        """,
        (title, company, source_url, input_type, int(risk_score), verdict, json.dumps(reasons), recommendation),
    )
    conn.commit()
    cur.close()
    conn.close()


def save_report(company, job_title, platform, contact_info, evidence_notes):
    conn = get_conn()
    cur = conn.cursor()
    ph = _ph()
    cur.execute(
        f"""
        INSERT INTO reports (company, job_title, platform, contact_info, evidence_notes, status)
        VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, 'Pending Review')
        """,
        (company, job_title, platform, contact_info, evidence_notes),
    )
    conn.commit()
    cur.close()
    conn.close()


def update_report_status(report_id, status):
    conn = get_conn()
    cur = conn.cursor()
    ph = _ph()
    cur.execute(f"UPDATE reports SET status = {ph} WHERE id = {ph}", (status, int(report_id)))
    conn.commit()
    cur.close()
    conn.close()


def add_verified_company(company_name, official_domain, careers_url, sector, notes):
    conn = get_conn()
    cur = conn.cursor()
    ph = _ph()
    if USE_POSTGRES:
        cur.execute(
            f"""
            INSERT INTO verified_companies (company_name, official_domain, careers_url, sector, notes)
            VALUES ({ph}, {ph}, {ph}, {ph}, {ph})
            ON CONFLICT (company_name) DO NOTHING
            """,
            (company_name, official_domain, careers_url, sector, notes),
        )
    else:
        cur.execute(
            f"""
            INSERT OR IGNORE INTO verified_companies (company_name, official_domain, careers_url, sector, notes)
            VALUES ({ph}, {ph}, {ph}, {ph}, {ph})
            """,
            (company_name, official_domain, careers_url, sector, notes),
        )
    conn.commit()
    cur.close()
    conn.close()


def fetch_all(query: str, params=()):
    conn = get_conn()
    if USE_POSTGRES:
        cur = conn.cursor(cursor_factory=RealDictCursor)
        cur.execute(query, params)
        rows = [dict(r) for r in cur.fetchall()]
    else:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(query, params)
        rows = [dict(r) for r in cur.fetchall()]
    cur.close()
    conn.close()
    return rows
