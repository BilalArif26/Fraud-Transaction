import os
import re
import json
import base64
import sqlite3
from urllib.parse import urlparse

import streamlit as st
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError:
    psycopg2 = None
    RealDictCursor = None


# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="VerifyHire",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700&display=swap');

    /* Apply Montserrat safely without breaking Streamlit Material icon fonts */
    html, body, .stApp {
        font-family: 'Montserrat', sans-serif !important;
        background-color: #f4f6f9 !important;
        color: #0f172a;
    }

    h1, h2, h3, h4, p, label, input, textarea, select, li, td, th,
    .stMarkdown, .stTextInput, .stTextArea, .stSelectbox, .stDataFrame, .stRadio {
        font-family: 'Montserrat', sans-serif;
    }

    /* Preserve Streamlit Material Symbols icons (fixes 'visibility' & 'keyboard_double_arrow' text bug) */
    [data-testid="stIconMaterial"],
    .material-icons,
    .material-symbols-rounded,
    [class*="material-symbol"],
    [class*="material-icon"] {
        font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
        font-weight: normal !important;
        font-style: normal !important;
        letter-spacing: normal !important;
        text-transform: none !important;
        white-space: nowrap !important;
        -webkit-font-smoothing: antialiased;
    }

    /* Clean main container spacing */
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1200px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e2e8f0;
    }

    [data-testid="stSidebar"] h3 {
        font-weight: 700 !important;
        color: #0f172a !important;
        margin-bottom: 0 !important;
    }

    /* Sidebar nav as clean pill items */
    [data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 4px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 8px 12px !important;
        border-radius: 8px !important;
        cursor: pointer;
        transition: background-color 0.15s ease;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background-color: #f1f5f9 !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"],
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background-color: #e6f7f5 !important;
        color: #0f766e !important;
        font-weight: 600 !important;
    }

    /* Metric cards */
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 14px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }

    .metric-label {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #64748b !important;
        margin-bottom: 6px;
    }

    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #0f172a !important;
        line-height: 1.15;
        margin-bottom: 4px;
    }

    .metric-sub {
        font-size: 12px;
        color: #64748b !important;
    }

    /* Bordered content cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 12px !important;
        padding: 16px 20px !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }

    /* Inputs & selects */
    .stTextInput input,
    .stTextArea textarea,
    .stSelectbox div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 8px !important;
    }

    .stTextInput input:focus,
    .stTextArea textarea:focus {
        border-color: #0d9488 !important;
        box-shadow: 0 0 0 2px rgba(13, 148, 136, 0.12) !important;
    }

    /* Primary action buttons */
    div.stButton > button,
    div.stFormSubmitButton > button {
        background-color: #0d9488 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 0.5rem 1.25rem !important;
        transition: background-color 0.15s ease;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background-color: #0f766e !important;
    }

    div.stButton > button p,
    div.stFormSubmitButton > button p {
        color: #ffffff !important;
    }

    /* Hide 'Press Enter to submit form' / 'Press Enter to apply' instructions */
    [data-testid="InputInstructions"],
    div[data-testid="InputInstructions"] {
        display: none !important;
        visibility: hidden !important;
    }

    /* Password eye toggle button stays clean */
    [data-testid="stTextInput"] button {
        background-color: transparent !important;
        color: #475569 !important;
        border: none !important;
        box-shadow: none !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid #e2e8f0;
    }

    .stTabs [data-baseweb="tab"] {
        font-weight: 500;
        color: #475569;
        padding: 8px 16px;
    }

    .stTabs [aria-selected="true"] {
        color: #0f766e !important;
        font-weight: 600 !important;
    }

    /* Risk badges */
    .badge-low {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        background-color: #dcfce7;
        color: #166534 !important;
        font-weight: 600;
        font-size: 12px;
    }

    .badge-caution {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        background-color: #fef3c7;
        color: #92400e !important;
        font-weight: 600;
        font-size: 12px;
    }

    .badge-high {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        background-color: #fee2e2;
        color: #991b1b !important;
        font-weight: 600;
        font-size: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Secrets & Configuration Helpers
# ---------------------------------------------------------------------------
def get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets and st.secrets[key]:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()


def _sanitize_db_url(raw_url: str) -> str:
    url = raw_url.strip().strip('"').strip("'")
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    return url


DATABASE_URL = _sanitize_db_url(get_secret("DATABASE_URL"))
DB_ERROR = ""
USE_POSTGRES = False

if DATABASE_URL and psycopg2 is not None:
    try:
        _kwargs = {"connect_timeout": 10}
        if "sslmode=" not in DATABASE_URL and "localhost" not in DATABASE_URL and "127.0.0.1" not in DATABASE_URL:
            _kwargs["sslmode"] = "require"
        _test_conn = psycopg2.connect(DATABASE_URL, **_kwargs)
        _test_conn.close()
        USE_POSTGRES = True
    except Exception as _exc:
        # Sanitize error so password is never shown
        _msg = str(_exc)
        if "@" in DATABASE_URL and "://" in DATABASE_URL:
            _creds = DATABASE_URL.split("://", 1)[1].split("@", 1)[0]
            if ":" in _creds:
                _pw = _creds.split(":", 1)[1]
                if _pw:
                    _msg = _msg.replace(_pw, "***")
        DB_ERROR = _msg
        USE_POSTGRES = False


# ---------------------------------------------------------------------------
# Database Layer (PostgreSQL with SQLite Local Fallback)
# ---------------------------------------------------------------------------
def get_conn():
    if USE_POSTGRES:
        kwargs = {"connect_timeout": 10}
        if "sslmode=" not in DATABASE_URL and "localhost" not in DATABASE_URL and "127.0.0.1" not in DATABASE_URL:
            kwargs["sslmode"] = "require"
        return psycopg2.connect(DATABASE_URL, **kwargs)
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


# ---------------------------------------------------------------------------
# Knowledge Base & TF-IDF RAG Engine
# ---------------------------------------------------------------------------
ADVISORIES = [
    {
        "title": "NTISB Advisory No. 66 (29 Sep 2021)",
        "content": "Warns citizens against fake employment offers circulated via WhatsApp, SMS, and social media demanding registration fees, security deposits, or personal credentials.",
    },
    {
        "title": "Pakistan National CERT Job Scam Guidance",
        "content": "Highlights brand impersonation of banks, telecoms, and IT firms using lookalike domains and free personal email accounts such as Gmail, Yahoo, or Hotmail.",
    },
    {
        "title": "Advance Fee & Deposit Indicators",
        "content": "Legitimate employers never ask candidates to send money via Easypaisa, JazzCash, bank transfer, or crypto for interviews, training, visas, or equipment.",
    },
    {
        "title": "Identity & Data Theft Indicators",
        "content": "Requests for CNIC front/back photos, bank PINs, OTP codes, or signed blank forms before a verified interview and formal offer indicate high risk.",
    },
    {
        "title": "FTC Job Scam Indicators",
        "content": "Unrealistic guaranteed salaries for minimal work, urgent pressure to accept immediately, vague job duties, and off-platform messaging interviews are common fraud signals.",
    },
    {
        "title": "NCCIA Cybercrime Reporting",
        "content": "Preserve screenshots, phone numbers, transaction IDs, and URLs before reporting fraudulent recruitment campaigns to the National Cyber Crime Investigation Agency (NCCIA).",
    },
]

PERSONAL_DOMAINS = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "live.com", "proton.me", "icloud.com"}

_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
_adv_corpus = [f"{a['title']} {a['content']}" for a in ADVISORIES]
_adv_matrix = _vectorizer.fit_transform(_adv_corpus)


def retrieve_advisories(text: str, top_k: int = 3):
    if not text.strip():
        return ADVISORIES[:top_k]
    q_vec = _vectorizer.transform([text])
    sims = cosine_similarity(q_vec, _adv_matrix).flatten()
    top_idx = sims.argsort()[::-1][:top_k]
    return [ADVISORIES[i] for i in top_idx]


# ---------------------------------------------------------------------------
# Analysis Engine (LLM + Deterministic Fallback)
# ---------------------------------------------------------------------------
def heuristic_analyze(text: str, source_url: str = ""):
    combined = f"{text} {source_url}".lower()
    score = 10
    reasons = []
    positives = []

    checks = [
        (r"easypaisa|jazzcash|registration fee|security deposit|processing fee|advance payment", 40, "Requests advance payment or registration/deposit fee."),
        (r"\b(otp|pin|bank password|cvv)\b", 35, "Requests sensitive banking or authentication credentials (OTP/PIN/CVV)."),
        (r"cnic.*(front|back|copy|send)|send.*cnic", 20, "Requests CNIC copy early in the hiring process."),
        (r"whatsapp only|contact on whatsapp|telegram|dm for details", 18, "Pushes communication exclusively to informal messaging apps."),
        (r"@(gmail|yahoo|hotmail|outlook|live|proton)\.(com|me)", 18, "Uses a free personal email address instead of an official corporate domain."),
        (r"urgent hiring|no experience needed|guaranteed salary|earn \d+ daily|limited seats", 15, "Uses urgency, guaranteed earnings, or unrealistic compensation claims."),
    ]
    for pattern, pts, msg in checks:
        if re.search(pattern, combined):
            score += pts
            reasons.append(msg)

    if re.search(r"interview|job description|responsibilities|qualifications", combined):
        positives.append("Includes structured role details or interview context.")
    if re.search(r"careers\.|/careers|linkedin\.com/company", combined):
        positives.append("References a career portal or company profile.")

    score = max(0, min(100, score))
    if score >= 65:
        verdict = "High Risk"
        rec = "Do not send money or CNIC/OTP details. Verify directly on the company's official website and preserve evidence if reporting to NCCIA."
    elif score >= 31:
        verdict = "Caution"
        rec = "Verify the employer's official domain, email address, and HR contact before sharing personal information."
    else:
        verdict = "Low Risk"
        rec = "No strong fraud signals were detected. Still confirm the job listing on the employer's official careers page before applying."

    return {
        "risk_score": score,
        "verdict": verdict,
        "reasons": reasons or ["No major scam signatures matched standard heuristic patterns."],
        "positive_signs": positives,
        "recommendation": rec,
    }


def analyze_with_llm(text: str, source_url: str, advisories: list, image_bytes=None, image_mime: str = "image/png"):
    provider = st.session_state.get("llm_provider", "Groq Free Tier")
    model = st.session_state.get("llm_model", "openai/gpt-oss-120b")
    api_key = (
        st.session_state.get("user_api_key", "").strip()
        or get_secret("GEMINI_API_KEY" if "Gemini" in provider else "GROQ_API_KEY")
    )

    if not api_key:
        return heuristic_analyze(text, source_url)

    base_url = (
        "https://generativelanguage.googleapis.com/v1beta/openai/"
        if "Gemini" in provider
        else "https://api.groq.com/openai/v1"
    )
    adv_text = "\n".join([f"- {a['title']}: {a['content']}" for a in advisories])
    system_prompt = (
        "You are VerifyHire, a job advertisement fraud analyst for Pakistan. "
        "Return ONLY valid JSON with keys: risk_score (int 0-100), verdict ('Low Risk'|'Caution'|'High Risk'), "
        "reasons (list of strings), positive_signs (list of strings), recommendation (string)."
    )
    user_prompt = (
        f"Analyze this job advertisement using the reference advisories.\n\n"
        f"Source URL: {source_url or 'N/A'}\n"
        f"Job Content:\n{text or 'See attached screenshot.'}\n\n"
        f"Advisories:\n{adv_text}"
    )

    try:
        client = OpenAI(api_key=api_key, base_url=base_url)
        if image_bytes and "Gemini" in provider:
            b64 = base64.b64encode(image_bytes).decode("utf-8")
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{b64}"}},
                    ],
                },
            ]
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.1,
            max_tokens=700,
        )
        raw = resp.choices[0].message.content.strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return heuristic_analyze(text, source_url)
        data = json.loads(match.group(0))
        score = max(0, min(100, int(data.get("risk_score", 50))))
        verdict = "High Risk" if score >= 65 else ("Caution" if score >= 31 else "Low Risk")
        return {
            "risk_score": score,
            "verdict": verdict,
            "reasons": data.get("reasons", []),
            "positive_signs": data.get("positive_signs", []),
            "recommendation": data.get("recommendation", "Verify on the employer's official careers page."),
        }
    except Exception:
        return heuristic_analyze(text, source_url)


def extract_domain(value: str) -> str:
    value = value.strip().lower()
    if "@" in value:
        return value.split("@")[-1].strip()
    if not value.startswith(("http://", "https://")):
        value = "https://" + value
    try:
        host = urlparse(value).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def render_badge(verdict: str) -> str:
    if verdict == "High Risk":
        return '<span class="badge-high">High Risk</span>'
    if verdict == "Caution":
        return '<span class="badge-caution">Caution</span>'
    return '<span class="badge-low">Low Risk</span>'


# ---------------------------------------------------------------------------
# Initialize Database
# ---------------------------------------------------------------------------
init_db()

if "llm_provider" not in st.session_state:
    st.session_state["llm_provider"] = "Groq Free Tier"
if "llm_model" not in st.session_state:
    st.session_state["llm_model"] = "openai/gpt-oss-120b"
if "user_api_key" not in st.session_state:
    st.session_state["user_api_key"] = ""
if "last_scan" not in st.session_state:
    st.session_state["last_scan"] = None


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### VerifyHire")
    st.caption("Job Scam Verification")
    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Scan Job",
            "Verify Company",
            "Report a Job",
            "Records",
            "Safety Guide",
            "Admin Panel",
            "Settings",
        ],
        label_visibility="collapsed",
    )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
if page == "Dashboard":
    st.markdown("## Job Verification Dashboard")
    st.write("Screen employment advertisements, inspect domain authenticity, and cross-check Pakistan cybercrime advisories before applying.")

    scans = fetch_all("SELECT id, title, company, risk_score, verdict, created_at FROM scans ORDER BY id DESC")
    reports = fetch_all("SELECT id FROM reports")
    companies = fetch_all("SELECT id FROM verified_companies")
    high_risk_count = sum(1 for s in scans if (s.get("risk_score") or 0) >= 65)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Total Scans</div><div class="metric-value">{len(scans)}</div><div class="metric-sub">Recorded analyses</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">High Risk Flagged</div><div class="metric-value">{high_risk_count}</div><div class="metric-sub">Score 65 or higher</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">User Reports</div><div class="metric-value">{len(reports)}</div><div class="metric-sub">Submitted evidence</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Verified Employers</div><div class="metric-value">{len(companies)}</div><div class="metric-sub">Official domain records</div></div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1.45, 1])
    with col_left:
        with st.container(border=True):
            st.markdown("#### Recent Scans")
            if scans:
                rows = [
                    {
                        "Time": str(s.get("created_at", ""))[:16],
                        "Title": s.get("title") or "Untitled",
                        "Company": s.get("company") or "Unknown",
                        "Risk Score": s.get("risk_score", 0),
                        "Verdict": s.get("verdict", ""),
                    }
                    for s in scans[:10]
                ]
                st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.write("No scans recorded yet. Use Scan Job to analyze an advertisement.")

    with col_right:
        with st.container(border=True):
            st.markdown("#### Common Fraud Indicators")
            st.markdown(
                "- Advance registration, training, or equipment fees via Easypaisa or JazzCash\n"
                "- Interviews conducted exclusively on WhatsApp or Telegram\n"
                "- Recruiters using personal email accounts (Gmail, Yahoo, Hotmail)\n"
                "- Early requests for CNIC copies, bank credentials, or OTP codes\n"
                "- Guaranteed high income claims with minimal requirements"
            )

elif page == "Scan Job":
    st.markdown("## Scan Job Advertisement")
    st.write("Submit job text, a listing URL, or a screenshot to assess risk against official cybercrime advisories.")

    tab_text, tab_img = st.tabs(["Text & URL", "Screenshot Upload"])

    with tab_text:
        title = st.text_input("Job Title (optional)", key="scan_title")
        company = st.text_input("Company Name (optional)", key="scan_company")
        source_url = st.text_input("Job Listing URL (optional)", key="scan_url")
        ad_text = st.text_area("Job Advertisement Text", height=180, placeholder="Paste the full job post, WhatsApp message, or email content here.", key="scan_text")
        submitted = st.button("Analyze Job Ad", key="btn_analyze_text")

        if submitted:
            if not ad_text.strip() and not source_url.strip():
                st.warning("Please provide job text or a URL to scan.")
            else:
                with st.spinner("Analyzing advertisement..."):
                    advisories = retrieve_advisories(f"{title} {company} {ad_text} {source_url}")
                    result = analyze_with_llm(ad_text, source_url, advisories)
                    save_scan(
                        title=title.strip() or "Untitled Listing",
                        company=company.strip() or "Unknown",
                        source_url=source_url.strip(),
                        input_type="Text/URL",
                        risk_score=result["risk_score"],
                        verdict=result["verdict"],
                        reasons=result["reasons"],
                        recommendation=result["recommendation"],
                    )
                    st.session_state["last_scan"] = {"result": result, "advisories": advisories}

    with tab_img:
        img_title = st.text_input("Job Title (optional)", key="img_title")
        img_company = st.text_input("Company Name (optional)", key="img_company")
        uploaded = st.file_uploader("Upload Screenshot", type=["png", "jpg", "jpeg"], key="img_upload")
        img_submitted = st.button("Analyze Screenshot", key="btn_analyze_img")

        if img_submitted:
            if not uploaded:
                st.warning("Please upload a screenshot image.")
            else:
                with st.spinner("Analyzing screenshot..."):
                    img_bytes = uploaded.read()
                    advisories = retrieve_advisories(f"{img_title} {img_company}")
                    result = analyze_with_llm(
                        f"Title: {img_title}\nCompany: {img_company}",
                        "",
                        advisories,
                        image_bytes=img_bytes,
                        image_mime=uploaded.type or "image/png",
                    )
                    save_scan(
                        title=img_title.strip() or "Screenshot Scan",
                        company=img_company.strip() or "Unknown",
                        source_url="",
                        input_type="Screenshot",
                        risk_score=result["risk_score"],
                        verdict=result["verdict"],
                        reasons=result["reasons"],
                        recommendation=result["recommendation"],
                    )
                    st.session_state["last_scan"] = {"result": result, "advisories": advisories}

    last_scan = st.session_state.get("last_scan")
    if isinstance(last_scan, dict) and "result" in last_scan:
        res = last_scan["result"]
        advs = last_scan.get("advisories", [])
        with st.container(border=True):
            st.markdown(f"### Risk Assessment &nbsp; {render_badge(res['verdict'])}", unsafe_allow_html=True)
            st.progress(int(res["risk_score"]) / 100)
            st.write(f"**Risk Score:** {res['risk_score']} / 100")

            st.markdown("**Identified Reasons**")
            for r in res.get("reasons", []):
                st.write(f"- {r}")

            if res.get("positive_signs"):
                st.markdown("**Positive Signs**")
                for p in res["positive_signs"]:
                    st.write(f"- {p}")

            st.markdown("**Recommended Action**")
            st.write(res.get("recommendation", ""))

            if advs:
                st.markdown("**Retrieved Advisories**")
                for a in advs:
                    st.write(f"- **{a['title']}:** {a['content']}")

elif page == "Verify Company":
    st.markdown("## Verify Company & Domain")
    st.write("Check an employer's email address or website URL against the verified directory.")

    companies = fetch_all("SELECT company_name, official_domain, careers_url, sector, notes FROM verified_companies ORDER BY company_name ASC")

    with st.container(border=True):
        cname = st.text_input("Company Name", key="verify_cname")
        contact = st.text_input("Email Address or Website URL", key="verify_contact")

        if cname.strip() and contact.strip():
            domain = extract_domain(contact)
            if not domain:
                st.warning("Enter a valid email or URL.")
            elif domain in PERSONAL_DOMAINS:
                st.error(f"Flagged: '{domain}' is a personal email provider, not an official corporate domain.")
            else:
                match = next((c for c in companies if c["company_name"].lower() == cname.strip().lower()), None)
                if match:
                    if domain == match["official_domain"].lower() or domain.endswith("." + match["official_domain"].lower()):
                        st.success(f"Verified match: '{domain}' matches the official domain for {match['company_name']}.")
                    else:
                        st.error(f"Domain mismatch: Expected '{match['official_domain']}' for {match['company_name']}, received '{domain}'.")
                else:
                    st.info(f"'{cname.strip()}' is not yet in the verified directory. Independently verify '{domain}' on the organization's official channels.")

    with st.container(border=True):
        st.markdown("#### Verified Employer Directory")
        st.dataframe(companies, use_container_width=True, hide_index=True)

elif page == "Report a Job":
    st.markdown("## Report a Suspicious Job")
    st.write("Submit evidence of fraudulent recruitment postings to help warn other job seekers.")

    with st.container(border=True):
        r_company = st.text_input("Company / Poster Name", key="rep_company")
        r_title = st.text_input("Job Title", key="rep_title")
        r_platform = st.selectbox("Platform", ["Facebook", "WhatsApp", "LinkedIn", "Instagram", "Job Portal", "Other"], key="rep_platform")
        r_contact = st.text_input("Phone / Email / URL", key="rep_contact")
        r_evidence = st.text_area("Evidence & Description", height=140, key="rep_evidence")
        r_submit = st.button("Submit Report", key="btn_submit_report")

        if r_submit:
            if not r_company.strip() or not r_evidence.strip():
                st.warning("Please enter at least the company/poster name and description.")
            else:
                save_report(r_company.strip(), r_title.strip(), r_platform, r_contact.strip(), r_evidence.strip())
                st.success("Report submitted with status: Pending Review.")

elif page == "Records":
    st.markdown("## Records")
    tab_scans, tab_reports = st.tabs(["Scan History", "Community Reports"])

    with tab_scans:
        verdict_filter = st.selectbox("Filter by Verdict", ["All", "High Risk", "Caution", "Low Risk"])
        ph = _ph()
        if verdict_filter == "All":
            scans = fetch_all("SELECT id, title, company, input_type, risk_score, verdict, created_at FROM scans ORDER BY id DESC")
        else:
            scans = fetch_all(
                f"SELECT id, title, company, input_type, risk_score, verdict, created_at FROM scans WHERE verdict = {ph} ORDER BY id DESC",
                (verdict_filter,),
            )
        st.dataframe(scans, use_container_width=True, hide_index=True)

    with tab_reports:
        reports = fetch_all("SELECT id, company, job_title, platform, contact_info, status, created_at FROM reports ORDER BY id DESC")
        st.dataframe(reports, use_container_width=True, hide_index=True)

elif page == "Safety Guide":
    st.markdown("## Safety Guide & Advisories")
    for adv in ADVISORIES:
        with st.container(border=True):
            st.markdown(f"#### {adv['title']}")
            st.write(adv["content"])

elif page == "Admin Panel":
    st.markdown("## Admin Panel")
    tab_mod, tab_emp = st.tabs(["Moderate Reports", "Add Verified Employer"])

    with tab_mod:
        reports = fetch_all("SELECT id, company, job_title, platform, status, created_at FROM reports ORDER BY id DESC")
        if not reports:
            st.write("No reports available for moderation.")
        else:
            st.dataframe(reports, use_container_width=True, hide_index=True)
            rep_ids = [r["id"] for r in reports]
            selected_id = st.selectbox("Select Report ID", rep_ids, key="mod_rep_id")
            new_status = st.selectbox("New Status", ["Pending Review", "Verified Scam", "Dismissed", "Escalated"], key="mod_status")
            mod_submit = st.button("Update Status", key="btn_update_status")
            if mod_submit:
                update_report_status(selected_id, new_status)
                st.success(f"Report #{selected_id} updated to {new_status}.")
                st.rerun()

    with tab_emp:
        ec_name = st.text_input("Company Name", key="emp_name")
        ec_domain = st.text_input("Official Domain (e.g., example.com)", key="emp_domain")
        ec_sector = st.text_input("Sector", key="emp_sector")
        ec_url = st.text_input("Careers URL", key="emp_url")
        ec_notes = st.text_area("Verification Notes", height=90, key="emp_notes")
        ec_submit = st.button("Add Employer", key="btn_add_emp")
        if ec_submit:
            if not ec_name.strip() or not ec_domain.strip():
                st.warning("Company name and official domain are required.")
            else:
                add_verified_company(ec_name.strip(), ec_domain.strip().lower(), ec_url.strip(), ec_sector.strip(), ec_notes.strip())
                st.success(f"Saved {ec_name.strip()} to the verified directory.")

elif page == "Settings":
    st.markdown("## Settings")
    with st.container(border=True):
        st.markdown("#### Database Status")
        if USE_POSTGRES:
            st.success("Connected to PostgreSQL (persistent cloud storage active).")
        elif DB_ERROR:
            st.error(f"PostgreSQL connection failed — running on local SQLite fallback.")
            st.code(DB_ERROR)
            st.info(
                "Common fixes: (1) Use the Supabase Session Pooler URI (pooler.supabase.com), "
                "not the Direct Connection URI (db.*.supabase.co). "
                "(2) Remove brackets around your password. "
                "(3) URL-encode special characters in your password (@ -> %40, # -> %23, : -> %3A)."
            )
        else:
            st.warning("Running on local SQLite fallback (set DATABASE_URL in Secrets for PostgreSQL).")

    with st.container(border=True):
        st.markdown("#### Analysis Engine")
        provider = st.selectbox(
            "Provider",
            ["Groq Free Tier", "Gemini Free Tier"],
            index=0 if st.session_state["llm_provider"] == "Groq Free Tier" else 1,
        )
        models = (
            ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
            if "Groq" in provider
            else ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
        )
        current_model = st.session_state["llm_model"]
        model_idx = models.index(current_model) if current_model in models else 0
        model = st.selectbox("Model", models, index=model_idx)
        user_key = st.text_input("Session API Key (optional override)", value=st.session_state["user_api_key"], type="password")

        st.session_state["llm_provider"] = provider
        st.session_state["llm_model"] = model
        st.session_state["user_api_key"] = user_key.strip()
        st.caption("Settings are applied automatically.")
