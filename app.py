import base64
import json
import os
import re
import sqlite3
from datetime import datetime
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="VerifyHire | Job Verification Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Design System & Custom Styling (Light Slate + Deep Teal)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700&display=swap');

    :root {
        --bg-main: #f4f6f9;
        --bg-surface: #ffffff;
        --bg-elevated: #f8fafc;
        --bg-sidebar: #ffffff;
        --border-subtle: #e2e8f0;
        --border-strong: #cbd5e1;
        --text-primary: #0f172a;
        --text-secondary: #334155;
        --text-muted: #64748b;
        --accent-teal: #0d9488;
        --accent-teal-hover: #0f766e;
    }

    html, body, [class*="css"] {
        font-family: 'Montserrat', sans-serif !important;
        color: var(--text-primary) !important;
    }

    .stApp {
        background-color: var(--bg-main) !important;
        color: var(--text-primary) !important;
    }

    [data-testid="stSidebar"] {
        background-color: var(--bg-sidebar) !important;
        border-right: 1px solid var(--border-subtle) !important;
    }

    [data-testid="stHeader"] {
        background-color: transparent !important;
    }

    /* Force dark visible colors on all headings, labels, and captions */
    h1, h2, h3, h4, h5, h6,
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p,
    label, label p {
        color: var(--text-primary) !important;
    }

    .stMarkdown p, .stMarkdown li, [data-testid="stSidebar"] .stRadio label span {
        color: var(--text-secondary) !important;
    }

    .stCaption, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
        color: var(--text-muted) !important;
    }

    /* Hide default Streamlit form hint */
    div[data-testid="InputInstructions"] {
        display: none !important;
    }

    /* Clean light inputs & placeholders */
    input, textarea, select,
    [data-baseweb="input"], [data-baseweb="select"], [data-baseweb="textarea"],
    [data-baseweb="select"] > div {
        background-color: var(--bg-surface) !important;
        color: var(--text-primary) !important;
        border-color: var(--border-strong) !important;
        box-shadow: none !important;
        border-radius: 8px !important;
    }

    input::placeholder, textarea::placeholder {
        color: #64748b !important;
        opacity: 1 !important;
    }

    /* Fix dark selectbox arrow icon background */
    [data-baseweb="select"] svg {
        fill: var(--text-secondary) !important;
        color: var(--text-secondary) !important;
        background-color: transparent !important;
    }

    /* Form container border */
    [data-testid="stForm"] {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        padding: 1.25rem !important;
    }

    /* Custom Cards */
    .vh-card {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }

    .vh-metric-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-muted);
        margin-bottom: 0.35rem;
    }

    .vh-metric-value {
        font-size: 1.9rem;
        font-weight: 700;
        color: var(--text-primary);
        line-height: 1.1;
    }

    .vh-metric-sub {
        font-size: 0.78rem;
        color: var(--text-secondary);
        margin-top: 0.35rem;
    }

    .vh-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.02em;
        margin-bottom: 0.25rem;
    }

    .vh-subtitle {
        font-size: 0.92rem;
        color: var(--text-secondary);
        margin-bottom: 1.5rem;
    }

    .vh-brand {
        font-size: 1.2rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        color: var(--text-primary);
        padding: 0.25rem 0 0.75rem 0;
        border-bottom: 1px solid var(--border-subtle);
        margin-bottom: 1rem;
    }

    .vh-brand span {
        color: var(--accent-teal);
    }

    /* Risk Badges */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .badge-low { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }
    .badge-caution { background: #fffbeb; color: #b45309; border: 1px solid #fde68a; }
    .badge-high { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }
    .badge-neutral { background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }

    /* Buttons */
    .stButton > button, .stFormSubmitButton > button {
        background-color: var(--accent-teal) !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.25rem !important;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background-color: var(--accent-teal-hover) !important;
        color: #ffffff !important;
    }

    /* Tabs (active & inactive both clearly visible) */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid var(--border-subtle) !important;
    }
    .stTabs [data-baseweb="tab"],
    .stTabs [data-baseweb="tab"] p {
        background-color: transparent !important;
        color: #475569 !important;
        font-weight: 500 !important;
        border: none !important;
        padding: 0.5rem 1rem !important;
    }
    .stTabs [aria-selected="true"],
    .stTabs [aria-selected="true"] p {
        color: var(--accent-teal) !important;
        font-weight: 600 !important;
        border-bottom: 2px solid var(--accent-teal) !important;
    }

    /* Score Bar */
    .score-track {
        width: 100%;
        height: 10px;
        background-color: #e2e8f0;
        border-radius: 999px;
        overflow: hidden;
        margin: 0.75rem 0 0.25rem 0;
    }
    .score-fill {
        height: 100%;
        border-radius: 999px;
    }

    .vh-divider {
        height: 1px;
        background: var(--border-subtle);
        margin: 1.25rem 0;
    }

    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--bg-elevated) !important;
        border: 1px dashed var(--border-strong) !important;
        border-radius: 10px !important;
        color: var(--text-primary) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Database Layer (SQLite)
# ---------------------------------------------------------------------------
DB_PATH = "verifyhire.db"


def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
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
            created_at TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company TEXT,
            job_title TEXT,
            platform TEXT,
            contact_info TEXT,
            evidence_notes TEXT,
            status TEXT DEFAULT 'Pending Review',
            created_at TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS verified_companies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company_name TEXT UNIQUE,
            official_domain TEXT,
            careers_url TEXT,
            sector TEXT,
            notes TEXT
        )
        """
    )

    cur.execute("SELECT COUNT(*) FROM verified_companies")
    if cur.fetchone()[0] == 0:
        seed_companies = [
            ("Systems Limited", "systemsltd.com", "https://www.systemsltd.com/careers", "Software & IT", "Publicly listed technology firm; never charges application fees."),
            ("Netsol Technologies", "netsoltech.com", "https://netsoltech.com/careers", "Software & IT", "Official hiring via corporate domain only."),
            ("10Pearls", "10pearls.com", "https://10pearls.com/careers/", "Software & IT", "Uses official @10pearls.com email addresses."),
            ("Jazz", "jazz.com.pk", "https://jobs.jazz.com.pk", "Telecom", "Official recruitment portal; no WhatsApp-only hiring."),
            ("Telenor Pakistan", "telenor.com.pk", "https://www.telenor.com.pk/about/careers/", "Telecom", "Applications accepted strictly through official portal."),
            ("HBL", "hbl.com", "https://www.hbl.com/careers", "Banking", "All communications come from @hbl.com."),
            ("FPSC", "fpsc.gov.pk", "https://www.fpsc.gov.pk", "Government", "Official federal testing service; verify challan fee notices on fpsc.gov.pk only."),
        ]
        cur.executemany(
            "INSERT OR IGNORE INTO verified_companies (company_name, official_domain, careers_url, sector, notes) VALUES (?, ?, ?, ?, ?)",
            seed_companies,
        )

    conn.commit()
    conn.close()


init_db()

# ---------------------------------------------------------------------------
# RAG Knowledge Base (Grounded in Pakistan Advisories & Scam Indicators)
# ---------------------------------------------------------------------------
KNOWLEDGE_BASE = [
    {
        "id": "NTISB-66",
        "source": "NTISB Advisory No. 66 (29 Sep 2021)",
        "category": "Official Advisory",
        "text": (
            "Fake testing services publish deceptive job advertisements on Facebook, WhatsApp, "
            "websites, and print media. Some unverified job websites republish postings solely to "
            "attract web traffic and clicks without verifying the employer. Applicants may be asked "
            "to pay an advance registration fee before any legitimate test or interview."
        ),
    },
    {
        "id": "PKCERT-WFH",
        "source": "Pakistan National CERT",
        "category": "Official Advisory",
        "text": (
            "Pakistan National CERT warns job seekers about fake freelancing offers, work-from-home "
            "schemes, and WhatsApp-based recruitment scams. Scammers lure candidates with high daily "
            "or monthly earnings for simple data entry or typing tasks requiring zero experience."
        ),
    },
    {
        "id": "FEE-SCAM",
        "source": "Scam Pattern: Advance Fee & Deposit",
        "category": "Red Flag",
        "text": (
            "Any request for a registration fee, processing charge, security deposit, training fee, "
            "or interview payment such as Rs. 500, Rs. 1,000, Rs. 1,500, or Rs. 2,000 via Easypaisa, "
            "JazzCash, or personal bank transfer prior to employment is a primary fraud indicator."
        ),
    },
    {
        "id": "DATA-THEFT",
        "source": "Scam Pattern: Identity & Data Theft",
        "category": "Red Flag",
        "text": (
            "Requesting CNIC scans, bank account numbers, debit card details, OTP verification codes, "
            "or sensitive personal credentials at the initial application stage indicates identity theft "
            "or financial phishing."
        ),
    },
    {
        "id": "DOMAIN-EMAIL",
        "source": "FTC & VerifyHire Domain Protocol",
        "category": "Verification Rule",
        "text": (
            "Legitimate organizations recruit using corporate email domains matching their official "
            "website. Free personal email providers such as gmail.com, yahoo.com, or hotmail.com, "
            "or contact restricted solely to a personal WhatsApp number, signal unverified hiring."
        ),
    },
    {
        "id": "IMPERSONATION",
        "source": "Scam Pattern: Brand Impersonation",
        "category": "Red Flag",
        "text": (
            "Scammers routinely reuse logos, trademarks, and names of recognized companies while "
            "hosting misleading application links on recently registered domains, free subdomains, "
            "or lookalike URLs. Always cross-check against the employer's official career page."
        ),
    },
    {
        "id": "URGENCY-VAGUE",
        "source": "FTC Job Scam Indicators",
        "category": "Red Flag",
        "text": (
            "High-pressure urgency phrases such as apply immediately, limited seats, guaranteed job, "
            "or instant selection paired with vague duties, missing qualifications, and unrealistic "
            "salary promises are hallmark characteristics of deceptive advertisements."
        ),
    },
    {
        "id": "NCCIA-REPORT",
        "source": "NCCIA Cybercrime Reporting",
        "category": "Safety Action",
        "text": (
            "If you encounter confirmed financial fraud, impersonation, or data theft linked to a "
            "job advertisement in Pakistan, preserve screenshots, payment receipts, phone numbers, "
            "and URLs, then submit a formal report through the official NCCIA complaint portal."
        ),
    },
]


@st.cache_resource
def build_rag_index():
    corpus = [f"{item['source']} {item['category']} {item['text']}" for item in KNOWLEDGE_BASE]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus)
    return vectorizer, matrix


def retrieve_context(query_text: str, top_k: int = 3):
    vectorizer, matrix = build_rag_index()
    q_vec = vectorizer.transform([query_text])
    scores = cosine_similarity(q_vec, matrix).flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in top_indices:
        if scores[idx] > 0.01:
            entry = KNOWLEDGE_BASE[idx].copy()
            entry["score"] = round(float(scores[idx]), 3)
            results.append(entry)
    if not results:
        results = [dict(KNOWLEDGE_BASE[0], score=0.0), dict(KNOWLEDGE_BASE[2], score=0.0)]
    return results


# ---------------------------------------------------------------------------
# API Configuration & Free-Tier Model Routing
# ---------------------------------------------------------------------------
def get_secret_or_env(key_name: str) -> str:
    try:
        if key_name in st.secrets:
            return str(st.secrets[key_name]).strip()
    except Exception:
        pass
    return os.getenv(key_name, "").strip()


PROVIDERS = {
    "Groq (Free Tier)": {
        "base_url": "https://api.groq.com/openai/v1",
        "env_key": "GROQ_API_KEY",
        "models": ["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        "supports_vision": False,
    },
    "Gemini (Free Tier)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "env_key": "GEMINI_API_KEY",
        "models": ["gemini-3.5-flash-lite", "gemini-3.8-flash"],
        "supports_vision": True,
    },
}

# Persistent settings state
if "provider" not in st.session_state:
    st.session_state["provider"] = "Groq (Free Tier)"
if "model" not in st.session_state:
    st.session_state["model"] = PROVIDERS[st.session_state["provider"]]["models"][0]
if "custom_api_key" not in st.session_state:
    st.session_state["custom_api_key"] = ""


def get_active_config():
    provider_name = st.session_state["provider"]
    model_name = st.session_state["model"]
    env_key_name = PROVIDERS[provider_name]["env_key"]
    secret_key = get_secret_or_env(env_key_name)
    api_key = secret_key if secret_key else st.session_state.get("custom_api_key", "")
    return provider_name, model_name, api_key, env_key_name, bool(secret_key)


def run_heuristic_analysis(text: str, url: str = "") -> dict:
    """Deterministic fallback scoring when no API key is configured."""
    lower = f"{text} {url}".lower()
    score = 12
    reasons = []

    if re.search(r"(registration fee|security deposit|processing fee|advance fee|easypaisa|jazzcash|pay rs|rs\.?\s*\d{3,4}.*fee)", lower):
        score += 42
        reasons.append("Advance registration fee, deposit, or mobile wallet payment requested.")
    if re.search(r"(whatsapp only|contact.*whatsapp|wa\.me)", lower):
        score += 18
        reasons.append("Contact restricted to personal WhatsApp number instead of official portal.")
    if re.search(r"(no experience|work from home|ghar baithe|daily earning|data entry)", lower):
        score += 14
        reasons.append("Low-barrier work-from-home or high-return claim requires independent verification.")
    if re.search(r"(apply immediately|urgent hiring|guaranteed job|limited seats|instant hiring)", lower):
        score += 10
        reasons.append("Urgent pressure language used to rush applicant decisions.")
    if re.search(r"(@gmail\.com|@yahoo\.com|@hotmail\.com)", lower):
        score += 12
        reasons.append("Personal email provider used instead of a verified company domain.")
    if re.search(r"(otp|cnic|bank details|card number|password)", lower):
        score += 25
        reasons.append("Sensitive personal or financial data requested prematurely.")

    score = min(score, 96)
    if not reasons:
        reasons.append("No overt advance-fee or phishing language detected; still verify official employer website.")

    verdict = "High Risk" if score >= 65 else ("Caution" if score >= 35 else "Low Risk")
    rec = (
        "Do not send money or share CNIC/OTP details. Verify the company through its official website before applying."
        if score >= 65
        else (
            "Proceed with caution. Confirm the posting directly on the employer's official career page."
            if score >= 35
            else "No strong scam indicators found, though you should always confirm domain authenticity."
        )
    )
    return {
        "risk_score": score,
        "verdict": verdict,
        "title": "Job Advertisement Scan",
        "company": "Not specified",
        "reasons": reasons,
        "positive_signs": [] if score >= 50 else ["No advance payment request identified in text."],
        "recommendation": rec,
    }


def analyze_job_with_rag(
    job_text: str,
    job_url: str,
    provider_name: str,
    model_name: str,
    api_key: str,
    image_bytes: bytes = None,
) -> tuple[dict, list]:
    rag_query = f"{job_text} {job_url}".strip()
    retrieved = retrieve_context(rag_query, top_k=3)
    context_block = "\n\n".join(
        [f"[{r['id']} - {r['source']}]: {r['text']}" for r in retrieved]
    )

    if not api_key:
        result = run_heuristic_analysis(job_text, job_url)
        return result, retrieved

    system_prompt = (
        "You are a job fraud analyst specializing in the Pakistan employment market. "
        "Evaluate the submitted job advertisement using the retrieved reference advisories. "
        "Return ONLY valid JSON with these exact keys:\n"
        '{\n'
        '  "title": "short detected job title",\n'
        '  "company": "detected company name or Not specified",\n'
        '  "risk_score": 0-100 integer,\n'
        '  "verdict": "Low Risk" | "Caution" | "High Risk",\n'
        '  "reasons": ["specific red flag or observation"],\n'
        '  "positive_signs": ["any legitimate indicators present"],\n'
        '  "recommendation": "clear actionable guidance for the applicant"\n'
        '}'
    )

    user_text = (
        f"Retrieved Reference Advisories:\n{context_block}\n\n"
        f"Submitted URL: {job_url or 'None'}\n"
        f"Submitted Advertisement Text:\n{job_text or 'Analyze attached screenshot.'}"
    )

    cfg = PROVIDERS[provider_name]
    client = OpenAI(api_key=api_key, base_url=cfg["base_url"])

    if image_bytes and cfg["supports_vision"]:
        b64_img = base64.b64encode(image_bytes).decode("utf-8")
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64_img}"},
                    },
                ],
            },
        ]
    else:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.15,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content
        parsed = json.loads(raw)
        parsed["risk_score"] = max(0, min(100, int(parsed.get("risk_score", 50))))
        if parsed.get("verdict") not in ("Low Risk", "Caution", "High Risk"):
            sc = parsed["risk_score"]
            parsed["verdict"] = "High Risk" if sc >= 65 else ("Caution" if sc >= 35 else "Low Risk")
        return parsed, retrieved
    except Exception:
        fallback = run_heuristic_analysis(job_text, job_url)
        return fallback, retrieved


def save_scan(result: dict, source_url: str, input_type: str):
    conn = get_conn()
    conn.execute(
        """
        INSERT INTO scans (title, company, source_url, input_type, risk_score, verdict, reasons_json, recommendation, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            result.get("title", "Untitled"),
            result.get("company", "Not specified"),
            source_url or "",
            input_type,
            int(result.get("risk_score", 0)),
            result.get("verdict", "Caution"),
            json.dumps(result.get("reasons", [])),
            result.get("recommendation", ""),
            datetime.now().strftime("%Y-%m-%d %H:%M"),
        ),
    )
    conn.commit()
    conn.close()


def extract_domain(value: str) -> str:
    value = value.strip().lower()
    if not value:
        return ""
    if "@" in value and "://" not in value:
        return value.split("@")[-1].strip()
    if "://" not in value:
        value = "https://" + value
    try:
        host = urlparse(value).netloc
        return host.replace("www.", "")
    except Exception:
        return ""


def badge_html(verdict: str) -> str:
    v = (verdict or "").lower()
    if "high" in v:
        return f'<span class="badge badge-high">{verdict}</span>'
    if "caution" in v or "pending" in v:
        return f'<span class="badge badge-caution">{verdict}</span>'
    if "low" in v or "verified" in v or "resolved" in v:
        return f'<span class="badge badge-low">{verdict}</span>'
    return f'<span class="badge badge-neutral">{verdict}</span>'


# ---------------------------------------------------------------------------
# Sidebar Navigation (Clean — Engine Moved to Settings)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="vh-brand">Verify<span>Hire</span></div>', unsafe_allow_html=True)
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

selected_provider, selected_model, active_api_key, env_key_name, key_from_secrets = get_active_config()


# ---------------------------------------------------------------------------
# Page: Dashboard
# ---------------------------------------------------------------------------
if page == "Dashboard":
    st.markdown('<div class="vh-title">Job Verification Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="vh-subtitle">Screen employment advertisements, inspect domain authenticity, and cross-check Pakistan cybercrime advisories before applying.</div>',
        unsafe_allow_html=True,
    )

    conn = get_conn()
    scans_df = pd.read_sql_query("SELECT * FROM scans ORDER BY id DESC", conn)
    reports_df = pd.read_sql_query("SELECT * FROM reports ORDER BY id DESC", conn)
    verified_count = conn.execute("SELECT COUNT(*) FROM verified_companies").fetchone()[0]
    conn.close()

    total_scans = len(scans_df)
    high_risk = int((scans_df["verdict"] == "High Risk").sum()) if total_scans else 0
    total_reports = len(reports_df)

    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        ("Total Scans", str(total_scans), "Recorded analyses"),
        ("High Risk Flagged", str(high_risk), "Score 65 or higher"),
        ("User Reports", str(total_reports), "Submitted evidence"),
        ("Verified Employers", str(verified_count), "Official domain records"),
    ]
    for col, (label, val, sub) in zip([c1, c2, c3, c4], metrics):
        col.markdown(
            f"""
            <div class="vh-card">
                <div class="vh-metric-label">{label}</div>
                <div class="vh-metric-value">{val}</div>
                <div class="vh-metric-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    left, right = st.columns([1.4, 1])
    with left:
        st.markdown('<div class="vh-card">', unsafe_allow_html=True)
        st.markdown("#### Recent Scans")
        if scans_df.empty:
            st.caption("No scans recorded yet. Open **Scan Job** to analyze your first advertisement.")
        else:
            display_df = scans_df[["created_at", "title", "company", "risk_score", "verdict"]].head(8)
            display_df.columns = ["Time", "Title", "Company", "Risk Score", "Verdict"]
            st.dataframe(display_df, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="vh-card">', unsafe_allow_html=True)
        st.markdown("#### Common Fraud Indicators")
        st.markdown(
            """
            - **Advance Payment:** Registration fees or deposits via mobile wallets.
            - **Personal Channels:** WhatsApp-only contact or free email domains.
            - **Unrealistic Claims:** High income with no experience required.
            - **Urgency Tactics:** Immediate hiring or guaranteed placement claims.
            - **Premature Data Requests:** Asking for CNIC, bank, or OTP codes early.
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page: Scan Job
# ---------------------------------------------------------------------------
elif page == "Scan Job":
    st.markdown('<div class="vh-title">Scan Job Advertisement</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="vh-subtitle">Paste advertisement details, add a listing URL, or upload a screenshot for risk scoring grounded in NTISB and National CERT advisories.</div>',
        unsafe_allow_html=True,
    )

    tab_text, tab_img = st.tabs(["Text & URL", "Screenshot Upload"])

    with tab_text:
        with st.form("scan_text_form", clear_on_submit=False):
            sample_url = st.text_input("Job Link (optional)", placeholder="https://example.com/careers/data-entry")
            sample_text = st.text_area(
                "Advertisement Text",
                height=190,
                placeholder=(
                    "Paste the full Facebook, WhatsApp, LinkedIn, or website job advertisement here...\n"
                    "Example: Urgent Hiring - Online Data Entry Operator. Salary: Rs. 80,000/month. "
                    "Registration fee: Rs. 1,500. Contact via WhatsApp only."
                ),
            )
            submit_text = st.form_submit_button("Analyze Advertisement")

        if submit_text:
            if not sample_text.strip() and not sample_url.strip():
                st.warning("Provide advertisement text or a job URL before running the analysis.")
            else:
                with st.spinner("Retrieving advisories and evaluating indicators..."):
                    result, sources = analyze_job_with_rag(
                        sample_text, sample_url, selected_provider, selected_model, active_api_key
                    )
                    save_scan(result, sample_url, "Text/URL")
                    st.session_state["last_scan"] = (result, sources)

    with tab_img:
        with st.form("scan_image_form", clear_on_submit=False):
            uploaded_img = st.file_uploader("Upload job screenshot (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])
            img_notes = st.text_area(
                "Additional text or context (optional)",
                height=90,
                placeholder="Add any caption, link, or phone number shown outside the screenshot.",
            )
            submit_img = st.form_submit_button("Analyze Screenshot")

        if submit_img:
            if not uploaded_img:
                st.warning("Upload a screenshot image first.")
            else:
                img_bytes = uploaded_img.getvalue()
                if not PROVIDERS[selected_provider]["supports_vision"] and active_api_key:
                    st.info("Switch provider in **Settings** to **Gemini (Free Tier)** for direct screenshot reading, or paste the text above.")
                with st.spinner("Inspecting screenshot against fraud indicators..."):
                    result, sources = analyze_job_with_rag(
                        img_notes,
                        "",
                        selected_provider,
                        selected_model,
                        active_api_key,
                        image_bytes=img_bytes,
                    )
                    save_scan(result, "", "Screenshot")
                    st.session_state["last_scan"] = (result, sources)

    if "last_scan" in st.session_state:
        scan_data = st.session_state["last_scan"]
        result, sources = scan_data[0], scan_data[1]
        score = int(result["risk_score"])
        color = "#dc2626" if score >= 65 else ("#d97706" if score >= 35 else "#059669")

        st.markdown('<div class="vh-divider"></div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="vh-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <div class="vh-metric-label">Risk Assessment</div>
                        <div style="font-size:1.25rem; font-weight:700; color:#0f172a;">{result.get('title', 'Job Advertisement')} &mdash; {result.get('company', 'Not specified')}</div>
                    </div>
                    <div>{badge_html(result['verdict'])}</div>
                </div>
                <div style="margin-top:0.9rem; display:flex; align-items:baseline; gap:0.5rem;">
                    <span style="font-size:2.4rem; font-weight:700; color:{color};">{score}</span>
                    <span style="color:#64748b; font-size:0.95rem;">/ 100 risk score</span>
                </div>
                <div class="score-track">
                    <div class="score-fill" style="width:{score}%; background:{color};"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown('<div class="vh-card">', unsafe_allow_html=True)
            st.markdown("#### Identified Reasons")
            for r in result.get("reasons", []):
                st.markdown(f"- {r}")
            if result.get("positive_signs"):
                st.markdown("#### Positive Signs")
                for p in result["positive_signs"]:
                    st.markdown(f"- {p}")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_b:
            st.markdown('<div class="vh-card">', unsafe_allow_html=True)
            st.markdown("#### Recommended Action")
            st.write(result.get("recommendation", "Verify independently before sharing personal data."))
            st.markdown("#### Retrieved Advisories (RAG)")
            for src in sources:
                st.markdown(f"**{src['source']}** ({src['category']})")
                st.caption(src["text"])
            st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page: Verify Company
# ---------------------------------------------------------------------------
elif page == "Verify Company":
    st.markdown('<div class="vh-title">Verify Company</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="vh-subtitle">Check an employer name, email address, or website link against verified corporate domains.</div>',
        unsafe_allow_html=True,
    )

    with st.form("verify_company_form"):
        c1, c2 = st.columns(2)
        company_input = c1.text_input("Company Name", placeholder="e.g., Systems Limited")
        domain_or_email = c2.text_input("Email or Website URL", placeholder="e.g., hr@gmail.com or careers.company.com")
        check_btn = st.form_submit_button("Check Authenticity")

    if check_btn:
        conn = get_conn()
        rows = conn.execute("SELECT * FROM verified_companies").fetchall()
        conn.close()

        extracted = extract_domain(domain_or_email)
        free_domains = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "live.com", "proton.me"}

        matched = None
        for r in rows:
            if company_input and company_input.strip().lower() in r["company_name"].lower():
                matched = r
                break
            if extracted and extracted.endswith(r["official_domain"]):
                matched = r
                break

        st.markdown('<div class="vh-card">', unsafe_allow_html=True)
        if matched:
            domain_ok = (not extracted) or extracted.endswith(matched["official_domain"])
            if domain_ok:
                st.markdown(f"{badge_html('Verified Record')} &nbsp; **{matched['company_name']}**", unsafe_allow_html=True)
                st.write(f"Official domain: `{matched['official_domain']}` | Careers: {matched['careers_url']}")
                st.caption(matched["notes"])
            else:
                st.markdown(f"{badge_html('High Risk')} &nbsp; **Possible Domain Mismatch**", unsafe_allow_html=True)
                st.write(
                    f"Submitted domain `{extracted}` does not match the official domain "
                    f"`{matched['official_domain']}` for **{matched['company_name']}**."
                )
        elif extracted in free_domains:
            st.markdown(f"{badge_html('Caution')} &nbsp; **Personal Email Domain Detected**", unsafe_allow_html=True)
            st.write(f"`{extracted}` is a free personal email provider. Verify the company through its official website before proceeding.")
        else:
            st.markdown(f"{badge_html('Unverified')} &nbsp; **No Local Record Found**", unsafe_allow_html=True)
            st.write("This employer is not in the local verified directory yet. Confirm its SECP registration, LinkedIn presence, and official career page independently.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("#### Verified Employer Directory")
    conn = get_conn()
    vdf = pd.read_sql_query("SELECT company_name, official_domain, sector, careers_url FROM verified_companies", conn)
    conn.close()
    vdf.columns = ["Company", "Official Domain", "Sector", "Careers Portal"]
    st.dataframe(vdf, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page: Report a Job
# ---------------------------------------------------------------------------
elif page == "Report a Job":
    st.markdown('<div class="vh-title">Report Suspicious Job</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="vh-subtitle">Submit evidence of misleading or fraudulent job advertisements for review.</div>',
        unsafe_allow_html=True,
    )

    with st.form("report_job_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        rep_company = c1.text_input("Company / Poster Name")
        rep_title = c2.text_input("Job Title")
        c3, c4 = st.columns(2)
        rep_platform = c3.selectbox("Platform", ["Facebook", "WhatsApp", "LinkedIn", "Instagram", "Job Portal", "Other"])
        rep_contact = c4.text_input("Phone / Email / URL")
        rep_notes = st.text_area("Evidence & Description", height=130, placeholder="Include any fee requested, salary promises, or suspicious links.")
        submitted = st.form_submit_button("Submit Report")

    if submitted:
        if not rep_company.strip() or not rep_notes.strip():
            st.warning("Company/poster name and description are required.")
        else:
            conn = get_conn()
            conn.execute(
                """
                INSERT INTO reports (company, job_title, platform, contact_info, evidence_notes, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'Pending Review', ?)
                """,
                (
                    rep_company.strip(),
                    rep_title.strip() or "Unspecified",
                    rep_platform,
                    rep_contact.strip(),
                    rep_notes.strip(),
                    datetime.now().strftime("%Y-%m-%d %H:%M"),
                ),
            )
            conn.commit()
            conn.close()
            st.success("Report submitted for verification review.")


# ---------------------------------------------------------------------------
# Page: Records
# ---------------------------------------------------------------------------
elif page == "Records":
    st.markdown('<div class="vh-title">Verification Records</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="vh-subtitle">Browse historical scan outcomes and submitted community reports.</div>',
        unsafe_allow_html=True,
    )

    tab_s, tab_r = st.tabs(["Scan History", "Community Reports"])
    conn = get_conn()

    with tab_s:
        sdf = pd.read_sql_query("SELECT id, created_at, title, company, input_type, risk_score, verdict FROM scans ORDER BY id DESC", conn)
        if sdf.empty:
            st.caption("No scans saved yet.")
        else:
            verdict_filter = st.selectbox("Filter by verdict", ["All", "High Risk", "Caution", "Low Risk"])
            if verdict_filter != "All":
                sdf = sdf[sdf["verdict"] == verdict_filter]
            sdf.columns = ["ID", "Time", "Title", "Company", "Source", "Score", "Verdict"]
            st.dataframe(sdf, use_container_width=True, hide_index=True)

    with tab_r:
        rdf = pd.read_sql_query("SELECT id, created_at, company, job_title, platform, status FROM reports ORDER BY id DESC", conn)
        if rdf.empty:
            st.caption("No reports submitted yet.")
        else:
            rdf.columns = ["ID", "Time", "Company", "Job Title", "Platform", "Status"]
            st.dataframe(rdf, use_container_width=True, hide_index=True)

    conn.close()


# ---------------------------------------------------------------------------
# Page: Safety Guide
# ---------------------------------------------------------------------------
elif page == "Safety Guide":
    st.markdown('<div class="vh-title">Job Seeker Safety Guide</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="vh-subtitle">Reference advisories and preventive guidelines tailored for online applicants in Pakistan.</div>',
        unsafe_allow_html=True,
    )

    for item in KNOWLEDGE_BASE:
        st.markdown(
            f"""
            <div class="vh-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.4rem;">
                    <strong style="color:#0f172a;">{item['source']}</strong>
                    <span class="badge badge-neutral">{item['category']}</span>
                </div>
                <div style="color:#334155; font-size:0.9rem; line-height:1.55;">{item['text']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page: Admin Panel
# ---------------------------------------------------------------------------
elif page == "Admin Panel":
    st.markdown('<div class="vh-title">Admin Review Panel</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="vh-subtitle">Review user-submitted reports and add verified employers to the directory.</div>',
        unsafe_allow_html=True,
    )

    tab_rev, tab_add = st.tabs(["Moderate Reports", "Add Verified Employer"])

    with tab_rev:
        conn = get_conn()
        reports = conn.execute("SELECT * FROM reports ORDER BY id DESC").fetchall()
        if not reports:
            st.caption("No reports available for moderation.")
        else:
            report_options = {f"#{r['id']} - {r['company']} ({r['status']})": r["id"] for r in reports}
            chosen = st.selectbox("Select Report", list(report_options.keys()))
            new_status = st.selectbox("Update Status", ["Pending Review", "Verified Scam", "Dismissed", "Escalated"])
            if st.button("Save Status"):
                conn.execute("UPDATE reports SET status = ? WHERE id = ?", (new_status, report_options[chosen]))
                conn.commit()
                st.success("Report status updated.")
                st.rerun()
        conn.close()

    with tab_add:
        with st.form("add_verified_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            v_name = c1.text_input("Company Name")
            v_domain = c2.text_input("Official Domain (e.g., example.com)")
            c3, c4 = st.columns(2)
            v_sector = c3.text_input("Sector")
            v_url = c4.text_input("Careers URL")
            v_notes = st.text_input("Verification Notes")
            add_btn = st.form_submit_button("Add to Verified Directory")

        if add_btn:
            if not v_name.strip() or not v_domain.strip():
                st.warning("Company name and official domain are required.")
            else:
                conn = get_conn()
                conn.execute(
                    "INSERT OR REPLACE INTO verified_companies (company_name, official_domain, careers_url, sector, notes) VALUES (?, ?, ?, ?, ?)",
                    (v_name.strip(), extract_domain(v_domain), v_url.strip(), v_sector.strip(), v_notes.strip()),
                )
                conn.commit()
                conn.close()
                st.success(f"{v_name.strip()} added to verified directory.")


# ---------------------------------------------------------------------------
# Page: Settings (Analysis Engine moved here)
# ---------------------------------------------------------------------------
elif page == "Settings":
    st.markdown('<div class="vh-title">Settings</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="vh-subtitle">Configure the analysis engine, model, and API credentials.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="vh-card">', unsafe_allow_html=True)
    st.markdown("#### Analysis Engine")

    provider_list = list(PROVIDERS.keys())
    current_idx = provider_list.index(st.session_state["provider"])
    chosen_provider = st.selectbox("Provider", provider_list, index=current_idx)

    model_list = PROVIDERS[chosen_provider]["models"]
    current_model_idx = model_list.index(st.session_state["model"]) if st.session_state["model"] in model_list else 0
    chosen_model = st.selectbox("Model", model_list, index=current_model_idx)

    st.session_state["provider"] = chosen_provider
    st.session_state["model"] = chosen_model

    chosen_env_key = PROVIDERS[chosen_provider]["env_key"]
    secret_val = get_secret_or_env(chosen_env_key)

    if secret_val:
        st.caption(f"API key loaded from secrets ({chosen_env_key}).")
    else:
        key_input = st.text_input(
            f"{chosen_env_key}",
            type="password",
            value=st.session_state.get("custom_api_key", ""),
            placeholder="Paste key or add to secrets",
        )
        if st.button("Save Settings"):
            st.session_state["custom_api_key"] = key_input.strip()
            st.success("Settings saved.")
        if not key_input.strip():
            st.caption("Rule-based fallback active until key is added.")

    st.markdown("</div>", unsafe_allow_html=True)
