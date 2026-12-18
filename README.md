# VerifyHire

VerifyHire is a job advertisement verification platform designed for online job seekers in Pakistan. It screens job posts submitted as text, URLs, or screenshots, cross-checks them against official cybercrime advisories using a local Retrieval-Augmented Generation (RAG) index, and produces a 0-100 risk score with actionable guidance.

## Key Features

- **Job Advertisement Scanner:** Analyze pasted text, job links, or uploaded screenshots for common employment fraud indicators.
- **Advisory-Grounded RAG Engine:** Retrieves relevant rules from NTISB Advisory No. 66, Pakistan National CERT warnings, FTC indicators, and NCCIA reporting guidance using TF-IDF cosine similarity.
- **Company Verification:** Check employer names, email addresses, and website domains against a local verified directory and flag personal email domains.
- **Community Reporting:** Submit suspicious advertisements with platform details and evidence notes for moderation.
- **Records and Admin Panel:** Browse historical scans in SQLite, update report statuses, and add verified employers.
- **Automatic Fallback:** Runs a deterministic rule-based scoring engine whenever an API key is not supplied.

## Tech Stack

- **Interface:** Streamlit (custom light theme)
- **LLM APIs:** Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`) and Gemini (`gemini-3.5-flash-lite`, `gemini-3.8-flash`) via OpenAI-compatible endpoints
- **RAG Retrieval:** scikit-learn (`TfidfVectorizer` and cosine similarity)
- **Storage:** SQLite (`verifyhire.db`)

## Deployment on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, `.gitignore`, and `README.md` to a GitHub repository.
2. Open [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, choose your repository and branch, and set **Main file path** to `app.py`.
4. Open **Settings > Secrets** and add your free-tier API keys:

```toml
GROQ_API_KEY = "your_groq_key_here"
GEMINI_API_KEY = "your_gemini_key_here"
