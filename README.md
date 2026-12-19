# Customer Churn Prediction & Analytics Platform

A full-stack Python & Machine Learning web application where users can register, log in, upload customer CSV datasets, generate churn risk predictions and KPIs, and view or download their historical reports.

## Features

- **User Authentication:** Account registration and login backed by `bcrypt` password hashing and JWT bearer tokens.
- **CSV Churn Scoring:** Upload any customer `.csv` file to score `churn_probability` (`0–1`) and assign `risk_level` (`High` ≥ 0.7, `Medium` ≥ 0.4, `Low` < 0.4) using `pandas` and `scikit-learn` (ready to hot-swap with a trained `churn_model.pkl`).
- **Interactive Analytics:** View Total Customers, High-Risk Customers, Average Churn Probability, risk distribution chart, and filterable predictions table in Streamlit, with a live backend connection status indicator.
- **Fast, Pooled Architecture:** Uses a FastAPI startup hook, SQLAlchemy connection pooling, JWT `uid` claims, persistent HTTP sessions, cached history/bucket checks, and on-demand CSV downloads to keep response times low.
- **Cloud Persistence (Supabase):** Stores user accounts and report metadata in **Supabase PostgreSQL** and enriched CSV reports in **Supabase Storage** (with SQLite fallback if `DATABASE_URL` is unset).
- **Report History & Downloads:** Review past uploads ordered by most recent and download any enriched CSV report with one click.

## Tech Stack

- **Backend:** FastAPI, Uvicorn, SQLAlchemy, PostgreSQL (`psycopg2-binary`), `passlib[bcrypt]`, `python-jose[cryptography]`, `pandas`, `scikit-learn`
- **Frontend:** Streamlit, `requests`
- **Storage & Database:** Supabase PostgreSQL + Supabase Storage REST API

## Project Structure

```text
├── backend/
│   ├── auth.py          # Password hashing, JWT creation/verification, get_current_user
│   ├── database.py      # PostgreSQL (Supabase) / SQLite engine and get_db dependency
│   ├── main.py          # FastAPI app, CORS, auth, upload, history, and download routes
│   ├── ml_model.py      # ChurnPredictor (scikit-learn pipeline / .pkl hot-swap support)
│   ├── models.py        # SQLAlchemy User and ReportHistory models
│   └── storage.py       # Supabase Storage REST client for CSV reports
├── frontend/
│   └── app.py           # Streamlit UI (Login/Register, Upload & Analyze, My History & Reports)
├── .env.example         # Environment variable template
├── .gitignore           # Excludes .env, *.db, __pycache__/, and virtual environments
├── requirements.txt     # Python dependencies
├── telco_churn.csv      # Sample telco customer dataset
└── netflix_customer_churn.csv  # Sample subscription dataset
```

## Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Atharvpawar30/churn-production.git
cd churn-production
```

### 2. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your Supabase credentials:
```powershell
Copy-Item .env.example .env
```

```env
DATABASE_URL=postgresql://postgres.<project-ref>:<db-password>@aws-0-<region>.pooler.supabase.com:5432/postgres
SUPABASE_URL=https://<project-ref>.supabase.co
SUPABASE_KEY=<your-supabase-service-role-key>
SUPABASE_BUCKET=churn-reports
JWT_SECRET_KEY=<your-random-jwt-secret>
# Optional: override backend API URL for Streamlit (defaults to http://127.0.0.1:8000)
BACKEND_URL=http://127.0.0.1:8000
```

> **Tip:** On Windows, use the **Session pooler** URI from Supabase (**Connect → Direct → Session pooler**) for IPv4 compatibility.

## Running the Application

Start the FastAPI backend and Streamlit frontend in two separate terminals:

**Terminal 1 — FastAPI Backend:**
```powershell
cd backend
python -m uvicorn main:app --reload
```
- API base URL: `http://127.0.0.1:8000`
- Swagger API Docs: `http://127.0.0.1:8000/docs`

**Terminal 2 — Streamlit Frontend:**
```powershell
cd frontend
python -m streamlit run app.py
```
- Web UI: `http://localhost:8501`

## API Endpoints

| Method | Endpoint | Auth | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | No | Health check |
| `POST` | `/register` | No | Register a new user |
| `POST` | `/login` | No | Authenticate and receive a JWT `access_token` |
| `POST` | `/upload` | Bearer | Score an uploaded CSV, save to Supabase Storage, and log metadata |
| `GET` | `/history` | Bearer | List past reports for the logged-in user (newest first) |
| `GET` | `/history/{report_id}/download` | Bearer | Download a user-owned enriched CSV report from Supabase Storage |

## Using a Custom Trained Model

Place a serialized scikit-learn pipeline at `backend/churn_model.pkl` (supporting `predict_proba` or `predict`). `ChurnPredictor` in `backend/ml_model.py` will automatically load and use it on startup.
