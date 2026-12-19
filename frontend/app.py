"""Streamlit frontend for the Customer Churn Prediction & Analytics Platform."""

from datetime import datetime
import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
import pandas as pd
import requests
import streamlit as st

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


@st.cache_resource
def get_http_session() -> requests.Session:
    """Reuse a persistent HTTP session for low-latency backend requests."""
    return requests.Session()


@st.cache_data(ttl=15, show_spinner=False)
def check_backend_health(base_url: str) -> bool:
    """Quickly verify that the FastAPI backend is reachable."""
    try:
        resp = get_http_session().get(f"{base_url}/health", timeout=2)
        return resp.status_code == 200
    except requests.RequestException:
        return False

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📉",
    layout="wide",
)


def init_session_state() -> None:
    """Ensure required keys exist in Streamlit session state."""
    defaults = {
        "access_token": None,
        "username": None,
        "last_analysis": None,
        "downloaded_reports": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def auth_headers() -> dict[str, str]:
    """Build Authorization header from the active JWT token."""
    token = st.session_state.get("access_token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def logout_user() -> None:
    """Clear authentication state and cached analysis results."""
    st.session_state["access_token"] = None
    st.session_state["username"] = None
    st.session_state["last_analysis"] = None
    st.session_state["downloaded_reports"] = {}
    st.cache_data.clear()


def extract_error_detail(response: requests.Response) -> str:
    """Extract a readable error message from a FastAPI error response."""
    try:
        payload = response.json()
        detail = payload.get("detail")
        if isinstance(detail, list) and detail:
            return "; ".join(item.get("msg", str(item)) for item in detail)
        if detail:
            return str(detail)
    except ValueError:
        pass
    return response.text or f"Request failed with status {response.status_code}"


def handle_unauthorized(response: requests.Response) -> bool:
    """Reset session if the backend rejects the JWT token."""
    if response.status_code == 401:
        st.warning("Your session has expired. Please log in again.")
        logout_user()
        st.rerun()
        return True
    return False


@st.cache_data(ttl=300, show_spinner=False)
def fetch_report_csv(report_id: int, token: str) -> Optional[bytes]:
    """Fetch a saved enriched CSV report from the backend."""
    try:
        resp = get_http_session().get(
            f"{BACKEND_URL}/history/{report_id}/download",
            headers={"Authorization": f"Bearer {token}"},
            timeout=20,
        )
        if resp.status_code == 200:
            return resp.content
    except requests.RequestException:
        return None
    return None


@st.cache_data(ttl=30, show_spinner=False)
def fetch_report_history(token: str) -> tuple[int, Any]:
    """Fetch report history metadata from the backend with short caching."""
    resp = get_http_session().get(
        f"{BACKEND_URL}/history",
        headers={"Authorization": f"Bearer {token}"},
        timeout=15,
    )
    try:
        payload = resp.json()
    except ValueError:
        payload = resp.text
    return resp.status_code, payload


def build_sample_csv() -> bytes:
    """Create a small sample customer CSV for quick testing."""
    sample_df = pd.DataFrame(
        [
            {
                "customer_id": "CUST-1001",
                "tenure": 3,
                "monthly_charges": 95.5,
                "contract": "Month-to-month",
                "support_tickets": 4,
                "satisfaction_score": 2,
                "days_since_last_login": 28,
            },
            {
                "customer_id": "CUST-1002",
                "tenure": 24,
                "monthly_charges": 54.0,
                "contract": "One year",
                "support_tickets": 1,
                "satisfaction_score": 4,
                "days_since_last_login": 5,
            },
            {
                "customer_id": "CUST-1003",
                "tenure": 48,
                "monthly_charges": 42.0,
                "contract": "Two year",
                "support_tickets": 0,
                "satisfaction_score": 5,
                "days_since_last_login": 2,
            },
            {
                "customer_id": "CUST-1004",
                "tenure": 10,
                "monthly_charges": 78.2,
                "contract": "Month-to-month",
                "support_tickets": 2,
                "satisfaction_score": 3,
                "days_since_last_login": 15,
            },
            {
                "customer_id": "CUST-1005",
                "tenure": 2,
                "monthly_charges": 110.0,
                "contract": "Month-to-month",
                "support_tickets": 5,
                "satisfaction_score": 1,
                "days_since_last_login": 35,
            },
        ]
    )
    return sample_df.to_csv(index=False).encode("utf-8")


def format_timestamp(iso_ts: str) -> str:
    """Format an ISO timestamp string for display."""
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        return iso_ts


def render_auth_view() -> None:
    """Render Login and Create Account tabs for unauthenticated users."""
    st.title("Customer Churn Prediction & Analytics")
    st.caption(
        "Sign in to score customer CSV datasets, inspect high-risk cohorts, and download historical reports."
    )

    col_left, col_center, col_right = st.columns([1, 2, 1])
    with col_center:
        if check_backend_health(BACKEND_URL):
            st.caption(f"🟢 Backend connected (`{BACKEND_URL}`)")
        else:
            st.error(f"🔴 Cannot reach backend at `{BACKEND_URL}`. Ensure FastAPI is running.")

        login_tab, register_tab = st.tabs(["Login", "Create Account"])

        with login_tab:
            with st.form("login_form"):
                username = st.text_input("Username", placeholder="Enter your username")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                submitted = st.form_submit_button("Log In", use_container_width=True, type="primary")

            if submitted:
                if not username.strip() or not password:
                    st.error("Please enter both username and password.")
                else:
                    try:
                        resp = get_http_session().post(
                            f"{BACKEND_URL}/login",
                            json={"username": username.strip(), "password": password},
                            timeout=15,
                        )
                        if resp.status_code == 200:
                            data = resp.json()
                            st.session_state["access_token"] = data["access_token"]
                            st.session_state["username"] = data["username"]
                            st.success("Logged in successfully.")
                            st.rerun()
                        else:
                            st.error(extract_error_detail(resp))
                    except requests.RequestException as exc:
                        st.error(f"Could not connect to backend API ({BACKEND_URL}): {exc}")

        with register_tab:
            with st.form("register_form"):
                new_username = st.text_input(
                    "Choose Username", placeholder="Minimum 3 characters"
                )
                new_password = st.text_input(
                    "Choose Password", type="password", placeholder="Minimum 4 characters"
                )
                confirm_password = st.text_input(
                    "Confirm Password", type="password", placeholder="Re-enter password"
                )
                reg_submitted = st.form_submit_button(
                    "Create Account", use_container_width=True, type="primary"
                )

            if reg_submitted:
                if len(new_username.strip()) < 3:
                    st.error("Username must be at least 3 characters.")
                elif len(new_password) < 4:
                    st.error("Password must be at least 4 characters.")
                elif new_password != confirm_password:
                    st.error("Passwords do not match.")
                else:
                    try:
                        resp = get_http_session().post(
                            f"{BACKEND_URL}/register",
                            json={"username": new_username.strip(), "password": new_password},
                            timeout=15,
                        )
                        if resp.status_code in (200, 201):
                            st.success(
                                "Account created! Switch to the Login tab to sign in."
                            )
                        else:
                            st.error(extract_error_detail(resp))
                    except requests.RequestException as exc:
                        st.error(f"Could not connect to backend API ({BACKEND_URL}): {exc}")


def render_analysis_results(analysis: dict[str, Any]) -> None:
    """Display KPI cards, risk breakdown, and interactive predictions dataframe."""
    st.subheader(f"Analysis Results: {analysis['filename']}")

    total_customers = analysis["total_customers"]
    high_risk_count = analysis["high_risk_count"]
    avg_prob_pct = analysis["avg_churn_prob"] * 100.0
    high_risk_share = (high_risk_count / total_customers * 100.0) if total_customers else 0.0

    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Total Customers", f"{total_customers:,}")
    kpi2.metric(
        "High-Risk Customers",
        f"{high_risk_count:,}",
        delta=f"{high_risk_share:.1f}% of cohort",
        delta_color="inverse",
    )
    kpi3.metric("Avg Churn Probability", f"{avg_prob_pct:.1f}%")

    # Risk breakdown summary chart + direct report download
    chart_col, action_col = st.columns([2, 1])
    with chart_col:
        risk_counts = pd.DataFrame(
            {
                "Risk Level": ["High", "Medium", "Low"],
                "Customers": [
                    analysis.get("high_risk_count", 0),
                    analysis.get("medium_risk_count", 0),
                    analysis.get("low_risk_count", 0),
                ],
            }
        ).set_index("Risk Level")
        st.bar_chart(risk_counts, height=220)

    with action_col:
        st.markdown("#### Export Enriched Report")
        st.write(
            f"Saved at `{format_timestamp(analysis['created_at'])}` with `churn_probability` and `risk_level` columns."
        )
        report_id = analysis["report_id"]
        preview_rows = analysis.get("preview", [])
        cached_csv = st.session_state["downloaded_reports"].get(report_id)

        if cached_csv is None and preview_rows and total_customers <= len(preview_rows):
            cached_csv = pd.DataFrame(preview_rows).to_csv(index=False).encode("utf-8")
            st.session_state["downloaded_reports"][report_id] = cached_csv

        if cached_csv is not None:
            st.download_button(
                label="Download Enriched CSV",
                data=cached_csv,
                file_name=f"churn_report_{analysis['filename']}",
                mime="text/csv",
                use_container_width=True,
                type="primary",
            )
        elif st.button("Prepare Full CSV Download", use_container_width=True, type="primary"):
            csv_bytes = fetch_report_csv(report_id, st.session_state["access_token"])
            if csv_bytes is not None:
                st.session_state["downloaded_reports"][report_id] = csv_bytes
                st.rerun()
            else:
                st.error("Could not fetch CSV from backend.")

    preview_records = analysis.get("preview", [])
    if not preview_records:
        st.info("No customer rows returned in preview.")
        return

    df_preview = pd.DataFrame(preview_records)

    st.markdown("#### Customer Predictions")
    filter_col, sort_col = st.columns([2, 1])
    with filter_col:
        selected_risks = st.multiselect(
            "Filter by Risk Level",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"],
        )
    with sort_col:
        sort_desc = st.checkbox("Sort highest churn risk first", value=True)

    filtered_df = df_preview[df_preview["risk_level"].isin(selected_risks)] if selected_risks else df_preview.iloc[0:0]
    if sort_desc and "churn_probability" in filtered_df.columns:
        filtered_df = filtered_df.sort_values(by="churn_probability", ascending=False)

    if total_customers > len(df_preview):
        st.caption(
            f"Showing preview of first {len(df_preview):,} rows out of {total_customers:,}. Download the CSV for all rows."
        )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "churn_probability": st.column_config.ProgressColumn(
                "Churn Probability",
                help="Predicted probability of customer churn (0 to 1)",
                format="%.2f",
                min_value=0.0,
                max_value=1.0,
            ),
            "risk_level": st.column_config.TextColumn("Risk Level"),
        },
    )


def render_upload_page() -> None:
    """Render the Upload & Analyze workflow."""
    st.title("Upload & Analyze Customer Data")
    st.write(
        "Upload a customer `.csv` file to score churn probability (`0–1`) and assign risk tiers (`High`, `Medium`, `Low`)."
    )

    with st.expander("Need test data? Download a sample customer CSV"):
        st.download_button(
            label="Download sample_customers.csv",
            data=build_sample_csv(),
            file_name="sample_customers.csv",
            mime="text/csv",
        )

    uploaded_file = st.file_uploader("Choose a customer CSV file", type=["csv"])

    if uploaded_file is not None:
        st.caption(f"Selected file: `{uploaded_file.name}` ({uploaded_file.size:,} bytes)")

    run_clicked = st.button(
        "Run Churn Analysis",
        type="primary",
        disabled=uploaded_file is None,
    )

    if run_clicked and uploaded_file is not None:
        with st.spinner("Scoring customer churn risk..."):
            try:
                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        "text/csv",
                    )
                }
                resp = get_http_session().post(
                    f"{BACKEND_URL}/upload",
                    headers=auth_headers(),
                    files=files,
                    timeout=60,
                )
                if handle_unauthorized(resp):
                    return
                if resp.status_code == 200:
                    st.session_state["last_analysis"] = resp.json()
                    st.cache_data.clear()
                    st.success("Churn analysis complete and report saved to your history!")
                else:
                    st.error(extract_error_detail(resp))
            except requests.RequestException as exc:
                st.error(f"Failed to reach backend API: {exc}")

    if st.session_state.get("last_analysis"):
        st.divider()
        render_analysis_results(st.session_state["last_analysis"])


def render_history_page() -> None:
    """Render the My History & Reports page with on-demand CSV downloads."""
    st.title("My History & Reports")
    st.write("Review your previous churn scoring runs and download enriched CSV reports.")

    token = st.session_state["access_token"]
    try:
        status_code, payload = fetch_report_history(token)
        if status_code == 401:
            st.warning("Your session has expired. Please log in again.")
            logout_user()
            st.rerun()
            return
        if status_code != 200:
            st.error(str(payload.get("detail") if isinstance(payload, dict) else payload))
            return
        reports = payload
    except requests.RequestException as exc:
        st.error(f"Failed to fetch report history: {exc}")
        return

    if not reports:
        st.info("No reports yet. Head over to **Upload & Analyze** to run your first churn analysis.")
        return

    # Header row
    h1, h2, h3, h4, h5, h6 = st.columns([2.4, 2.0, 1.2, 1.2, 1.2, 1.4])
    h1.markdown("**Filename**")
    h2.markdown("**Created (UTC)**")
    h3.markdown("**Customers**")
    h4.markdown("**High Risk**")
    h5.markdown("**Avg Risk %**")
    h6.markdown("**Report**")
    st.divider()

    for report in reports:
        report_id = report["id"]
        c1, c2, c3, c4, c5, c6 = st.columns([2.4, 2.0, 1.2, 1.2, 1.2, 1.4])
        c1.write(report["filename"])
        c2.write(format_timestamp(report["created_at"]))
        c3.write(f"{report['total_customers']:,}")
        c4.write(f"{report['high_risk_count']:,}")
        c5.write(f"{report['avg_churn_prob'] * 100:.1f}%")

        cached_csv = st.session_state["downloaded_reports"].get(report_id)
        if cached_csv is not None:
            c6.download_button(
                label="Download",
                data=cached_csv,
                file_name=f"churn_report_{report['filename']}",
                mime="text/csv",
                key=f"download_report_{report_id}",
                use_container_width=True,
            )
        elif c6.button("Prepare CSV", key=f"prepare_report_{report_id}", use_container_width=True):
            csv_bytes = fetch_report_csv(report_id, token)
            if csv_bytes is not None:
                st.session_state["downloaded_reports"][report_id] = csv_bytes
                st.rerun()
            else:
                c6.caption("Unavailable")


def render_authenticated_view() -> None:
    """Render sidebar navigation and active workspace page."""
    with st.sidebar:
        st.markdown("### Customer Churn Platform")
        st.success(f"Signed in as **{st.session_state['username']}**")
        if check_backend_health(BACKEND_URL):
            st.caption(f"🟢 Backend connected (`{BACKEND_URL}`)")
        else:
            st.error(f"🔴 Backend unreachable (`{BACKEND_URL}`)")

        page = st.radio(
            "Navigation",
            options=["Upload & Analyze", "My History & Reports"],
            index=0,
        )

        st.divider()
        if st.button("Logout", use_container_width=True):
            logout_user()
            st.rerun()

    if page == "Upload & Analyze":
        render_upload_page()
    else:
        render_history_page()


def main() -> None:
    init_session_state()
    if st.session_state.get("access_token"):
        render_authenticated_view()
    else:
        render_auth_view()


if __name__ == "__main__":
    main()
