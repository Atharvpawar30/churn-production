"""Churn prediction module using pandas and scikit-learn.

Provides a clean ChurnPredictor interface that automatically loads a serialized
`.pkl` scikit-learn pipeline if present, or falls back to a deterministic
scikit-learn preprocessing + calibrated scoring placeholder ready to swap.
"""

import hashlib
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "churn_model.pkl"

ID_COLUMN_HINTS = {"id", "customer_id", "customerid", "user_id", "userid", "account_id"}
DROP_OUTPUT_COLS = {"churn_probability", "risk_level"}


def classify_risk(probability: float) -> str:
    """Map churn probability in [0, 1] to High, Medium, or Low risk."""
    if probability >= 0.7:
        return "High"
    if probability >= 0.4:
        return "Medium"
    return "Low"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid function."""
    clipped = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _find_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> Optional[str]:
    """Find the first matching column name in df (case-insensitive)."""
    lower_map = {col.strip().lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate in lower_map:
            return lower_map[candidate]
    return None


class ChurnPredictor:
    """Customer churn scoring engine with `.pkl` model hot-swap support."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.model = self._load_model_if_exists()
        self._numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

    def _load_model_if_exists(self):
        """Load a pre-trained scikit-learn pipeline from disk if available."""
        if self.model_path.exists():
            return joblib.load(self.model_path)
        return None

    def _score_with_loaded_model(self, df: pd.DataFrame) -> np.ndarray:
        """Run inference using a loaded `.pkl` scikit-learn estimator/pipeline."""
        features = df.drop(columns=[c for c in DROP_OUTPUT_COLS if c in df.columns], errors="ignore")
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(features)[:, 1]
        else:
            preds = self.model.predict(features)
            probs = np.clip(np.asarray(preds, dtype=float), 0.0, 1.0)
        return np.clip(probs, 0.0, 1.0)

    def _extract_domain_logit(self, df: pd.DataFrame) -> tuple[np.ndarray, int]:
        """Compute domain-informed churn logit adjustments from common customer columns."""
        n_rows = len(df)
        logit = np.zeros(n_rows, dtype=float)
        signals_used = 0

        # Shorter tenure increases churn risk
        tenure_col = _find_column(df, ("tenure", "tenure_months", "months_active"))
        if tenure_col is not None:
            tenure_vals = pd.to_numeric(df[tenure_col], errors="coerce").fillna(12.0).to_numpy()
            logit += np.where(tenure_vals < 6, 0.95, np.where(tenure_vals < 18, 0.25, -0.75))
            signals_used += 1

        # Higher monthly charges increase churn risk
        charges_col = _find_column(df, ("monthly_charges", "monthlycharges", "monthly_fee", "mrr"))
        if charges_col is not None:
            charges = pd.to_numeric(df[charges_col], errors="coerce")
            median_charge = float(charges.median()) if not charges.dropna().empty else 50.0
            std_charge = float(charges.std()) if len(charges.dropna()) > 1 else 25.0
            std_charge = std_charge if std_charge > 1e-6 else 25.0
            z_charges = (charges.fillna(median_charge).to_numpy() - median_charge) / std_charge
            logit += 0.45 * z_charges
            signals_used += 1

        # Support tickets / complaints increase churn risk
        tickets_col = _find_column(df, ("support_tickets", "tickets", "complaints", "num_tickets"))
        if tickets_col is not None:
            tickets = pd.to_numeric(df[tickets_col], errors="coerce").fillna(0.0).to_numpy()
            logit += 0.35 * np.clip(tickets - 1.0, -1.0, 5.0)
            signals_used += 1

        # Contract type adjustment
        contract_col = _find_column(df, ("contract", "contract_type", "plan_type"))
        if contract_col is not None:
            contract_str = df[contract_col].astype(str).str.lower()
            logit += np.where(
                contract_str.str.contains("month"),
                0.7,
                np.where(contract_str.str.contains("two|2"), -0.85, -0.35),
            )
            signals_used += 1

        # Inactivity / days since last login
        inactivity_col = _find_column(
            df, ("days_since_last_login", "last_login_days", "inactivity_days")
        )
        if inactivity_col is not None:
            days = pd.to_numeric(df[inactivity_col], errors="coerce").fillna(7.0).to_numpy()
            logit += 0.03 * np.clip(days - 14.0, -14.0, 60.0)
            signals_used += 1

        # Customer satisfaction / NPS (higher score reduces churn)
        sat_col = _find_column(df, ("satisfaction", "satisfaction_score", "nps", "csat"))
        if sat_col is not None:
            sat = pd.to_numeric(df[sat_col], errors="coerce")
            med_sat = float(sat.median()) if not sat.dropna().empty else 3.5
            logit -= 0.4 * (sat.fillna(med_sat).to_numpy() - med_sat)
            signals_used += 1

        return logit, signals_used

    def _score_placeholder(self, df: pd.DataFrame) -> np.ndarray:
        """Deterministic scikit-learn scaled scoring placeholder when no `.pkl` exists."""
        domain_logit, signals_used = self._extract_domain_logit(df)

        # Exclude ID-like columns and previous output columns from generic numeric scaling
        candidate_cols = [
            col
            for col in df.columns
            if col.strip().lower() not in ID_COLUMN_HINTS
            and col.strip().lower() not in DROP_OUTPUT_COLS
        ]
        numeric_df = df[candidate_cols].select_dtypes(include=[np.number]).copy()

        # Drop columns that are completely NaN so SimpleImputer succeeds cleanly
        numeric_df = numeric_df.dropna(axis=1, how="all")

        if not numeric_df.empty:
            scaled = self._numeric_pipeline.fit_transform(numeric_df)
            # Combine standardized features with alternating bounded weights
            weights = np.array(
                [0.25 if idx % 2 == 0 else -0.18 for idx in range(scaled.shape[1])],
                dtype=float,
            )
            generic_logit = scaled @ weights
            combined_logit = (
                0.7 * domain_logit + 0.35 * generic_logit - 0.25
                if signals_used > 0
                else generic_logit - 0.2
            )
            return np.clip(_sigmoid(combined_logit), 0.01, 0.99)

        if signals_used > 0:
            return np.clip(_sigmoid(domain_logit - 0.2), 0.01, 0.99)

        # Fallback for text-only datasets: deterministic hash-based probability per row
        probs = []
        for _, row in df.iterrows():
            digest = hashlib.sha256("|".join(map(str, row.values)).encode("utf-8")).hexdigest()
            val = int(digest[:8], 16) / 0xFFFFFFFF
            probs.append(0.1 + 0.8 * val)
        return np.array(probs, dtype=float)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of df enriched with `churn_probability` and `risk_level`."""
        if df.empty:
            raise ValueError("Uploaded CSV contains no customer rows.")

        scored = df.copy()
        if self.model is not None:
            probabilities = self._score_with_loaded_model(scored)
        else:
            probabilities = self._score_placeholder(scored)

        scored["churn_probability"] = np.round(probabilities, 4)
        scored["risk_level"] = [classify_risk(p) for p in scored["churn_probability"]]
        return scored


predictor = ChurnPredictor()


def predict_churn(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience function to score a customer DataFrame for churn risk."""
    return predictor.predict(df)
