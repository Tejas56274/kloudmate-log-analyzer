import numpy as np
import pandas as pd
from typing import List, Dict, Any


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    The function expects each log dictionary to contain at least the keys
    ``duration_ms`` (numeric) and ``status_code`` (int). It calculates the
    95th‑percentile latency, error rate, and returns a summary dictionary.

    Robustness improvements:
    * Validates that required columns are present; otherwise raises a clear
      ``ValueError``.
    * Drops rows with missing or non‑numeric ``duration_ms`` or ``status_code``
      values to avoid ``NaN`` propagation.
    * Handles the case where all rows are invalid after cleaning, returning a
      neutral result with status ``"No Valid Data"``.
    """
    if not log_data:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    df = pd.DataFrame(log_data)
    required_columns = ["duration_ms", "status_code"]

    # Ensure required columns exist
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required log fields: {', '.join(missing)}")

    # Remove rows with null values in required columns
    df = df.dropna(subset=required_columns)

    # Coerce duration to numeric (handles strings) and drop rows that cannot be converted
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    df = df.dropna(subset=["duration_ms"])

    # Ensure status_code is integer‑like; non‑numeric values become NaN and are dropped
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce")
    df = df.dropna(subset=["status_code"])

    if df.empty:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Valid Data",
        }

    # Calculate P95 latency using NumPy
    durations = df["duration_ms"].values
    p95_latency = np.percentile(durations, 95)

    # Detect error anomalies (HTTP status codes >= 400)
    errors = df[df["status_code"] >= 400]
    error_rate = (len(errors) / len(df)) * 100

    return {
        "total_requests": int(len(df)),
        "p95_latency_ms": float(round(p95_latency, 2)),
        "error_rate_pct": float(round(error_rate, 2)),
        "anomalies_detected": int(len(errors)),
        "status": "Healthy" if error_rate < 5 else "Warning: High Error Rate",
    }
