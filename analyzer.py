import numpy as np
import pandas as pd
from typing import List, Dict, Any


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    The function expects each log dict to contain at least the keys
    ``duration_ms`` (numeric) and ``status_code`` (numeric HTTP status).
    It returns aggregated metrics such as total requests, the 95th
    percentile latency, error rate, and a simple health status.

    Robustness improvements:
    * Validates that required fields are present.
    * Coerces ``duration_ms`` to numeric and drops rows with invalid
      values instead of propagating ``NaN`` to ``np.percentile``.
    * Safely converts ``status_code`` to an integer, treating non‑numeric
      values as ``0`` (non‑error).
    * Returns a zero‑filled result when no usable data remains after
      cleaning, avoiding division‑by‑zero errors.
    """
    # Early return for completely empty payloads
    if not log_data:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    df = pd.DataFrame(log_data)

    # Verify required columns exist
    required_columns = ["duration_ms", "status_code"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")

    # Ensure duration is numeric; drop rows where it cannot be parsed
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    df = df.dropna(subset=["duration_ms"])

    # If all rows were invalid, return a zero‑filled result
    if df.empty:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Valid Data",
        }

    # Convert status_code to integer, treating non‑numeric as 0 (non‑error)
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce").fillna(0).astype(int)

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
