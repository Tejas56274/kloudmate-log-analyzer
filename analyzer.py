import numpy as np
import pandas as pd
from typing import Any, Dict, List


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    The function expects each log dictionary to contain at least the keys
    ``duration_ms`` (numeric) and ``status_code`` (numeric). It returns a summary
    dictionary with total request count, the 95th‑percentile latency, error rate,
    number of anomalies, and an overall health status.

    Robustness improvements:
    * Validates that required fields are present; raises a clear ``ValueError``
      if they are missing.
    * Coerces ``duration_ms`` and ``status_code`` to numeric types, discarding
      rows with invalid values instead of propagating ``NaN`` to calculations.
    * Handles the edge case where all rows are filtered out after validation.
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

    # Ensure required columns exist
    required_columns = ["duration_ms", "status_code"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required field(s): {', '.join(missing)}")

    # Convert to numeric, coercing errors to NaN
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce")

    # Drop rows where either required field is NaN
    df = df.dropna(subset=required_columns)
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
