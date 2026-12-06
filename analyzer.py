import numpy as np
import pandas as pd
from typing import List, Dict, Any


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    The function expects each log dictionary to contain at least the
    ``duration_ms`` (numeric) and ``status_code`` (numeric) keys. It returns a
    summary dictionary with total request count, the 95th‑percentile latency,
    error rate, number of anomalies, and an overall health status.

    Robustness improvements:
    * Validates that the required fields are present.
    * Coerces ``duration_ms`` and ``status_code`` to numeric values, dropping
      rows with invalid data instead of propagating ``NaN`` values to the
      percentile calculation.
    * Provides a clear ``ValueError`` when required columns are missing.
    """
    # Guard against incorrect input types
    if not isinstance(log_data, list):
        raise ValueError("log_data must be a list of dictionaries.")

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

    # Convert to numeric, coercing errors to NaN, then drop rows with invalid duration
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    df = df.dropna(subset=["duration_ms"])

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

    # Ensure status_code is numeric for comparison
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce")
    errors = df[df["status_code"] >= 400]
    error_rate = (len(errors) / len(df)) * 100

    return {
        "total_requests": int(len(df)),
        "p95_latency_ms": float(round(p95_latency, 2)),
        "error_rate_pct": float(round(error_rate, 2)),
        "anomalies_detected": int(len(errors)),
        "status": "Healthy" if error_rate < 5 else "Warning: High Error Rate",
    }
