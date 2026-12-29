import numpy as np
import pandas as pd
from typing import List, Dict, Any


def _validate_log_data(log_data: List[Dict[str, Any]]) -> pd.DataFrame:
    """Validate and preprocess raw log data.

    Ensures required columns exist and contain numeric values. Missing or
    non‑numeric entries are coerced to ``NaN`` and subsequently dropped from the
    calculations. Raises a ``ValueError`` with a clear message if the input is
    malformed beyond recovery.
    """
    required_columns = {"duration_ms", "status_code"}
    # Verify that each record is a mapping and contains the required keys
    for idx, record in enumerate(log_data):
        if not isinstance(record, dict):
            raise ValueError(f"Log entry at index {idx} is not a dictionary.")
        missing = required_columns - record.keys()
        if missing:
            raise ValueError(
                f"Log entry at index {idx} is missing required fields: {', '.join(missing)}"
            )

    df = pd.DataFrame(log_data)

    # Coerce columns to numeric, forcing errors to NaN
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce")

    # Drop rows where either required field could not be parsed
    df = df.dropna(subset=["duration_ms", "status_code"]).reset_index(drop=True)
    return df


def analyze_serverless_logs(log_data: list) -> dict:
    """Analyze a list of serverless log entries.

    Returns a dictionary containing total request count, the 95th percentile
    latency, error rate, number of anomalies, and an overall health status.
    The function is defensive against empty input and malformed records.
    """
    if not log_data:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    df = _validate_log_data(log_data)

    if df.empty:
        # All rows were invalid after validation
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
