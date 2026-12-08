import numpy as np
import pandas as pd
from typing import List, Dict, Any


def _validate_log_data(log_data: List[Dict[str, Any]]) -> pd.DataFrame:
    """Validate raw log entries and return a DataFrame.

    The function ensures that the required keys ``duration_ms`` and ``status_code``
    are present in every record and that ``duration_ms`` can be interpreted as a
    numeric value. Records missing these fields or containing non‑numeric
    durations are ignored, and a ``ValueError`` is raised if *all* records are
    invalid.
    """
    if not isinstance(log_data, list):
        raise ValueError("log_data must be a list of dictionaries.")

    # Create DataFrame; missing columns will be added with NaN values.
    df = pd.DataFrame(log_data)

    required_columns = {"duration_ms", "status_code"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required field(s): {', '.join(sorted(missing))}")

    # Coerce duration to numeric, invalid parsing becomes NaN.
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    # Drop rows where duration is NaN or status_code is not an integer.
    df = df.dropna(subset=["duration_ms", "status_code"])
    if df.empty:
        raise ValueError("No valid log records after validation.")

    # Ensure status_code is integer for comparison.
    df["status_code"] = df["status_code"].astype(int)
    return df


def analyze_serverless_logs(log_data: list) -> dict:
    """Analyze a list of serverless log records.

    Returns a dictionary containing total request count, the 95th percentile
    latency, error rate, number of anomalies, and an overall health status.
    """
    if not log_data:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    # Validate and prepare DataFrame.
    df = _validate_log_data(log_data)

    # Calculate P95 latency using NumPy.
    durations = df["duration_ms"].values
    p95_latency = np.percentile(durations, 95)

    # Detect error anomalies (HTTP status codes >= 400).
    errors = df[df["status_code"] >= 400]
    error_rate = (len(errors) / len(df)) * 100

    return {
        "total_requests": int(len(df)),
        "p95_latency_ms": float(round(p95_latency, 2)),
        "error_rate_pct": float(round(error_rate, 2)),
        "anomalies_detected": int(len(errors)),
        "status": "Healthy" if error_rate < 5 else "Warning: High Error Rate",
    }
