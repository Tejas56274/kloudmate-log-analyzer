import numpy as np
import pandas as pd
from typing import List, Dict, Any


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    The function expects each log dictionary to contain at least the
    ``duration_ms`` (numeric latency in milliseconds) and ``status_code``
    (HTTP status code) keys. Entries missing these keys or containing
    non‑numeric values are ignored. If, after cleaning, no valid records
    remain, a default metrics dictionary indicating *No Data* is returned.

    Parameters
    ----------
    log_data: List[Dict[str, Any]]
        Raw log payloads received from the API.

    Returns
    -------
    Dict[str, Any]
        A dictionary with aggregated metrics such as total requests,
        P95 latency, error rate, and a health status.
    """
    # Guard against empty payloads early
    if not log_data:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    # Load into a DataFrame – this will create columns for any keys present
    df = pd.DataFrame(log_data)

    # Verify required columns exist; raise a clear error if they don't
    required_columns = ["duration_ms", "status_code"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required fields in log data: {', '.join(missing)}")

    # Drop rows where required fields are missing (NaN) after conversion
    # Convert to numeric, coercing invalid entries to NaN so they can be removed
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce")
    df = df.dropna(subset=required_columns)

    # If all rows were invalid, return a no‑data response
    if df.empty:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    # Calculate P95 latency using NumPy for performance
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
