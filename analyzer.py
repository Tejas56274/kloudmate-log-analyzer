import numpy as np
import pandas as pd
from typing import List, Dict, Any


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    The function calculates total request count, the 95th percentile latency,
    error rate, and a simple health status. It gracefully handles missing or
    malformed ``duration_ms`` and ``status_code`` fields by coercing them to
    numeric values and ignoring rows that lack a valid duration for the
    percentile calculation.

    Parameters
    ----------
    log_data: List[Dict[str, Any]]
        A list where each item represents a log record containing at least
        ``duration_ms`` (latency in milliseconds) and ``status_code`` (HTTP
        status code).

    Returns
    -------
    Dict[str, Any]
        A dictionary with aggregated metrics.
    """
    if not log_data:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    # Create DataFrame from the raw payload
    df = pd.DataFrame(log_data)

    # Ensure required columns exist; missing columns are treated as empty
    if "duration_ms" not in df.columns:
        df["duration_ms"] = pd.Series(dtype=float)
    if "status_code" not in df.columns:
        df["status_code"] = pd.Series(dtype=int)

    # Convert duration to numeric, coercing invalid entries to NaN
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    # Convert status_code to numeric, coercing invalid entries to NaN then to 0
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce").fillna(0).astype(int)

    total_requests = int(len(df))

    # Calculate P95 latency, ignoring rows without a valid duration
    valid_durations = df["duration_ms"].dropna().values
    if valid_durations.size == 0:
        p95_latency = 0.0
    else:
        p95_latency = float(round(np.percentile(valid_durations, 95), 2))

    # Detect error anomalies (HTTP status codes >= 400)
    errors = df[df["status_code"] >= 400]
    error_rate = (len(errors) / total_requests) * 100 if total_requests else 0.0
    error_rate = float(round(error_rate, 2))

    return {
        "total_requests": total_requests,
        "p95_latency_ms": p95_latency,
        "error_rate_pct": error_rate,
        "anomalies_detected": int(len(errors)),
        "status": "Healthy" if error_rate < 5 else "Warning: High Error Rate",
    }
