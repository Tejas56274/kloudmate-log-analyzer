import numpy as np
import pandas as pd
from typing import List, Dict, Any


def _validate_log_data(log_data: List[Dict[str, Any]]) -> pd.DataFrame:
    """Validate raw log payload and return a DataFrame.

    The function ensures that the required keys ``duration_ms`` and ``status_code``
    are present in every record and that ``duration_ms`` can be interpreted as a
    numeric value. Records missing these fields or containing non‑numeric
    ``duration_ms`` values are filtered out. If *all* records are invalid, a
    ``ValueError`` is raised so the caller can return a clear error response.
    """
    if not isinstance(log_data, list):
        raise ValueError("Payload must be a list of log records.")

    df = pd.DataFrame(log_data)
    required_columns = {"duration_ms", "status_code"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"Each log record must contain the fields: {', '.join(sorted(missing))}."
        )

    # Coerce duration to numeric, invalid entries become NaN and are dropped
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    df = df.dropna(subset=["duration_ms", "status_code"])
    if df.empty:
        raise ValueError("No valid log records found after validation.")
    return df


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    Returns a dictionary containing:
    * total_requests – number of processed records
    * p95_latency_ms – 95th percentile latency (ms)
    * error_rate_pct – percentage of requests with HTTP status >= 400
    * anomalies_detected – count of error responses
    * status – health indicator based on error rate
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
