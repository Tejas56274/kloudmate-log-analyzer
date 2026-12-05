import numpy as np
import pandas as pd
from typing import Any, Dict, List


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    Each log entry is expected to contain at least the following keys:
    - ``duration_ms``: numeric latency of the request in milliseconds.
    - ``status_code``: HTTP status code of the request.

    The function safely handles missing or non‑numeric values by:
    * Raising a clear ``ValueError`` if required keys are absent.
    * Converting ``duration_ms`` to numeric, coercing invalid values to ``NaN`` and
      discarding those rows from percentile calculation.
    * Converting ``status_code`` to numeric, treating invalid values as ``0``
      (which will not be counted as an error).

    Returns a dictionary with aggregated metrics.
    """
    # Guard against empty input early
    if not log_data:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    # Verify that every record contains the required keys
    required_keys = {"duration_ms", "status_code"}
    for idx, record in enumerate(log_data):
        missing = required_keys - record.keys()
        if missing:
            raise ValueError(
                f"Log entry at index {idx} is missing required fields: {', '.join(missing)}"
            )

    df = pd.DataFrame(log_data)

    # Ensure numeric types; coerce errors to NaN so they can be safely dropped
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce").fillna(0)

    # Drop rows where duration could not be parsed (NaN)
    df = df.dropna(subset=["duration_ms"])

    # If all rows were invalid after cleaning, return a zeroed result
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
