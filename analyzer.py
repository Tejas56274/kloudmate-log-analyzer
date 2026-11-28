import numpy as np
import pandas as pd
from typing import List, Dict, Any


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    The function expects each log entry to contain at least the following keys:
    - ``duration_ms``: numeric latency of the request in milliseconds.
    - ``status_code``: HTTP status code of the request.

    It returns a dictionary with aggregated metrics such as total request count,
    the 95th‑percentile latency, error rate, and a simple health status.

    The implementation now validates input data and gracefully handles missing or
    non‑numeric fields, avoiding ``NaN`` propagation and unexpected exceptions.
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

    # Ensure required columns are present in the incoming data
    required_keys = {"duration_ms", "status_code"}
    missing_keys = required_keys - set(log_data[0].keys())
    if missing_keys:
        raise ValueError(
            f"Each log entry must contain the fields {required_keys}. Missing: {missing_keys}"
        )

    # Load into a DataFrame
    df = pd.DataFrame(log_data)

    # Drop rows with missing or non‑numeric duration values
    df = df[pd.to_numeric(df["duration_ms"], errors="coerce").notnull()]
    df["duration_ms"] = df["duration_ms"].astype(float)

    # Drop rows with missing or non‑numeric status codes
    df = df[pd.to_numeric(df["status_code"], errors="coerce").notnull()]
    df["status_code"] = df["status_code"].astype(int)

    # If all rows were filtered out, return a zeroed result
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
