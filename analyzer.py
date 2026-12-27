import numpy as np
import pandas as pd
from typing import List, Dict, Any


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    The function expects each log entry to contain at least the following keys:
    - ``duration_ms``: numeric latency in milliseconds
    - ``status_code``: HTTP status code (integer)

    It gracefully handles missing or non‑numeric values by ignoring those records
    rather than raising an exception. If no valid records remain, a default
    "No Data" result is returned.
    """

    # Return early for empty input
    if not log_data:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    # Load data into a DataFrame; missing columns will be added as NaN
    df = pd.DataFrame(log_data)

    # Ensure required columns exist and coerce to numeric, turning invalid values into NaN
    df["duration_ms"] = pd.to_numeric(df.get("duration_ms"), errors="coerce")
    df["status_code"] = pd.to_numeric(df.get("status_code"), errors="coerce")

    # Keep only rows where both fields are present and valid
    df_clean = df.dropna(subset=["duration_ms", "status_code"])

    # If no valid rows remain, report no data
    if df_clean.empty:
        return {
            "total_requests": int(len(df)),
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Valid Data",
        }

    # Calculate P95 latency using NumPy
    durations = df_clean["duration_ms"].values
    p95_latency = np.percentile(durations, 95)

    # Detect error anomalies (HTTP status codes >= 400)
    errors = df_clean[df_clean["status_code"] >= 400]
    error_rate = (len(errors) / len(df_clean)) * 100

    return {
        "total_requests": int(len(df)),  # original count, including malformed rows
        "p95_latency_ms": float(round(p95_latency, 2)),
        "error_rate_pct": float(round(error_rate, 2)),
        "anomalies_detected": int(len(errors)),
        "status": "Healthy" if error_rate < 5 else "Warning: High Error Rate",
    }
