import numpy as np
import pandas as pd
from typing import List, Dict, Any


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    Each log entry is expected to contain at least the following keys:
    - ``duration_ms``: numeric latency in milliseconds
    - ``status_code``: HTTP status code (int)

    The function returns a dictionary with aggregated metrics such as total
    requests, 95th‑percentile latency, error rate, and a health status.

    Robustness improvements:
    * Validates that required columns are present; raises a clear ``ValueError``
      if they are missing.
    * Converts ``duration_ms`` to numeric, coercing invalid values to ``NaN``
      and dropping them from the percentile calculation.
    * Handles empty DataFrames after cleaning gracefully.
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
    required_cols = {"duration_ms", "status_code"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required field(s): {', '.join(sorted(missing))}")

    # Convert duration to numeric, coerce errors to NaN and drop them for percentile calc
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    valid_durations = df["duration_ms"].dropna().values
    if valid_durations.size == 0:
        p95_latency = 0.0
    else:
        p95_latency = np.percentile(valid_durations, 95)

    # Detect error anomalies (HTTP status codes >= 400)
    errors = df[df["status_code"] >= 400]
    error_rate = (len(errors) / len(df)) * 100 if len(df) > 0 else 0.0

    return {
        "total_requests": int(len(df)),
        "p95_latency_ms": float(round(p95_latency, 2)),
        "error_rate_pct": float(round(error_rate, 2)),
        "anomalies_detected": int(len(errors)),
        "status": "Healthy" if error_rate < 5 else "Warning: High Error Rate",
    }
