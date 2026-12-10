import numpy as np
import pandas as pd
from typing import List, Dict, Any


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    Each log entry is expected to contain at least the following keys:
    - ``duration_ms``: numeric latency of the request in milliseconds.
    - ``status_code``: HTTP status code of the request.

    The function returns a dictionary with aggregated metrics such as total
    request count, 95th‑percentile latency, error rate, and a simple health
    status.

    The implementation now validates input data and gracefully handles
    missing or non‑numeric fields, raising a clear ``ValueError`` when the
    required keys are absent.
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

    # Ensure required keys are present in every record
    required_keys = {"duration_ms", "status_code"}
    for idx, record in enumerate(log_data):
        missing = required_keys - record.keys()
        if missing:
            raise ValueError(
                f"Log record at index {idx} is missing required fields: {', '.join(missing)}"
            )

    # Build DataFrame
    df = pd.DataFrame(log_data)

    # Convert columns to numeric, coercing errors to NaN
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce")

    # Drop rows where duration is NaN because they cannot contribute to latency stats
    valid_durations = df["duration_ms"].dropna()
    if valid_durations.empty:
        p95_latency = 0.0
    else:
        p95_latency = np.percentile(valid_durations.values, 95)

    # Determine error rows (status_code >= 400). NaN status codes are ignored.
    error_mask = df["status_code"] >= 400
    errors = df[error_mask]
    error_rate = (len(errors) / len(df)) * 100 if len(df) > 0 else 0.0

    return {
        "total_requests": int(len(df)),
        "p95_latency_ms": float(round(p95_latency, 2)),
        "error_rate_pct": float(round(error_rate, 2)),
        "anomalies_detected": int(len(errors)),
        "status": "Healthy" if error_rate < 5 else "Warning: High Error Rate",
    }
