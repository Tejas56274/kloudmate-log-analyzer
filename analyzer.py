import numpy as np
import pandas as pd
from typing import List, Dict, Any


def _validate_log_data(log_data: List[Dict[str, Any]]) -> None:
    """Validate that each log entry contains the required keys.

    The analyzer expects ``duration_ms`` (numeric) and ``status_code`` (int).
    If any entry is missing these keys, a ``ValueError`` with a clear message
    is raised. This prevents obscure ``KeyError`` or ``NaN`` propagation
    during calculations.
    """
    required_keys = {"duration_ms", "status_code"}
    for idx, entry in enumerate(log_data):
        missing = required_keys - entry.keys()
        if missing:
            raise ValueError(
                f"Log entry at index {idx} is missing required fields: {', '.join(missing)}"
            )


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log records.

    Returns a dictionary with total request count, 95th‑percentile latency,
    error rate, number of anomalies, and an overall status string.
    The function is defensive: it validates input, gracefully handles empty
    datasets, and ignores records with non‑numeric ``duration_ms`` values.
    """
    # Guard against empty payload early
    if not log_data:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    # Ensure required fields are present
    _validate_log_data(log_data)

    # Build DataFrame
    df = pd.DataFrame(log_data)

    # Convert duration to numeric, coercing errors to NaN, then drop NaN rows for percentile
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    valid_durations = df["duration_ms"].dropna().values
    if valid_durations.size == 0:
        p95_latency = 0.0
    else:
        p95_latency = float(np.percentile(valid_durations, 95))

    # Ensure status_code is numeric for comparison; non‑numeric become NaN and are excluded
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce")
    errors = df[df["status_code"] >= 400]
    total_requests = int(len(df))
    error_rate = (len(errors) / total_requests) * 100 if total_requests else 0.0

    return {
        "total_requests": total_requests,
        "p95_latency_ms": float(round(p95_latency, 2)),
        "error_rate_pct": float(round(error_rate, 2)),
        "anomalies_detected": int(len(errors)),
        "status": "Healthy" if error_rate < 5 else "Warning: High Error Rate",
    }
