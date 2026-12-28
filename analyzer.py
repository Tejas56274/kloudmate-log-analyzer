import numpy as np
import pandas as pd
from typing import List, Dict, Any


def _validate_log_entry(entry: Dict[str, Any]) -> bool:
    """Return ``True`` if a log entry contains valid ``duration_ms`` and ``status_code``.

    * ``duration_ms`` must be a number (int or float) and non‑negative.
    * ``status_code`` must be an integer.
    Entries failing these checks are ignored in the analysis.
    """
    try:
        duration = entry.get("duration_ms")
        status = entry.get("status_code")
        if duration is None or status is None:
            return False
        # ``duration_ms`` should be numeric
        if not isinstance(duration, (int, float)):
            return False
        # ``status_code`` should be an integer (HTTP codes are ints)
        if not isinstance(status, int):
            return False
        # Optional sanity check: non‑negative duration
        if duration < 0:
            return False
        return True
    except Exception:
        return False


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log dictionaries.

    The function computes:
    * total request count
    * 95th percentile latency (ms)
    * error rate percentage (HTTP status >= 400)
    * number of error anomalies detected
    * a simple health status string

    Invalid or incomplete log entries are safely ignored, ensuring the
    calculations never raise due to missing columns or NaN values.
    """
    if not log_data:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    # Filter out malformed entries
    valid_entries = [entry for entry in log_data if _validate_log_entry(entry)]
    if not valid_entries:
        # All entries were invalid – treat as no data
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Valid Data",
        }

    df = pd.DataFrame(valid_entries)

    # Calculate P95 latency using NumPy on the clean numeric array
    durations = df["duration_ms"].astype(float).values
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
