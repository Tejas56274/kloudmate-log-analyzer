import numpy as np
import pandas as pd
from typing import List, Dict, Any


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    The function expects each log entry to contain at least the following keys:
    - ``duration_ms``: numeric latency in milliseconds
    - ``status_code``: HTTP status code (integer)

    It returns a dictionary with aggregated metrics such as total request count,
    the 95th‑percentile latency, error rate, and a simple health status.

    Validation is performed to ensure required fields exist and contain numeric
    values; a ``ValueError`` is raised with a clear message when the input is
    malformed. This prevents obscure ``KeyError`` or ``TypeError`` exceptions
    that would otherwise surface as generic 400 responses.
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

    df = pd.DataFrame(log_data)

    # Ensure required columns are present
    required_columns = {"duration_ms", "status_code"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required field(s): {', '.join(sorted(missing))}")

    # Convert duration to numeric, fail fast on bad data
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    if df["duration_ms"].isnull().any():
        raise ValueError("'duration_ms' contains non‑numeric values")

    # Convert status_code to numeric (allow NaN to be treated as non‑error)
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce")

    # Calculate P95 latency safely
    durations = df["duration_ms"].values
    p95_latency = np.percentile(durations, 95) if len(durations) > 0 else 0.0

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
