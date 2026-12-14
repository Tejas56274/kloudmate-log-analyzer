import numpy as np
import pandas as pd
from typing import Any, Dict, List


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    Each log entry is expected to be a mapping containing at least the
    ``duration_ms`` (numeric latency in milliseconds) and ``status_code``
    (HTTP status code) keys.

    The function returns a dictionary with aggregated metrics such as the
    total request count, the 95th‑percentile latency, error rate, and a simple
    health status.

    Args:
        log_data: List of dictionaries representing log records.

    Returns:
        A dictionary with analysis results.

    Raises:
        ValueError: If required fields are missing from the input records.
    """
    # Guard against empty input early.
    if not log_data:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    # Load data into a DataFrame.
    df = pd.DataFrame(log_data)

    # Ensure required columns are present.
    required_columns = ["duration_ms", "status_code"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")

    # Drop rows where required values are NaN to avoid nan propagation.
    df = df.dropna(subset=required_columns)
    if df.empty:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    # Calculate P95 latency using NumPy.
    durations = df["duration_ms"].astype(float).values
    p95_latency = np.percentile(durations, 95)

    # Detect error anomalies (HTTP status codes >= 400).
    errors = df[df["status_code"] >= 400]
    error_rate = (len(errors) / len(df)) * 100

    return {
        "total_requests": int(len(df)),
        "p95_latency_ms": float(round(p95_latency, 2)),
        "error_rate_pct": float(round(error_rate, 2)),
        "anomalies_detected": int(len(errors)),
        "status": "Healthy" if error_rate < 5 else "Warning: High Error Rate",
    }
