import numpy as np
import pandas as pd
from typing import List, Dict, Any


def _validate_log_data(df: pd.DataFrame) -> None:
    """Validate that required columns exist and contain appropriate data.

    Args:
        df: DataFrame constructed from the incoming log list.

    Raises:
        ValueError: If required columns are missing.
    """
    required_columns = {"duration_ms", "status_code"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required log fields: {', '.join(sorted(missing))}")

    # Ensure duration_ms is numeric; coerce errors to NaN then fill with 0
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce").fillna(0)
    # Ensure status_code is integer; coerce errors to NaN then fill with 0
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce").fillna(0).astype(int)


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    The function computes total request count, the 95th percentile latency,
    error rate, and a simple health status.

    Args:
        log_data: List of dictionaries where each dict represents a log record.

    Returns:
        A dictionary with analysis results.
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

    # Validate required fields and clean data types
    _validate_log_data(df)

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
