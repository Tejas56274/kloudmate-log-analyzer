import numpy as np
import pandas as pd
from typing import List, Dict, Any


def _validate_log_data(log_data: List[Dict[str, Any]]) -> pd.DataFrame:
    """Validate raw log entries and return a clean DataFrame.

    The function ensures that the required columns ``duration_ms`` and
    ``status_code`` are present. It also coerces ``duration_ms`` to a numeric
    type, dropping rows where conversion fails. If the required columns are
    missing, a ``ValueError`` with a helpful message is raised.
    """
    df = pd.DataFrame(log_data)
    required_cols = {"duration_ms", "status_code"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required column(s) in log data: {', '.join(sorted(missing))}"
        )
    # Ensure duration_ms is numeric; invalid entries become NaN and are removed
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    df = df.dropna(subset=["duration_ms"])
    return df


def analyze_serverless_logs(log_data: list) -> dict:
    """Analyze a list of serverless log records.

    Returns a dictionary containing total request count, the 95th percentile
    latency, error rate, number of anomalies, and an overall status string.
    The function gracefully handles empty input and validates the payload
    before performing calculations.
    """
    if not log_data:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    df = _validate_log_data(log_data)
    if df.empty:
        # All rows were invalid after validation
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
