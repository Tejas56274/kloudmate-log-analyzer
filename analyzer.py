import numpy as np
import pandas as pd
from typing import Any, Dict, List


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    The function expects each log entry to contain at least the following keys:
    - ``duration_ms``: numeric latency of the request in milliseconds.
    - ``status_code``: HTTP status code of the request.

    It returns a dictionary with aggregated metrics such as total request count,
    the 95th‑percentile latency, error rate, and a simple health status.

    The implementation now validates the presence of required fields and
    gracefully handles missing or non‑numeric values, avoiding ``NaN`` propagation
    or uncaught ``KeyError`` exceptions.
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

    # Ensure required columns exist.
    required_columns = ["duration_ms", "status_code"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required field(s): {', '.join(missing)}")

    # Coerce columns to numeric types; invalid parsing becomes NaN.
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce")

    # Drop rows where either required value is missing.
    df_clean = df.dropna(subset=required_columns)
    if df_clean.empty:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Valid Data",
        }

    # Calculate P95 latency using NumPy (nan‑safe).
    durations = df_clean["duration_ms"].values
    p95_latency = np.percentile(durations, 95)

    # Detect error anomalies (HTTP status codes >= 400).
    errors = df_clean[df_clean["status_code"] >= 400]
    error_rate = (len(errors) / len(df_clean)) * 100

    return {
        "total_requests": int(len(df_clean)),
        "p95_latency_ms": float(round(p95_latency, 2)),
        "error_rate_pct": float(round(error_rate, 2)),
        "anomalies_detected": int(len(errors)),
        "status": "Healthy" if error_rate < 5 else "Warning: High Error Rate",
    }
