import numpy as np
import pandas as pd
from typing import List, Dict, Any


def _validate_log_data(log_data: List[Dict[str, Any]]) -> pd.DataFrame:
    """Validate raw log entries and return a clean DataFrame.

    The function ensures that the required columns ``duration_ms`` and
    ``status_code`` are present and contain numeric values.  Non‑numeric
    entries are coerced to ``NaN`` and subsequently dropped because they
    cannot be used for latency or error‑rate calculations.

    Args:
        log_data: List of dictionaries representing log records.

    Returns:
        A pandas DataFrame ready for analysis.

    Raises:
        ValueError: If required columns are missing after conversion.
    """
    df = pd.DataFrame(log_data)

    required_columns = {"duration_ms", "status_code"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required log fields: {', '.join(sorted(missing))}. "
            "Each log entry must contain 'duration_ms' and 'status_code'."
        )

    # Ensure numeric types; coerce errors to NaN and drop those rows.
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    df["status_code"] = pd.to_numeric(df["status_code"], errors="coerce")
    df = df.dropna(subset=["duration_ms", "status_code"])
    if df.empty:
        raise ValueError("Log data contains no valid records after type conversion.")
    return df


def analyze_serverless_logs(log_data: list) -> dict:
    """Analyze a batch of serverless logs.

    Computes total request count, the 95th‑percentile latency, error rate,
    and a simple health status.  The function is defensive – it validates
    input and raises informative errors rather than failing with obscure
    tracebacks.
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
