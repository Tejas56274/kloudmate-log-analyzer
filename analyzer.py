import numpy as np
import pandas as pd


def analyze_serverless_logs(log_data: list) -> dict:
    """Analyze a list of serverless log entries.

    Each entry is expected to contain the following keys:
        - ``duration_ms``: numeric latency in milliseconds
        - ``status_code``: HTTP status code (int)

    The function is tolerant of missing or malformed entries: rows that lack the
    required fields or contain non‑numeric ``duration_ms`` values are ignored.
    If, after filtering, no valid data remains, a default result indicating
    *No Data* is returned.

    Returns
    -------
    dict
        A dictionary with the total request count, the 95th‑percentile latency,
        the error rate percentage, the number of detected anomalies, and an
        overall status string.
    """
    # Early‑exit for empty payloads
    if not log_data:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    df = pd.DataFrame(log_data)

    # Verify required columns are present
    required_columns = ["duration_ms", "status_code"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required fields in log data: {', '.join(missing)}")

    # Drop rows where required fields are NaN
    df = df.dropna(subset=required_columns)
    if df.empty:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    # Ensure duration is numeric; coerce invalid entries to NaN and drop them
    df["duration_ms"] = pd.to_numeric(df["duration_ms"], errors="coerce")
    df = df.dropna(subset=["duration_ms"])
    if df.empty:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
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
