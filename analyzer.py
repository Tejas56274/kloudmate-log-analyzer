import numpy as np
import pandas as pd


def analyze_serverless_logs(log_data: list) -> dict:
    """Analyze a list of serverless log entries.

    The function expects each log entry to contain a numeric ``duration_ms`` field
    (the execution time in milliseconds) and a ``status_code`` field (HTTP status).
    Entries missing these fields or containing non‑numeric values are ignored in
    the corresponding calculations, preventing ``NaN`` propagation and runtime
    errors.

    Parameters
    ----------
    log_data: list
        A list of dictionaries representing log records.

    Returns
    -------
    dict
        A dictionary with aggregated metrics such as total requests, P95 latency,
        error rate, and a health status indicator.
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

    # ---------------------------------------------------------------------
    # Duration handling – ensure numeric values and ignore missing/invalid.
    # ---------------------------------------------------------------------
    if "duration_ms" in df.columns:
        durations = pd.to_numeric(df["duration_ms"], errors="coerce").dropna().values
    else:
        durations = np.array([])

    if durations.size == 0:
        p95_latency = 0.0
    else:
        p95_latency = np.percentile(durations, 95)

    # ---------------------------------------------------------------------
    # Status code handling – treat non‑numeric or missing values as non‑errors.
    # ---------------------------------------------------------------------
    if "status_code" in df.columns:
        status_series = pd.to_numeric(df["status_code"], errors="coerce")
        error_mask = status_series >= 400
        # NaN values (from conversion failures) are not errors.
        error_mask = error_mask.fillna(False)
    else:
        error_mask = pd.Series([False] * len(df))

    errors_count = int(error_mask.sum())
    total_requests = int(len(df))
    error_rate = (errors_count / total_requests) * 100 if total_requests else 0.0

    return {
        "total_requests": total_requests,
        "p95_latency_ms": float(round(p95_latency, 2)),
        "error_rate_pct": float(round(error_rate, 2)),
        "anomalies_detected": errors_count,
        "status": "Healthy" if error_rate < 5 else "Warning: High Error Rate",
    }
