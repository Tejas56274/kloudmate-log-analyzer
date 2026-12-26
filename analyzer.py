import numpy as np
import pandas as pd
from typing import List, Dict, Any


def _filter_valid_records(log_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return only records that contain numeric ``duration_ms`` and ``status_code``.

    The original implementation assumed every record had these keys and that the
    values were numeric, which caused ``KeyError`` or ``TypeError`` when malformed
    data was supplied.  This helper removes any record that is missing the required
    fields or where the values cannot be interpreted as numbers.
    """
    valid_records = []
    for record in log_data:
        # Ensure required keys exist
        if "duration_ms" not in record or "status_code" not in record:
            continue
        try:
            # Attempt to coerce to float/int – ``float`` works for both int and
            # decimal representations. ``int`` is used for status_code because
            # HTTP codes are integral.
            duration = float(record["duration_ms"])
            status = int(record["status_code"])
        except (ValueError, TypeError):
            # Skip records with non‑numeric values
            continue
        valid_records.append({"duration_ms": duration, "status_code": status})
    return valid_records


def analyze_serverless_logs(log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze a list of serverless log entries.

    The function computes:
    * total number of requests
    * 95th percentile latency (ms)
    * error rate percentage (HTTP status >= 400)
    * number of error anomalies detected
    * a simple health status based on the error rate

    Parameters
    ----------
    log_data: List[Dict[str, Any]]
        Raw log entries where each entry should contain ``duration_ms`` and
        ``status_code``. Records missing these fields or containing non‑numeric
        values are ignored.

    Returns
    -------
    Dict[str, Any]
        A dictionary with the calculated metrics. If no valid records are found,
        a default "No Data" payload is returned.
    """
    # Guard against empty input early
    if not log_data:
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    # Filter out malformed entries
    filtered_data = _filter_valid_records(log_data)
    if not filtered_data:
        # All records were invalid – treat as no data
        return {
            "total_requests": 0,
            "p95_latency_ms": 0.0,
            "error_rate_pct": 0.0,
            "anomalies_detected": 0,
            "status": "No Data",
        }

    df = pd.DataFrame(filtered_data)

    # Calculate P95 latency using NumPy (vectorized for performance)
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
