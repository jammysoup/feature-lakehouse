-- Daily UTC telemetry KPIs per tenant over clean Silver events
SELECT
    tenant_id,
    event_date_utc,
    COUNT(*) AS total_events,
    COUNT(DISTINCT user_id) AS active_users,
    SUM(compute_units) AS total_compute_units,
    PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY duration_ms) AS p50_duration_ms,
    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY duration_ms) AS p95_duration_ms,
    AVG(CASE WHEN is_error THEN 1.0 ELSE 0.0 END) AS error_rate,
    SUM(CASE WHEN is_late_arrival THEN 1 ELSE 0 END) AS late_arrival_events
FROM silver.telemetry_events
GROUP BY
    tenant_id,
    event_date_utc
