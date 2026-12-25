-- Downstream tenant health overview combining current subscriptions, daily telemetry, tickets, and billing.
-- Demonstrates topological view dependency ordering (depends on vw_tenant_current_subscriptions & vw_tenant_daily_telemetry).
WITH telemetry_rollup AS (
    SELECT
        tenant_id,
        COUNT(*) AS active_days,
        SUM(total_events) AS lifetime_events,
        AVG(active_users) AS avg_daily_active_users,
        AVG(p95_duration_ms) AS avg_p95_duration_ms,
        AVG(error_rate) AS avg_error_rate
    FROM serving.vw_tenant_daily_telemetry
    GROUP BY tenant_id
),
ticket_rollup AS (
    SELECT
        tenant_id,
        COUNT(*) AS total_tickets,
        SUM(CASE WHEN severity IN ('P1', 'P2') THEN 1 ELSE 0 END) AS high_sev_tickets,
        AVG(csat_score) AS avg_csat_score
    FROM silver.support_tickets
    GROUP BY tenant_id
),
invoice_rollup AS (
    SELECT
        tenant_id,
        COUNT(*) AS total_invoices,
        SUM(CASE WHEN is_delinquent THEN 1 ELSE 0 END) AS delinquent_invoices
    FROM silver.invoices
    GROUP BY tenant_id
)
SELECT
    sub.tenant_id,
    sub.org_name,
    sub.industry_segment,
    sub.region,
    sub.plan_tier,
    sub.mrr_usd,
    sub.subscription_status,
    COALESCE(tel.active_days, 0) AS active_days,
    COALESCE(tel.lifetime_events, 0) AS lifetime_events,
    COALESCE(tel.avg_daily_active_users, 0.0) AS avg_daily_active_users,
    COALESCE(tel.avg_p95_duration_ms, 0.0) AS avg_p95_duration_ms,
    COALESCE(tel.avg_error_rate, 0.0) AS avg_error_rate,
    COALESCE(tkt.total_tickets, 0) AS total_tickets,
    COALESCE(tkt.high_sev_tickets, 0) AS high_sev_tickets,
    tkt.avg_csat_score,
    COALESCE(inv.total_invoices, 0) AS total_invoices,
    COALESCE(inv.delinquent_invoices, 0) AS delinquent_invoices
FROM serving.vw_tenant_current_subscriptions AS sub
LEFT JOIN telemetry_rollup AS tel
    ON sub.tenant_id = tel.tenant_id
LEFT JOIN ticket_rollup AS tkt
    ON sub.tenant_id = tkt.tenant_id
LEFT JOIN invoice_rollup AS inv
    ON sub.tenant_id = inv.tenant_id
