-- Current active or churned subscription snapshot per tenant from SCD Type 2 history
SELECT
    s.subscription_sk,
    s.tenant_id,
    t.org_name,
    t.industry_segment,
    t.region,
    s.plan_tier,
    s.contracted_seats,
    s.mrr_usd,
    s.billing_cycle,
    s.subscription_status,
    s.version_num,
    s.valid_from
FROM silver.dim_subscriptions_scd2 AS s
INNER JOIN silver.tenants AS t
    ON s.tenant_id = t.tenant_id
WHERE s.is_current = TRUE
