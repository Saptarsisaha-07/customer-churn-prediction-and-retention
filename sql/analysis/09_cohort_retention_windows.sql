-- Contract-by-tenure cohort retention and cumulative churn share using CTEs and window functions.
WITH bucketed AS (
    SELECT
        Contract,
        TenureBucket,
        CASE TenureBucket
            WHEN '0-12 months'  THEN 1
            WHEN '13-24 months' THEN 2
            WHEN '25-48 months' THEN 3
            WHEN '49+ months'   THEN 4
        END AS bucket_order,
        COUNT(*)       AS customers,
        SUM(ChurnFlag) AS churned
    FROM churn
    GROUP BY Contract, TenureBucket
),
contract_totals AS (
    SELECT
        Contract,
        TenureBucket,
        bucket_order,
        customers,
        churned,
        ROUND(100.0 * (customers - churned) / customers, 2) AS retention_rate_pct,
        ROUND(100.0 * churned / customers, 2)               AS churn_rate_pct,
        SUM(customers) OVER (PARTITION BY Contract)         AS contract_customers,
        SUM(churned)   OVER (PARTITION BY Contract)         AS contract_churned,
        SUM(churned)   OVER (
            PARTITION BY Contract
            ORDER BY bucket_order
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS cum_churned_in_contract
    FROM bucketed
)
SELECT
    Contract,
    TenureBucket,
    customers,
    churned,
    retention_rate_pct,
    churn_rate_pct,
    ROUND(100.0 * customers / contract_customers, 2)                    AS share_of_contract_pct,
    ROUND(100.0 * cum_churned_in_contract / NULLIF(contract_churned, 0), 2) AS cum_contract_churn_captured_pct
FROM contract_totals
ORDER BY
    CASE Contract
        WHEN 'Month-to-month' THEN 1
        WHEN 'One year'       THEN 2
        WHEN 'Two year'       THEN 3
    END,
    bucket_order;
