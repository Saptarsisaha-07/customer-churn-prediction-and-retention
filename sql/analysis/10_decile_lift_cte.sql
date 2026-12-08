-- Decile lift & cumulative churn capture from a transparent SQL risk-proxy score using CTEs and NTILE/SUM OVER.
WITH scored AS (
    SELECT
        customerID,
        ChurnFlag,
        MonthlyCharges,
        (
            CASE Contract WHEN 'Month-to-month' THEN 3 WHEN 'One year' THEN 1 ELSE 0 END
            + CASE InternetService WHEN 'Fiber optic' THEN 2 ELSE 0 END
            + CASE PaymentMethod WHEN 'Electronic check' THEN 1 ELSE 0 END
            + CASE WHEN tenure <= 12 THEN 2 WHEN tenure <= 24 THEN 1 ELSE 0 END
        ) AS sql_risk_points
    FROM churn
),
deciled AS (
    SELECT
        customerID,
        ChurnFlag,
        MonthlyCharges,
        sql_risk_points,
        NTILE(10) OVER (ORDER BY sql_risk_points DESC, MonthlyCharges DESC, customerID ASC) AS risk_decile
    FROM scored
),
agg AS (
    SELECT
        risk_decile,
        COUNT(*)       AS customers,
        SUM(ChurnFlag) AS churned,
        ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges
    FROM deciled
    GROUP BY risk_decile
),
totals AS (
    SELECT
        SUM(customers) AS total_customers,
        SUM(churned)   AS total_churned
    FROM agg
)
SELECT
    a.risk_decile,
    a.customers,
    a.churned,
    ROUND(100.0 * a.churned / a.customers, 2) AS decile_churn_rate_pct,
    ROUND((1.0 * a.churned / a.customers) / (1.0 * t.total_churned / t.total_customers), 2) AS decile_lift,
    SUM(a.churned) OVER (ORDER BY a.risk_decile ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_churned,
    ROUND(
        100.0 * SUM(a.churned) OVER (ORDER BY a.risk_decile ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        / t.total_churned,
        2
    ) AS cum_churn_captured_pct,
    ROUND(
        (1.0 * SUM(a.churned) OVER (ORDER BY a.risk_decile ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
         / SUM(a.customers) OVER (ORDER BY a.risk_decile ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW))
        / (1.0 * t.total_churned / t.total_customers),
        2
    ) AS cum_lift,
    a.avg_monthly_charges
FROM agg a
CROSS JOIN totals t
ORDER BY a.risk_decile;
