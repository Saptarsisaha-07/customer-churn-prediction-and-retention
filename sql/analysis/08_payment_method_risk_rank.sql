-- Same payment-method churn rates as query 03, but ranked with a
-- window function to demonstrate RANK() OVER (...).
SELECT
    PaymentMethod,
    churn_rate_pct,
    RANK() OVER (ORDER BY churn_rate_pct DESC) AS churn_risk_rank
FROM (
    SELECT
        PaymentMethod,
        ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct
    FROM churn
    GROUP BY PaymentMethod
);
