-- Churn rate by payment method.
SELECT
    PaymentMethod,
    COUNT(*)                                    AS customers,
    SUM(ChurnFlag)                              AS churned,
    ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct
FROM churn
GROUP BY PaymentMethod
ORDER BY churn_rate_pct DESC;
