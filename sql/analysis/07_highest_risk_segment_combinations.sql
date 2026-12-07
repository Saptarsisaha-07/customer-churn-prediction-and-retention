-- Highest-risk combinations of contract + payment method + tenure
-- bucket, restricted to segments big enough to act on (>= 30 customers).
SELECT
    Contract,
    PaymentMethod,
    TenureBucket,
    COUNT(*)                                    AS customers,
    SUM(ChurnFlag)                              AS churned,
    ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct
FROM churn
GROUP BY Contract, PaymentMethod, TenureBucket
HAVING COUNT(*) >= 30
ORDER BY churn_rate_pct DESC
LIMIT 10;
