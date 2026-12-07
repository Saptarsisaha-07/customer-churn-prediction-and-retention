-- Headline churn/retention rate for the whole customer base.
SELECT
    COUNT(*)                                              AS total_customers,
    SUM(ChurnFlag)                                        AS churned_customers,
    ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2)           AS churn_rate_pct,
    ROUND(100.0 * (COUNT(*) - SUM(ChurnFlag)) / COUNT(*), 2) AS retention_rate_pct
FROM churn;
