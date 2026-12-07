-- Churn rate by contract type (CASE-free GROUP BY on a natural category).
SELECT
    Contract,
    COUNT(*)                                    AS customers,
    SUM(ChurnFlag)                              AS churned,
    ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct
FROM churn
GROUP BY Contract
ORDER BY churn_rate_pct DESC;
