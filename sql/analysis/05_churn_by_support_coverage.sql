-- CASE WHEN logic: does having support add-ons (Tech Support / Online
-- Security) associate with lower churn?
SELECT
    CASE
        WHEN TechSupport = 'Yes' AND OnlineSecurity = 'Yes' THEN '1. Both Tech Support & Online Security'
        WHEN TechSupport = 'Yes' OR  OnlineSecurity = 'Yes' THEN '2. One of the two'
        ELSE '3. Neither'
    END                                          AS support_coverage,
    COUNT(*)                                     AS customers,
    SUM(ChurnFlag)                               AS churned,
    ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2)  AS churn_rate_pct
FROM churn
GROUP BY support_coverage
ORDER BY support_coverage;
