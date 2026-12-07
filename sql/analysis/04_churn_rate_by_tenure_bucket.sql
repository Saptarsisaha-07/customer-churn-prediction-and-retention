-- Churn rate by tenure bucket, ordered chronologically with a CASE
-- expression (SQLite has no native ordinal-category sort).
SELECT
    TenureBucket,
    COUNT(*)                                    AS customers,
    SUM(ChurnFlag)                              AS churned,
    ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(AVG(MonthlyCharges), 2)               AS avg_monthly_charges
FROM churn
GROUP BY TenureBucket
ORDER BY
    CASE TenureBucket
        WHEN '0-12 months'   THEN 1
        WHEN '13-24 months'  THEN 2
        WHEN '25-48 months'  THEN 3
        WHEN '49+ months'    THEN 4
    END;
