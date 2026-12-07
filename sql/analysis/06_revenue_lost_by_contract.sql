-- Annualised revenue already LOST to churn (customers flagged Churn = 'Yes'),
-- by contract type, and what share of that segment's total revenue it represents.
SELECT
    Contract,
    ROUND(SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges ELSE 0 END) * 12, 2) AS annual_revenue_lost,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges ELSE 0 END)
        / SUM(MonthlyCharges), 2
    ) AS pct_of_segment_revenue_lost
FROM churn
GROUP BY Contract
ORDER BY annual_revenue_lost DESC;
