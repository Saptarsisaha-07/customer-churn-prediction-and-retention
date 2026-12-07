-- One row per customer, every model input + the label, built with JOINs.
-- Only row-level columns are selected here.  Anything that needs a statistic
-- of the whole dataset (scaling, encoding) is deliberately NOT done in SQL:
-- it lives inside the sklearn Pipeline so it is fitted on training folds only.
SELECT
    c.customerID,
    c.gender, c.SeniorCitizen, c.Partner, c.Dependents,
    s.PhoneService, s.MultipleLines, s.InternetService,
    s.OnlineSecurity, s.OnlineBackup, s.DeviceProtection, s.TechSupport,
    s.StreamingTV, s.StreamingMovies, s.Contract, s.PaperlessBilling,
    b.tenure, b.MonthlyCharges, b.TotalCharges, b.PaymentMethod,
    l.ChurnFlag
FROM customers       AS c
JOIN subscriptions   AS s ON s.customerID = c.customerID
JOIN billing         AS b ON b.customerID = c.customerID
JOIN churn_labels    AS l ON l.customerID = c.customerID
ORDER BY c.customerID;
