-- Normalised "warehouse" schema for the churn project.
-- The public Telco dataset ships as ONE flat file; real companies keep these
-- facts in separate tables.  We split it that way so the modelling table is
-- built with genuine JOINs (see 01_model_table.sql), the way it would be in a
-- warehouse.  NOTE: the dataset has no support-ticket / call-log table, so no
-- "support-call" features can be built -- support coverage comes from the
-- TechSupport / OnlineSecurity subscription flags instead.
DROP TABLE IF EXISTS churn_labels;
DROP TABLE IF EXISTS billing;
DROP TABLE IF EXISTS subscriptions;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customerID      TEXT PRIMARY KEY,
    gender          TEXT NOT NULL,
    SeniorCitizen   INTEGER NOT NULL CHECK (SeniorCitizen IN (0, 1)),
    Partner         TEXT NOT NULL,
    Dependents      TEXT NOT NULL
);

CREATE TABLE subscriptions (
    customerID        TEXT PRIMARY KEY REFERENCES customers (customerID),
    PhoneService      TEXT NOT NULL,
    MultipleLines     TEXT NOT NULL,
    InternetService   TEXT NOT NULL,
    OnlineSecurity    TEXT NOT NULL,
    OnlineBackup      TEXT NOT NULL,
    DeviceProtection  TEXT NOT NULL,
    TechSupport       TEXT NOT NULL,
    StreamingTV       TEXT NOT NULL,
    StreamingMovies   TEXT NOT NULL,
    Contract          TEXT NOT NULL,
    PaperlessBilling  TEXT NOT NULL
);

CREATE TABLE billing (
    customerID      TEXT PRIMARY KEY REFERENCES customers (customerID),
    tenure          INTEGER NOT NULL CHECK (tenure >= 0),
    MonthlyCharges  REAL NOT NULL,
    TotalCharges    REAL NOT NULL,
    PaymentMethod   TEXT NOT NULL
);

CREATE TABLE churn_labels (
    customerID  TEXT PRIMARY KEY REFERENCES customers (customerID),
    Churn       TEXT NOT NULL CHECK (Churn IN ('Yes', 'No')),
    ChurnFlag   INTEGER NOT NULL CHECK (ChurnFlag IN (0, 1))
);
