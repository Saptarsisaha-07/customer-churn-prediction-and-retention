"""churn_ml -- the predictive-modelling phase of the churn project.

Modules
-------
config        paths, seeds, feature roles
sql_features  normalised "warehouse" tables + JOIN that builds the modelling table
features      leakage-safe feature selection / engineering as an sklearn transformer
models        model factories (baselines, Random Forest, XGBoost, LightGBM)
tuning        Optuna hyper-parameter search
evaluation    CV, metrics, bootstrap CIs, calibration
diagnostics   leakage / collinearity / duplicate checks
business      cost matrix, threshold optimisation, sensitivity analysis
explain       SHAP (global, grouped, per-customer top-3 drivers)
plots         every figure used in the README / notebook
pipeline      the end-to-end runner (see run_ml.py)
predict       score new customers with the saved model
"""
__version__ = "1.0.0"
