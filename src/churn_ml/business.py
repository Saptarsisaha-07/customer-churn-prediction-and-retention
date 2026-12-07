"""Business-cost layer: turn churn probabilities into a contact/no-contact decision.

The decision
------------
Each month we may offer a retention deal to a customer.  Relative to doing nothing:

                         | contact (offer)             | no contact
    ---------------------+-----------------------------+------------------
    customer WOULD churn | TP: save w.p. s -> +s*V - C | FN: 0  (regret s*V)
    customer would STAY  | FP: wasted offer  -> -C     | TN: 0

    V = value of keeping the customer = MonthlyCharges x gross margin x horizon (months)
    C = all-in cost of one offer (outreach + average discount redeemed), paid whether
        or not the customer was going to leave
    s = share of would-be churners the offer actually retains

Expected benefit of contacting customer i with churn probability p_i:

        p_i * s * V_i  -  C      =>  contact iff   p_i  >  C / (s * V_i)   (break-even)

so a missed churner costs s*V in forgone savings while a wasted offer costs C: the
decision threshold is set by that ratio, NOT by 0.5.

!! s is an ASSUMPTION.  This dataset has no treatment/control data, so the model says
   who is likely to leave, not who will respond to an offer.  Every figure that depends
   on s is conditional on it; ``sensitivity_grid`` shows how much, and the recommended
   next step is a randomised pilot (see README, "Limitations").
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

from .evaluation import threshold_report


@dataclass(frozen=True)
class BusinessAssumptions:
    offer_cost: float = 25.0      # C: USD per customer contacted (agent time + average discount redeemed)
    save_rate: float = 0.25       # s: P(retained | contacted and would have churned)
    gross_margin: float = 0.50    # share of billed revenue that is contribution margin (conservative)
    horizon_months: int = 12      # months of margin a saved customer is assumed to keep generating

    def customer_value(self, monthly_charges) -> np.ndarray:
        """V_i: margin a saved customer is expected to generate over the horizon."""
        return np.asarray(monthly_charges, dtype=float) * self.gross_margin * self.horizon_months

    def with_(self, **changes) -> "BusinessAssumptions":
        return replace(self, **changes)

    def as_dict(self) -> dict:
        return asdict(self)


DEFAULT_ASSUMPTIONS = BusinessAssumptions()


def break_even_probability(value, a: BusinessAssumptions):
    """Smallest churn probability at which contacting a customer of value V pays off."""
    return a.offer_cost / (a.save_rate * np.asarray(value, dtype=float))


def realised_net_benefit(y, value, contact_mask, a: BusinessAssumptions) -> float:
    """Net benefit vs doing nothing, using ACTUAL outcomes y (save rate still assumed)."""
    y = np.asarray(y, dtype=float); m = np.asarray(contact_mask, dtype=bool)
    return float((y[m] * a.save_rate * np.asarray(value)[m] - a.offer_cost).sum())


def expected_net_benefit(p, value, contact_mask, a: BusinessAssumptions) -> float:
    """Net benefit the MODEL expects (uses probabilities, so needs calibrated p)."""
    p = np.asarray(p, dtype=float); m = np.asarray(contact_mask, dtype=bool)
    return float((p[m] * a.save_rate * np.asarray(value)[m] - a.offer_cost).sum())


def net_benefit_curve(y, p, value, a: BusinessAssumptions, thresholds=None) -> pd.DataFrame:
    """Everything as a function of a single global probability threshold."""
    thresholds = np.round(np.arange(0.02, 0.951, 0.01), 2) if thresholds is None else np.asarray(thresholds)
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype=float); value = np.asarray(value, dtype=float)
    n = len(y)
    gain_if_churner = a.save_rate * value - a.offer_cost     # per-customer benefit if contacted AND churner
    rows = []
    for t in thresholds:
        m = p >= t
        rep = threshold_report(y, p, t)
        realised = float(np.where(y[m] == 1, gain_if_churner[m], -a.offer_cost).sum())
        expected = float((p[m] * a.save_rate * value[m] - a.offer_cost).sum())
        rows.append({**{k: rep[k] for k in ("threshold", "n_contacted", "share_contacted", "precision", "recall", "f1")},
                     "net_benefit": realised, "net_benefit_per_1000": realised / n * 1000,
                     "expected_net_benefit_per_1000": expected / n * 1000})
    return pd.DataFrame(rows)


def mean_curve(y, P, value, a: BusinessAssumptions, thresholds=None) -> pd.DataFrame:
    """net_benefit_curve averaged over several prediction vectors (rows of P), e.g. the
    out-of-fold predictions of each CV repeat.  Averaging curves (not probabilities)
    keeps every curve a genuine out-of-fold result."""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    curves = [net_benefit_curve(y, p, value, a, thresholds) for p in P]
    return pd.DataFrame(np.mean([c.to_numpy(dtype=float) for c in curves], axis=0), columns=curves[0].columns)


def choose_threshold(curve: pd.DataFrame, smooth_window: int = 5, plateau_tol: float = 0.02) -> dict:
    """Pick the threshold with the best SMOOTHED net benefit (a raw argmax chases noise),
    and report the plateau of near-optimal thresholds so the choice is not over-precise."""
    smooth = curve["net_benefit_per_1000"].rolling(smooth_window, center=True, min_periods=1).mean()
    i = int(smooth.idxmax())
    best = float(smooth.iloc[i])
    within = curve.loc[smooth >= (1 - plateau_tol) * best, "threshold"] if best > 0 else curve.loc[[i], "threshold"]
    return {"threshold": float(curve.loc[i, "threshold"]),
            "net_benefit_per_1000_smoothed": best,
            "net_benefit_per_1000_raw": float(curve.loc[i, "net_benefit_per_1000"]),
            "plateau_low": float(within.min()), "plateau_high": float(within.max()),
            "share_contacted": float(curve.loc[i, "share_contacted"]),
            "campaign_profitable": bool(best > 0)}


def value_aware_mask(p, value, a: BusinessAssumptions) -> np.ndarray:
    """Contact iff expected benefit is positive: p_i * s * V_i > C (a per-customer threshold)."""
    return np.asarray(p, dtype=float) * a.save_rate * np.asarray(value, dtype=float) > a.offer_cost


def strategy_comparison(df: pd.DataFrame, y, p, a: BusinessAssumptions, threshold: float) -> pd.DataFrame:
    """Net benefit of the model vs simple alternatives on the same customers.
    ``df`` must contain Contract, PaymentMethod, tenure and MonthlyCharges."""
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype=float)
    value = a.customer_value(df["MonthlyCharges"].to_numpy())
    n = len(y)
    m2m = (df["Contract"] == "Month-to-month").to_numpy()
    echeck = (df["PaymentMethod"] == "Electronic check").to_numpy()
    new = (df["tenure"] <= 12).to_numpy()
    strategies = {
        "Do nothing": np.zeros(n, bool),
        "Contact everyone": np.ones(n, bool),
        "Rule: all month-to-month customers": m2m,
        "Rule: month-to-month + electronic check": m2m & echeck,
        "Rule: month-to-month + first-year tenure": m2m & new,
        "Model @ default 0.50 threshold": p >= 0.5,
        f"Model @ cost-optimal threshold ({threshold:.2f})": p >= threshold,
        "Model, value-aware (per-customer break-even)": value_aware_mask(p, value, a),
        "Oracle (contact exactly the churners)": y == 1,
    }
    oracle = realised_net_benefit(y, value, strategies["Oracle (contact exactly the churners)"], a)
    rows = []
    for name, m in strategies.items():
        nb = realised_net_benefit(y, value, m, a)
        tp = int((m & (y == 1)).sum()); k = int(m.sum())
        rows.append({"strategy": name, "n_contacted": k, "share_contacted": k / n,
                     "precision": tp / k if k else float("nan"), "recall": tp / max(int(y.sum()), 1),
                     "net_benefit": nb, "net_benefit_per_1000": nb / n * 1000,
                     "pct_of_oracle": nb / oracle if oracle else float("nan")})
    return pd.DataFrame(rows)


def sensitivity_grid(y, P, monthly_charges, base: BusinessAssumptions,
                     offer_costs=(10, 15, 20, 25, 30, 40, 50),
                     save_rates=(0.10, 0.15, 0.20, 0.25, 0.30, 0.40)) -> pd.DataFrame:
    """Re-optimise the threshold for every (offer cost, save rate) pair.  P may be 1-D or a
    stack of out-of-fold prediction vectors (one per CV repeat)."""
    rows = []
    for c in offer_costs:
        for s in save_rates:
            a = base.with_(offer_cost=float(c), save_rate=float(s))
            value = a.customer_value(monthly_charges)
            ch = choose_threshold(mean_curve(y, P, value, a))
            rows.append({"offer_cost": c, "save_rate": s,
                         "break_even_prob_avg_customer": float(break_even_probability(value.mean(), a)),
                         "optimal_threshold": ch["threshold"],
                         "share_contacted": ch["share_contacted"],
                         "net_benefit_per_1000": ch["net_benefit_per_1000_raw"],
                         "profitable": ch["campaign_profitable"]})
    return pd.DataFrame(rows)


def breakeven_save_rate(y, P, monthly_charges, base: BusinessAssumptions, tol: float = 1e-3) -> float:
    """Smallest save rate at which the best threshold still has positive net benefit
    (bisection).  Below this the campaign loses money however well the model ranks."""
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        a = base.with_(save_rate=mid)
        ch = choose_threshold(mean_curve(y, P, a.customer_value(monthly_charges), a))
        lo, hi = (mid, hi) if not ch["campaign_profitable"] else (lo, mid)
        if hi - lo < tol:
            break
    return float(hi)


# ------------------------------------------------------------------ uncertainty
def _gain(y, value, mask, a: BusinessAssumptions) -> np.ndarray:
    """Per-customer net benefit of a policy (0 if not contacted)."""
    y = np.asarray(y); value = np.asarray(value, dtype=float); mask = np.asarray(mask, dtype=bool)
    return np.where(mask, np.where(y == 1, a.save_rate * value - a.offer_cost, -a.offer_cost), 0.0)


def bootstrap_net_benefit(y, value, mask, a: BusinessAssumptions, n_boot: int = 2000, seed: int = 0):
    """Net benefit per 1,000 customers with a percentile bootstrap 95% CI."""
    g = _gain(y, value, mask, a)
    idx = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    means = g[idx].mean(axis=1) * 1000
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(g.mean() * 1000), float(lo), float(hi)


def paired_bootstrap_net_benefit_diff(y, value, mask_a, mask_b, a: BusinessAssumptions,
                                      n_boot: int = 2000, seed: int = 0) -> dict:
    """Policy A minus policy B, per 1,000 customers, on the same bootstrap resamples."""
    d = _gain(y, value, mask_a, a) - _gain(y, value, mask_b, a)
    idx = np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))
    means = d[idx].mean(axis=1) * 1000
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff_per_1000": float(d.mean() * 1000), "ci_low": float(lo), "ci_high": float(hi),
            "prob_a_better": float((means > 0).mean())}
