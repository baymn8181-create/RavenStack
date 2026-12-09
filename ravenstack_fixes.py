"""RavenStack: fixes for the 6 blocking issues.
Run:  python ravenstack_fixes.py <folder_with_csvs>
Each section prints raw numbers + writes a CSV next to the script.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

try:
    HERE = Path(__file__).resolve().parent
except NameError:                      # running inside Spyder / Jupyter (no __file__)
    HERE = Path.cwd()
# data folder: optional argument if it really exists, otherwise the folder the script sits in
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 and Path(sys.argv[1]).exists() else HERE
OUT = HERE
ASOF = pd.Timestamp("2024-12-31")     # censoring / snapshot date = last date in data
START = pd.Timestamp("2023-12-31")    # window start for GRR/NRR (trailing 12M)
rng = np.random.default_rng(42)


def load():
    acc = pd.read_csv(DATA / "ravenstack_accounts.csv", parse_dates=["signup_date"])
    sub = pd.read_csv(DATA / "ravenstack_subscriptions.csv", parse_dates=["start_date", "end_date"])
    ch = pd.read_csv(DATA / "ravenstack_churn_events.csv", parse_dates=["churn_date"])
    use = pd.read_csv(DATA / "ravenstack_feature_usage.csv", parse_dates=["usage_date"])
    n0 = len(use)
    use = use.drop_duplicates("usage_id", keep="first")           # fix: dedupe in the pipeline itself
    print(f"[load] usage rows {n0} -> {len(use)} (removed {n0-len(use)} duplicate usage_id)")
    return acc, sub, ch, use


def active_at(sub, d):
    """Subscriptions live on date d (snapshot, NOT the sum of history)."""
    return sub[(sub.start_date <= d) & (sub.end_date.isna() | (sub.end_date > d))]


# ---------------------------------------------------------------- 1. one churn definition
def churn_reconciliation(acc, sub, ch):
    d = pd.DataFrame({"account_id": acc.account_id})
    d["A_accounts.churn_flag"] = acc.churn_flag.values
    d["B_any_sub_ended"] = d.account_id.isin(sub.loc[sub.end_date.notna(), "account_id"])
    d["C_any_churn_event"] = d.account_id.isin(ch.account_id)
    d["D_no_active_sub_at_asof"] = ~d.account_id.isin(active_at(sub, ASOF).account_id)
    cols = [c for c in d.columns if c != "account_id"]
    print("\n[1] Account-level 'churned' under 4 definitions (n=%d):" % len(d))
    print((d[cols].mean() * 100).round(1).astype(str).add("%").to_string())
    print("overlap A & C:", int((d[cols[0]] & d[cols[2]]).sum()), "| A only:", int((d[cols[0]] & ~d[cols[2]]).sum()),
          "| C only:", int((~d[cols[0]] & d[cols[2]]).sum()))
    ended = sub.end_date.notna()
    print(f"Subscription-level (the only definition consistent with MRR): {ended.sum()} of {len(sub)} subs ended "
          f"= {ended.mean()*100:.1f}% of rows, {sub.loc[ended,'mrr_amount'].sum()/sub.mrr_amount.sum()*100:.1f}% of history-MRR")
    d.to_csv(OUT / "churn_reconciliation.csv", index=False)
    return d


# ---------------------------------------------------------------- 2. MRR snapshot + GRR with correct bootstrap
def boot_ratio_ci(num, den, n_boot=2000):
    """CI for sum(num)/sum(den): the DENOMINATOR is re-summed inside every resample (the original code kept it fixed)."""
    n = len(num)
    idx = rng.integers(0, n, size=(n_boot, n))
    r = num[idx].sum(1) / den[idx].sum(1)
    return np.percentile(r, [2.5, 97.5])


def retention_table(acc, sub, by):
    s = sub.drop(columns=["plan_tier"]).merge(acc[["account_id", "plan_tier", "industry"]], on="account_id")
    base = active_at(s, START).copy()
    base["lost"] = np.where(base.end_date.notna() & (base.end_date <= ASOF), base.mrr_amount, 0.0)
    new_up = s[(s.start_date > START) & (s.start_date <= ASOF) & (s.upgrade_flag == True)
               & s.account_id.isin(base.account_id)]
    a = base.groupby("account_id").agg(S=("mrr_amount", "sum"), L=("lost", "sum"),
                                       plan_tier=("plan_tier", "first"), industry=("industry", "first"))
    a["EXP"] = new_up.groupby("account_id").mrr_amount.sum().reindex(a.index).fillna(0.0)
    rows = []
    for k, g in a.groupby(by):
        S, L, E = g.S.values, g.L.values, g.EXP.values
        lo, hi = boot_ratio_ci(L, S)
        rows.append({by: k, "accounts": len(g), "MRR_start": round(S.sum()), "MRR_churned": round(L.sum()),
                     "GRR_%": round(100 * (1 - L.sum() / S.sum()), 1),
                     "GRR_CI": f"[{100*(1-hi):.1f}, {100*(1-lo):.1f}]",
                     "NRR_proxy_%": round(100 * (S.sum() - L.sum() + E.sum()) / S.sum(), 1),
                     "read_it?": "yes" if len(g) >= 30 else "NO (n<30)"})
    t = pd.DataFrame(rows)
    return t


def q1(acc, sub):
    print(f"\n[2] MRR: history-sum = {sub.mrr_amount.sum():,.0f} | snapshot at {ASOF.date()} = "
          f"{active_at(sub, ASOF).mrr_amount.sum():,.0f}  (use the snapshot)")
    for by in ["plan_tier", "industry"]:
        t = retention_table(acc, sub, by)
        print(f"\n GRR / NRR-proxy by {by}  (window {START.date()} -> {ASOF.date()})")
        print(t.to_string(index=False))
        t.to_csv(OUT / f"grr_by_{by}.csv", index=False)
    print(" NOTE: true NRR needs MRR deltas per subscription (not in the data). NRR_proxy counts only "
          "upgrade_flag subs started in the window by accounts that existed at window start.")


# ---------------------------------------------------------------- 3. trial conversion that can be < 100%
def wilson(x, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def trial_conversion(acc, sub, window_days=90):
    first = sub.sort_values(["account_id", "start_date"]).groupby("account_id").head(1)
    cohort = first[first.is_trial == True][["account_id", "start_date"]].rename(columns={"start_date": "t0"})
    paid = sub[sub.is_trial == False].groupby("account_id").start_date.min().rename("paid_start")
    c = cohort.merge(paid, on="account_id", how="left").merge(acc[["account_id", "referral_source"]], on="account_id")
    c["ttc"] = (c.paid_start - c.t0).dt.days
    c["converted"] = c.ttc.le(window_days) & c.ttc.ge(0)
    rows = []
    for k, g in c.groupby("referral_source"):
        lo, hi = wilson(g.converted.sum(), len(g))
        rows.append({"referral_source": k, "trial_cohort": len(g), "converted_%d" % window_days: int(g.converted.sum()),
                     "conv_%": round(100 * g.converted.mean(), 1), "CI95": f"[{100*lo:.0f}, {100*hi:.0f}]",
                     "median_ttc_days": g.loc[g.converted, "ttc"].median()})
    t = pd.DataFrame(rows)
    print(f"\n[3] Trial -> paid within {window_days}d. Cohort = accounts whose FIRST subscription is a trial "
          f"(n={len(c)}); overall {100*c.converted.mean():.1f}%")
    print(t.to_string(index=False))
    t.to_csv(OUT / "trial_conversion.csv", index=False)


# ---------------------------------------------------------------- 4. honest model reporting
def auc_report(y, p, n_boot=2000):
    """AUC + bootstrap CI + permutation p-value. If the CI contains 0.5 -> 'no signal'."""
    from sklearn.metrics import roc_auc_score
    y, p = np.asarray(y), np.asarray(p)
    auc = roc_auc_score(y, p)
    b = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            b.append(roc_auc_score(y[i], p[i]))
    perm = [roc_auc_score(rng.permutation(y), p) for _ in range(n_boot)]
    pv = (np.sum(np.array(perm) >= auc) + 1) / (n_boot + 1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    verdict = "NO SIGNAL - do not publish a risk list" if lo <= 0.5 else "some signal"
    print(f"\n[4] AUC={auc:.3f}  95%CI=[{lo:.3f},{hi:.3f}]  permutation p={pv:.3f}  -> {verdict}")
    return auc, lo, hi, pv


# ---------------------------------------------------------------- 5. landmark result with uncertainty
def two_prop(x1, n1, x2, n2):
    p1, p2 = x1 / n1, x2 / n2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    d = p1 - p2
    z = d / se
    from math import erf, sqrt
    pv = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
    print(f"\n[5] Landmark day-60: upgraded {100*p1:.1f}% vs not {100*p2:.1f}% | diff={100*d:.1f}pp "
          f"CI95=[{100*(d-1.96*se):.1f},{100*(d+1.96*se):.1f}] p={pv:.2f}")


# ---------------------------------------------------------------- 6. calendar-time vs cohort effect
def period_vs_cohort(acc, ch):
    rows = []
    for p in pd.period_range("2023-01", "2024-12", freq="Q"):
        s, e = p.start_time, p.end_time
        at_risk = int((acc.signup_date < e).sum())
        ev = ch[(ch.churn_date >= s) & (ch.churn_date <= e)]
        rows.append({"quarter": str(p), "accounts_existing": at_risk, "churn_events": len(ev),
                     "accounts_churned": ev.account_id.nunique(),
                     "churned_per_100_accounts": round(100 * ev.account_id.nunique() / max(at_risk, 1), 1)})
    t = pd.DataFrame(rows)
    print("\n[6] Calendar-quarter churn hazard (if this rises for EVERY cohort, 'newer cohorts are worse' is a time effect):")
    print(t.to_string(index=False))
    t.to_csv(OUT / "quarterly_hazard.csv", index=False)


if __name__ == "__main__":
    acc, sub, ch, use = load()
    churn_reconciliation(acc, sub, ch)
    q1(acc, sub)
    trial_conversion(acc, sub)
    two_prop(71, 111, 171, 297)            # numbers from your Q2 landmark table
    period_vs_cohort(acc, ch)
    # [4] call auc_report(y_test, probs) right after your model's predict_proba
