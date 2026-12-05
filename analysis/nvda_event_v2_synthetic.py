# -*- coding: utf-8 -*-
"""Nvidia event study v2: causal-inference upgrade per Goldsmith-Pinkham & Lyu (2025).

Audit-hardened rewrite (2026-12-05 v2.1):
- SIMPLE returns throughout (v2.0 mixed log returns with the report's
  simple returns -- an inconsistency caught in audit; log 12/4 -8.13%
  vs simple -7.81%).
- Constrained synthetic control (non-negative, sum-to-one simplex, the
  standard Abadie design) is PRIMARY. Unconstrained OLS is kept only as
  a labelled sensitivity check -- v2.0's unconstrained fit had a
  negative AMD weight and overstated the 12/4 company-specific AR
  (z -2.72 unconstrained vs -1.38 constrained).
- Rank-based (permutation) placebo inference alongside the z-score;
  with 68 pre-window placebo days the rank percentile is the defensible
  statistic (G-P & Lyu style in-space placebo).
- Beta estimated with consistent ddof and on simple returns.
- Donor-contamination caveat: donors carry their own China exposure,
  so "company-specific" absorbs cross-firm differences in China beta.

Data: Tencent ifzq.gtimg.cn daily bars (validated digit-exact against
our 4-source snapshot, 25 overlap days, max diff $0.00; Yahoo is
geo-blocked from this egress, stooq serves a JS challenge).
Donor pool: AMD, AVGO, MU, MRVL, INTC, TXN (chip peers).
Pre window: 2026-08-03..2026-11-07 (67 bars, >15 -> beta-AR gate passes).
Post window: 2026-11-10..2026-12-04.
Event-date note: resignation news dripped out 11/8-11/10 (NT 10-Q: board
probe began Nov 8 on media reports); 11/11 +2.9% (rumour phase), 11/12
-4.3% carries the formal reaction.

Outputs printed + results/nvda_event_v2.json (primary = constrained).
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "nvda_event_v2.json")
DONOR_DIR = os.path.join(HERE, "..", "data", "nvda_watch", "donors")
CODES = {"usAMD.OQ": "AMD", "usAVGO.OQ": "AVGO", "usMU.OQ": "MU",
         "usMRVL.OQ": "MRVL", "usINTC.OQ": "INTC", "usTXN.OQ": "TXN",
         "usQQQ.OQ": "QQQ"}
EVENTS = {
    "2026-11-12": "Huang resigns (formal reaction)",
    "2026-11-20": "Board declines reinstatement",
    "2026-11-23": "Trump intervenes; reinstated",
    "2026-11-25": "S&P CreditWatch Negative",
    "2026-12-01": "House closed-door interview",
    "2026-12-03": "Senate Banking hearing",
    "2026-12-04": "NT 10-Q + transcript + OpenAI report",
}
PRE_END = pd.Timestamp("2026-11-07")
POST_START = pd.Timestamp("2026-11-10")
DONORS = ["AMD", "AVGO", "MU", "MRVL", "INTC", "TXN"]


def load_close(code):
    d = json.load(open(os.path.join(DONOR_DIR, code + ".json")))["data"][code]
    day = d.get("day") or d.get("qfqday")
    df = pd.DataFrame([r[:6] for r in day],
                      columns=["date", "open", "close", "high", "low", "vol"])
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = df["close"].astype(float)
    return df.set_index("date")["close"]


def fit_sc(X, y):
    """Constrained SC: non-negative weights summing to one."""
    def sse(w):
        return float(((y - X @ w) ** 2).sum())
    n = X.shape[1]
    r = minimize(sse, np.ones(n) / n, bounds=[(0, 1)] * n,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return r.x


def main():
    px = pd.DataFrame({v: load_close(k) for k, v in CODES.items()})
    px["NVDA"] = load_close("usNVDA.OQ")
    rets = px.pct_change().dropna(how="all")  # simple returns

    pre = rets.loc[:PRE_END]
    post = rets.loc[POST_START:]
    assert len(pre) > 15, "beta-AR gate: estimation window too short"

    # ── 1. beta-adjusted AR vs QQQ (consistent ddof, simple returns)
    n = len(pre)
    b = float(np.cov(pre["NVDA"], pre["QQQ"], ddof=1)[0, 1]
              / pre["QQQ"].var(ddof=1))
    ar_beta = post["NVDA"] - b * post["QQQ"]

    # ── 2. synthetic control, constrained (primary) + OLS (sensitivity)
    X, y = pre[DONORS].to_numpy(), pre["NVDA"].to_numpy()
    w = fit_sc(X, y)
    r2_pre = 1 - ((y - X @ w) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    ar_sc = pd.Series(post["NVDA"].to_numpy() - post[DONORS].to_numpy() @ w,
                      index=post.index)
    w_ols, *_ = np.linalg.lstsq(X, y, rcond=None)
    ar_sc_ols = pd.Series(post["NVDA"].to_numpy()
                          - post[DONORS].to_numpy() @ w_ols,
                          index=post.index)

    # ── 3. peer-relative AR (median of chip donors, simple returns)
    ar_peer = post["NVDA"] - post[DONORS].median(axis=1)

    # ── 4. in-space placebo: pre-window residuals from the SAME fit
    resid_pre = y - X @ w
    placebos = pd.Series(resid_pre, index=pre.index)
    mean_p, sd_p = float(placebos.mean()), float(placebos.std(ddof=1))

    ev, z_map = {}, {}
    for d, label in EVENTS.items():
        d = pd.Timestamp(d)
        if d not in post.index:
            continue
        a = float(ar_sc.loc[d])
        z = (a - mean_p) / sd_p
        rank_pct = float((placebos < a).mean())  # percentile of event AR
        z_map[str(d.date())] = z
        ev[str(d.date())] = {
            "event": label,
            "raw_pct": float(post.loc[d, "NVDA"]) * 100,
            "ar_beta_pct": float(ar_beta.loc[d]) * 100,
            "ar_sc_pct": a * 100,
            "ar_sc_ols_pct": float(ar_sc_ols.loc[d]) * 100,
            "ar_peer_pct": float(ar_peer.loc[d]) * 100,
            "placebo_z": z,
            "placebo_rank_pct": rank_pct,  # share of placebo days more extreme handled below
        }
    def compound(s):
        return float(((1 + s).prod() - 1) * 100)  # audit fix: simple returns compound, not sum

    res = {
        "method": "Goldsmith-Pinkham & Lyu (2025) synthetic-control event study, constrained SC primary",
        "returns": "simple (pct_change) -- audit fix v2.1; v2.0 mixed log",
        "beta_vs_qqq": b,
        "sc_weights_constrained": dict(zip(DONORS, w.round(4))),
        "sc_weights_ols_unconstrained": dict(zip(DONORS, w_ols.round(4))),
        "sc_pre_r2_constrained": float(r2_pre),
        "placebo": {"n_days": int(len(placebos)), "mean_pct": mean_p * 100,
                    "sd_pct": sd_p * 100},
        "events": ev,
        "cum_by_1204": {
            "raw_pct": compound(post["NVDA"]),
            "ar_beta_pct": compound(ar_beta),
            "ar_sc_pct": compound(ar_sc),
            "ar_sc_ols_pct": compound(ar_sc_ols),
            "ar_peer_pct": compound(ar_peer)},
        "caveats": [
            "Donors carry their own China exposure: 'company-specific' AR",
            "absorbs cross-firm differences in China beta; the OpenAI",
            "sector shock is common to donors and NVDA (properly stripped),",
            "but China-exposure mix differences are not.",
            "Two-sided rank p: 2*min(rank_pct, 1-rank_pct).",
        ],
        "data_note": "Tencent daily bars validated digit-exact vs 4-source snapshot (25 days)",
    }
    print(f"beta vs QQQ = {b:.3f} | SC pre-R2 (constr) = {r2_pre:.3f}")
    print("SC weights (constrained):", dict(zip(DONORS, w.round(3))))
    print(f"\n{'date':<12}{'event':<36}{'raw':>8}{'ARb':>8}{'AR_SC':>8}"
          f"{'AR_OLS':>8}{'ARpeer':>8}{'z':>7}{'rank%':>7}")
    for d, v in ev.items():
        rp = v["placebo_rank_pct"]
        two_p = 2 * min(rp, 1 - rp)
        print(f"{d:<12}{v['event']:<36}{v['raw_pct']:>8.2f}{v['ar_beta_pct']:>8.2f}"
              f"{v['ar_sc_pct']:>8.2f}{v['ar_sc_ols_pct']:>8.2f}"
              f"{v['ar_peer_pct']:>8.2f}{v['placebo_z']:>7.2f}{two_p:>7.2f}")
    c = res["cum_by_1204"]
    print(f"\ncum 11/10-12/4: raw {c['raw_pct']:+.1f}% | beta-AR {c['ar_beta_pct']:+.1f}% "
          f"| SC-AR {c['ar_sc_pct']:+.1f}% | peer-AR {c['ar_peer_pct']:+.1f}%")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print("written ->", OUT)


if __name__ == "__main__":
    main()
