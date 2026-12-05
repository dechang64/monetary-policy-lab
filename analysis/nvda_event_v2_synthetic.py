# -*- coding: utf-8 -*-
"""NVDA event study v2: causal-inference upgrade per Goldsmith-Pinkham & Lyu (2025).

Why: our v1 raw-return event study is exactly the configuration where
standard abnormal-return estimators are inconsistent (G-P & Lyu 2025,
arXiv 2511.15123): (i) volatile period, (ii) event timing correlated with
market conditions (governance crisis overlaps the AI-trade selloff).
Their fix: a synthetic control -- a replicating portfolio of donor
securities matched on the pre-event window -- without imposing a factor
structure.

Data: Tencent ifzq.gtimg.cn daily bars (validated digit-exact against
our 4-source snapshot, 25 overlap days, max diff $0.00; Yahoo is
geo-blocked from this egress, stooq serves a JS challenge).
Donor pool: AMD, AVGO, MU, MRVL, INTC, TXN (chip peers).
Pre window: 2026-08-03..2026-11-07 (67 bars, >15 -> beta-AR gate passes).
Post window: 2026-11-10..2026-12-04.

Outputs printed + results/nvda_event_v2.json.
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "nvda_event_v2.json")
DONOR_DIR = os.path.join(HERE, "..", "data", "nvda_watch", "donors")
CODES = {"usAMD.OQ": "AMD", "usAVGO.OQ": "AVGO", "usMU.OQ": "MU",
         "usMRVL.OQ": "MRVL", "usINTC.OQ": "INTC", "usTXN.OQ": "TXN",
         "usQQQ.OQ": "QQQ"}
EVENTS = {
    "2026-11-12": "Huang resigns",
    "2026-11-20": "Board declines reinstatement",
    "2026-11-23": "Trump intervenes; reinstated",
    "2026-11-25": "S&P CreditWatch Negative",
    "2026-12-01": "House closed-door interview",
    "2026-12-03": "Senate Banking hearing",
    "2026-12-04": "NT 10-Q + transcript + OpenAI report",
}
PRE_END = pd.Timestamp("2026-11-07")
POST_START = pd.Timestamp("2026-11-10")


def load_close(code):
    d = json.load(open(os.path.join(DONOR_DIR, code + ".json")))["data"][code]
    day = d.get("day") or d.get("qfqday")
    df = pd.DataFrame([r[:6] for r in day],
                      columns=["date", "open", "close", "high", "low", "vol"])
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = df["close"].astype(float)
    return df.set_index("date")["close"]


def main():
    px = pd.DataFrame({v: load_close(k) for k, v in CODES.items()})
    px["NVDA"] = load_close("usNVDA.OQ")
    rets = np.log(px / px.shift(1)).dropna(how="all")

    pre = rets.loc[:PRE_END]
    post = rets.loc[POST_START:]
    assert len(pre) > 15, "beta-AR gate: estimation window too short"

    # ── 1. beta-adjusted AR vs QQQ (v1 method, now with a real est window)
    b = float(np.cov(pre["NVDA"], pre["QQQ"])[0, 1] / np.var(pre["QQQ"]))
    ar_beta = post["NVDA"] - b * post["QQQ"]
    car_beta = ar_beta.cumsum()

    # ── 2. synthetic control: OLS weights on donor returns, pre window
    donors = [c for c in CODES.values() if c != "QQQ"]
    X = pre[donors].to_numpy()
    y = pre["NVDA"].to_numpy()
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    synth_pre = X @ w
    r2_pre = 1 - ((y - synth_pre) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    Xp = post[donors].to_numpy()
    synth_post = Xp @ w
    ar_sc = post["NVDA"].to_numpy() - synth_post
    car_sc = pd.Series(ar_sc, index=post.index).cumsum()

    # ── 3. peer-relative AR (median of chip donors)
    ar_peer = post["NVDA"] - post[donors].median(axis=1)
    car_peer = ar_peer.cumsum()

    ev = {}
    for d, label in EVENTS.items():
        d = pd.Timestamp(d)
        if d not in post.index:
            continue
        ev[str(d.date())] = {
            "event": label, "raw_pct": float(post.loc[d, "NVDA"]) * 100,
            "ar_beta_pct": float(ar_beta.loc[d]) * 100, "ar_sc_pct": float(ar_sc[post.index.get_loc(d)]) * 100,
            "ar_peer_pct": float(ar_peer.loc[d]) * 100,
        }
    res = {
        "method": "Goldsmith-Pinkham & Lyu (2025) synthetic-control event study",
        "beta_vs_qqq": b, "sc_weights": dict(zip(donors, w.round(4))),
        "sc_pre_r2": float(r2_pre),
        "cum_by_1204": {
            "raw_pct": float(post["NVDA"].sum()) * 100, "ar_beta_pct": float(car_beta.iloc[-1]) * 100,
            "ar_sc_pct": float(car_sc.iloc[-1]) * 100, "ar_peer_pct": float(car_peer.iloc[-1]) * 100},
        "events": ev,
        "data_note": "Tencent daily bars validated digit-exact vs 4-source snapshot (25 days)",
    }
    print(f"beta vs QQQ = {b:.3f} | SC pre-R2 = {r2_pre:.3f}")
    print("SC weights:", dict(zip(donors, w.round(3))))
    print(f"\n{'date':<12}{'event':<38}{'raw':>8}{'AR_beta':>9}{'AR_SC':>9}{'AR_peer':>9}")
    for d, v in ev.items():
        print(f"{d:<12}{v['event']:<38}{v['raw_pct']:>8.2f}{v['ar_beta_pct']:>9.2f}"
              f"{v['ar_sc_pct']:>9.2f}{v['ar_peer_pct']:>9.2f}")
    c = res["cum_by_1204"]
    print(f"\ncum 11/10-12/4: raw {c['raw_pct']:+.1f}% | beta-AR {c['ar_beta_pct']:+.1f}% "
          f"| SC-AR {c['ar_sc_pct']:+.1f}% | peer-AR {c['ar_peer_pct']:+.1f}%")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print("written ->", OUT)


if __name__ == "__main__":
    main()
