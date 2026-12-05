# -*- coding: utf-8 -*-
"""NVDA hearing-week event returns (12/1-12/3), computed from the lab's
snapshot CSV (single source of truth). Closes web-verified 2026-12-04:

- 11/30 152.55  investing.com + stockanalysis.com (both +1.37% vs 11/27;
                the prior CSV value 150.22 was an intraday mis-capture)
- 12/01 156.67  investing.com table; financefeeds "Tuesday's $156.67"
- 12/02 151.72  investing.com table; financefeeds "Wednesday's close of
                $151.72, down 3.2%, range $149.22-$153.43"
- 12/03 150.57  investing.com "Dec 03, 2026 150.57" (range 146.10-152.33);
                Barron's close ticker -0.76% (151.72*0.9924 = 150.57)

Run: python analysis/nvda_event_calc_20261203.py
"""
import os

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(BASE, "data", "nvda_watch", "snapshot_prices.csv")
df = pd.read_csv(CSV, parse_dates=["date"]).set_index("date")["close"]

# sanity: published daily % changes (investing.com) must match to 0.02pp
published = {  # date -> (close, change%) per investing.com / financefeeds
    "2026-11-23": (165.05, 31.48), "2026-11-24": (155.38, -5.86),
    "2026-11-27": (150.49, 0.80), "2026-11-30": (152.55, 1.37),
    "2026-12-01": (156.67, 2.70), "2026-12-02": (151.72, -3.16),
    "2026-12-03": (150.57, -0.76), "2026-12-04": (138.81, -7.80),
}
print("== closes vs published (investing.com) ==")
for d, (c, pct) in published.items():
    assert df.loc[d] == c, f"{d}: CSV {df.loc[d]} != published {c}"
    ret = df.pct_change().loc[d] * 100
    flag = "OK" if abs(ret - pct) < 0.02 else "MISMATCH"
    print(f"{d}  close {c:7.2f}  CSV ret {ret:+6.2f}%  "
          f"published {pct:+6.2f}%  {flag}")

ev = {
    "11/23 Trump intervenes; reinstated": "2026-11-23",
    "11/24 Congress pushback (Schumer)": "2026-11-24",
    "12/01 House closed-door interviews": "2026-12-01",
    "12/02 GC Tim Teter interviewed": "2026-12-02",
    "12/03 Senate Banking hearing": "2026-12-03",
}
print("\n== event-day raw returns ==")
for label, d in ev.items():
    print(f"{label:36s} {df.pct_change().loc[d]*100:+6.2f}%  "
          f"(close {df.loc[d]:.2f})")

r = df.pct_change()
print("\n== hearing-window aggregates ==")
print(f"12/1->12/3 cumulative: "
      f"{(df['2026-12-03']/df['2026-11-30']-1)*100:+.2f}%")
print(f"vs 11/23 reinstatement close 165.05: "
      f"{(df['2026-12-03']/165.05-1)*100:+.2f}%")
rebound = 165.05 - 125.53
giveback = 165.05 - df["2026-12-03"]
print(f"rebound given back since 11/23: {giveback/rebound*100:.0f}% "
      f"of the +39.52 rebound")
print(f"off 11/20 low 125.53: {(df['2026-12-03']/125.53-1)*100:+.1f}%")
print(f"off window peak 202.06 (11/2): "
      f"{(df['2026-12-03']/202.06-1)*100:+.1f}%")

# estimation-window check for the lab's beta method (nvda_watch.py gate:
# LIVE AR needs >15 pre-11/12 bars; snapshot only has 9 -> AR stays off)
est = r.loc[r.index < "2026-11-12"]
print(f"\npre-11/12 bars in snapshot: {len(est)} "
      f"(lab AR gate is >15 -> beta-adjusted AR stays disabled in SNAPSHOT "
      f"mode; Cloud LIVE computes it from full yfinance history)")
