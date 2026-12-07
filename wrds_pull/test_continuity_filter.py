"""Unit test for the continuity filter in fund_level_sensitivity.load_fund_panel."""
import numpy as np, pandas as pd

# Build a panel: fund A continuous (gap=1), fund B skips 2 months (gap=3, kept),
# fund C skips 4 months (gap=5, dropped), fund D has duplicate same-month rows
dates = pd.date_range('2020-01-31', periods=6, freq='ME')
rows = []
for f, gaps in [('A', [1,1,1,1,1]), ('B', [1,3,1,1,1]), ('C', [1,1,5,1,1]), ('D', [1,0,1,1,1])]:
    cur = pd.Timestamp('2020-01-31')
    for g in gaps:
        cur = cur + pd.DateOffset(months=g)
        rows.append({'crsp_fundno': f, 'caldt': cur, 'mret': 0.01, 'mtna': 100.0})
fp = pd.DataFrame(rows)

# replicate load_fund_panel's filter block
fp = fp.sort_values(["crsp_fundno","caldt"])
fp["prev_caldt"] = fp.groupby("crsp_fundno")["caldt"].shift(1)
gap = (fp["caldt"].dt.to_period("M").astype(int) - fp["prev_caldt"].dt.to_period("M").astype(int))
out = fp[(gap >= 1) & (gap <= 3)]

# expectations (SQL semantics: gap = calendar-month diff, keep if 1 <= gap <= 3):
# A keeps 4 (5 rows, first dropped), B keeps 4 (gap=3 row KEPT like SQL's <= 3 months),
# C drops the row after the 5-month gap (keeps 3), D drops same-month duplicate (gap=0)
print(out.groupby("crsp_fundno").size().to_dict())
assert out.groupby("crsp_fundno").size().to_dict() == {'A': 4, 'B': 4, 'C': 3, 'D': 3}, "filter logic wrong"
print("continuity filter OK: A4 B4 C3 D3 (first row dropped; gap 3 kept = SQL <= 3mo; gap 5 dropped; same-month dupes dropped)")
