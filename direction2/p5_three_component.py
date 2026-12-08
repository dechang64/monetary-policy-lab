# -*- coding: utf-8 -*-
"""p5_three_component.py -- Review-1208 item 8: approximate JK (2025)
three-component decomposition (MP / FRN / CBI).

Method (approximation, honestly labelled):
  1. Bauer-Swanson predictability: regress the official combined surprise
     (pc1 = MP_pm + CBI_pm) on the subset of BS predictors we can construct
     from local data (CPI 6m change, Baa yield 3m change, SPF forecast
     revisions for unemployment/CPI/GDP, 3m yield-slope change where
     available 2022+). FIT = predicted part (FRN proxy, following JK 2025's
     identification of FRN with the predictable component);
     RES = residual (MP proxy).
  2. CBI orth: official CBI_pm residualized on FIT.
  3. Re-run the flows headline (gov-bond CBI same/post, pooled ladder)
     adding FIT as a control. If the CBI response survives, FRN
     contamination does not explain it.

Caveats stated in output: (a) predictor set is a subset (missing payroll
surprise, BBK index, commodity prices, yield skewness, shadow rate);
(b) SPF forecast revisions proxy the news terms; (c) official FRN series
not yet published (repo verified 2026-09: two components only); the
approximation follows JK 2025 slides (Banca d'Italia, 2025-11-19).

Output: direction2/flow_rerun_output_v8/p5_three_component.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import robustness_tests as RT

OUT = os.path.join(HERE, "flow_rerun_output_v8", "p5_three_component.json")

# ── load shocks ──
t = pd.read_csv(f"{ROOT}/data/jk_official/jkshocks_update_fed-main/shocks_fed_jk_t.csv") \
    if os.path.exists(f"{ROOT}/data/jk_official/jkshocks_update_fed-main/shocks_fed_jk_t.csv") \
    else pd.read_csv(f"{ROOT}/data/jk_shocks_meeting.csv", parse_dates=["date"])
if "start" in t.columns:
    t["date"] = pd.to_datetime(t["start"]).dt.normalize()
    t = t.drop_duplicates(subset="date", keep="first")
    t = t.set_index("date")[["pc1", "MP_pm", "CBI_pm", "SP500"]]
else:
    t = t.set_index("date")
    t["pc1"] = t["mp_jk"] + t["cbi_jk"]
    t["MP_pm"], t["CBI_pm"] = t["mp_jk"], t["cbi_jk"]

# ── predictors ──
fomc = RT.load_fomc(drop_no_return=False).reset_index()
df = fomc.merge(t[["pc1", "MP_pm", "CBI_pm"]], left_on="date", right_index=True, how="left")
df = df.set_index("date")

# CPI 6m change (headline; BS use core) -- monthly, ffill to meeting days
cpi = pd.read_csv(f"{ROOT}/data/fred_cache/CPIAUCSL.csv", parse_dates=["observation_date"]).set_index("observation_date")["CPIAUCSL"]
cpi6 = (np.log(cpi).diff(6) * 100).resample("D").ffill()
df["cpi_6m"] = cpi6.reindex(df.index)
# Baa yield 3m change -- monthly, ffill
baa = pd.read_csv(f"{ROOT}/data/fred_cache/BAA.csv", parse_dates=["observation_date"]).set_index("observation_date")["BAA"]
df["baa_3m"] = baa.diff(3).resample("D").ffill().reindex(df.index)
# SPF forecast revisions (one-quarter change in the median forecast) as weak
# proxies of the public-news terms -- map meeting date to quarter, ffill
for name, fn in [("unemp", "Median_UNEMP_Level.xlsx"), ("cpi", "Median_CPI_Level.xlsx"), ("rgdp", "Median_RGDP_Growth.xlsx")]:
    spf = pd.read_excel(f"{ROOT}/data/spf/{fn}")
    spf["qdate"] = pd.PeriodIndex(
        spf["YEAR"].astype(int).astype(str) + "Q" + spf["QUARTER"].astype(int).astype(str), freq="Q")
    spf = spf.sort_values("qdate")
    col = [c for c in spf.columns if c.endswith("4")][0]  # current-year median
    rev = spf.set_index("qdate")[col].diff(1)
    qmap = df.index.to_period("Q")
    df[f"spf_{name}_rev"] = pd.Series(rev.values, index=rev.index).reindex(qmap).values
    df[f"spf_{name}_rev"] = df[f"spf_{name}_rev"].ffill(limit=2)  # carry last revision up to 2 quarters
# yield-curve slope 3m change (DGS10-DGS3MO; available 2022+ only) -- daily, asof
d10 = pd.read_csv(f"{ROOT}/data/dgs10_recent.csv", parse_dates=["observation_date"]).set_index("observation_date")["DGS10"]
d3 = pd.read_csv(f"{ROOT}/data/dgs3mo_recent.csv", parse_dates=["observation_date"]).set_index("observation_date")["DGS3MO"]
slope3 = (d10 - d3).diff(63)
df["slope_3m"] = slope3.reindex(df.index, method="ffill", limit=45)

PRED = ["cpi_6m", "baa_3m", "spf_unemp_rev", "spf_cpi_rev", "spf_rgdp_rev"]
SUB = df[["pc1", "MP_pm", "CBI_pm"] + PRED].dropna()
print("predictor coverage:", {p: int(df[p].notna().sum()) for p in PRED})
n_full, n_sub = len(df.dropna(subset=["pc1"])), len(SUB)

# ── Step 1: predictability regression (MPS ~ predictors) ──
Xd = np.column_stack([np.ones(len(SUB))] + [SUB[p] for p in PRED])
y = SUB["pc1"].values
b, res, *_ = np.linalg.lstsq(Xd, y, rcond=None)
fit = Xd @ b
resid = y - fit
XtXi = np.linalg.inv(Xd.T @ Xd)
se = np.sqrt(np.diag(XtXi) * (resid @ resid) / (len(y) - Xd.shape[1]))
r2 = 1 - (resid @ resid) / ((y - y.mean()) ** 2).sum()

pred_report = {"n": int(len(y)), "r2": round(float(r2), 4),
               "coefs": {c: {"beta": round(float(b[i]), 5), "t": round(float(b[i] / se[i]), 2)}
                         for i, c in enumerate(["const"] + PRED)}}
print("BS predictability (MPS ~ predictors):", json.dumps(pred_report))

# ── Step 2: attach FIT/RES to the meeting file ──
fit_s = pd.Series(fit, index=SUB.index, name="fit_frn")
res_s = pd.Series(resid, index=SUB.index, name="res_mp")
df = df.join(fit_s).join(res_s)
df["fit_frn"] = df["fit_frn"].fillna(0.0)  # meetings w/o predictors: FRN proxy = 0
# CBI orth on FIT
sub2 = df[["CBI_pm", "fit_frn"]].dropna()
Xc = np.column_stack([np.ones(len(sub2)), sub2["fit_frn"]])
bc, *_ = np.linalg.lstsq(Xc, sub2["CBI_pm"], rcond=None)
df["cbi_orth"] = df["CBI_pm"] - (bc[0] + bc[1] * df["fit_frn"])
corr_frn_cbi = float(df[["fit_frn", "CBI_pm"]].dropna().corr().iloc[0, 1])

# ── Step 3: flows headline with FIT control ──
# use the OFFICIAL JK components as the shock series (panel reads *_shock)
df["mp_shock"] = df["MP_pm"]
df["cbi_shock"] = df["CBI_pm"]
fomc_df = df.reset_index().set_index("date")
agg = RT.load_flows(os.path.join(HERE, "flow_rerun_output_v8", "flows_by_class_month_v8.csv"),
                    by=("asset_class",))

def run_spec(window, controls, classes=None):
    p = RT.panel(agg, fomc_df, window)
    if classes:
        p = p[p["asset_class"].isin(classes)]
    xs = RT.H4_X + controls
    out = {}
    # pooled ladder
    f = RT.ols(p, "flow", RT.H5_X + controls, "cluster", "month_id")
    out["ladder_rxc"] = dict(f["risk_x_cbi"])
    # gov bonds
    gov = p[p["asset_class"] == "government_bonds"]
    fx = RT.ols(gov, "flow", RT.H4_X + controls, "hc1")
    out["gov_cbi"] = dict(fx["cbi_shock"])
    out["n"] = int(f.n)
    return out

results = {"meta": {"n_meetings_with_predictors": int(n_sub), "n_meetings_total": int(n_full),
                    "predictors": PRED,
                    "frn_cbi_corr": round(corr_frn_cbi, 3),
                    "predictability": pred_report,
                    "caveats": [
                        "predictor subset: missing payroll surprise, BBK index, commodity prices, yield skewness, shadow rate",
                        "SPF forecast revisions proxy the public-news terms (not true announcement surprises)",
                        "official three-component series not published (repo verified 2026-09: two components only)",
                        "meetings without predictors: FIT=0 (FRN proxy uninformative there)"]}}
for w in ("same", "post"):
    base = run_spec(w, [])
    cont = run_spec(w, ["fit_frn"])
    results[w] = {"no_control": base, "fit_control": cont}
    print(f"{w}: ladder {base['ladder_rxc']['beta']:+.2f} (p {base['ladder_rxc']['p']:.3f}) -> "
          f"with FIT control {cont['ladder_rxc']['beta']:+.2f} (p {cont['ladder_rxc']['p']:.3f}); "
          f"gov {base['gov_cbi']['beta']:+.1f} (p {base['gov_cbi']['p']:.3f}) -> "
          f"{cont['gov_cbi']['beta']:+.1f} (p {cont['gov_cbi']['p']:.3f})")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(results, open(OUT, "w"), indent=1, default=float)
print("saved:", OUT)
