"""Reproduce the paper's H1 ladder +5.28 from the v8 pipeline, then diff my
fund_level_sensitivity aggregation against flows_by_class_month_v8 layer by layer."""
import sys, os
import numpy as np, pandas as pd

ROOT = "/home/z/my-project/monetary-policy-lab"
sys.path.insert(0, os.path.join(ROOT, "direction2"))
import robustness_tests as RT  # noqa

# --- 1. reproduce headline ---
fomc = RT.load_fomc()
jk = pd.read_csv(RT.JK_FILE)
jk["date"] = pd.to_datetime(jk["date"]).dt.normalize()
jk = jk.set_index("date")[["mp_jk", "cbi_jk"]]
fomc_off = fomc.join(jk, how="left")
fomc_off["mp_shock"], fomc_off["cbi_shock"] = fomc_off["mp_jk"], fomc_off["cbi_jk"]

agg = RT.load_flows()
p = RT.panel(agg, fomc_off, "same")
r = RT.ols(p, "flow", RT.H5_X, "cluster", "month_id")
print("REPRO H1 ladder same  risk_x_cbi:", {k: round(float(r["risk_x_cbi"][k]), 4) for k in ("beta", "p", "t") if k in r["risk_x_cbi"]})
print("  n =", int(r["n"]))
print("  n classes:", p["asset_class"].nunique(), "n months:", p["month_id"].nunique())

# --- 2. my aggregation on the same panel data: class-level diff ---
sys.path.insert(0, os.path.join(ROOT, "wrds_pull"))
import fund_level_sensitivity as F

# my class-month aggregate (pipeline-matched variant) from the local dump
arg = type("A", (), {})(); arg.wrds = False; arg.local = os.path.join(ROOT, "wrds_pull")
# fund dumps may not exist locally -> check
dump = os.path.join(ROOT, "wrds_out", "monthly_tna_ret_nav_dump.csv")
if not os.path.exists(dump):
    print("\nno local fund dump; comparing only shock/panel layer instead")
else:
    fp = F.load_fund_panel(arg)
    mine = F.class_aggregate(fp, weight="vw", bound=0.5)

v8 = agg[["asset_class", "month", "dollar_flow", "tna_lag", "n_funds"]].copy()
print("\nv8 class-month rows:", len(v8))
if os.path.exists(dump):
    mine2 = mine.rename(columns={"caldt": "month"})
    m = v8.merge(mine2[["asset_class", "month", "flow_pct"]], on=["asset_class", "month"], how="inner")
    # v8 implied pct
    v8p = (m["dollar_flow"] / m["tna_lag"])
    print("matched class-months:", len(m))
    print("corr(v8 pct, mine pct):", v8p.corr(m["flow_pct"]).round(3))
    print("std v8:", v8p.std().round(5), "std mine:", m["flow_pct"].std().round(5))
    print("mean v8:", v8p.mean().round(6), "mean mine:", m["flow_pct"].mean().round(6))
    d = (v8p - m["flow_pct"]).abs()
    print("worst 5 diffs:")
    idx = d.nlargest(5).index
    print(m.loc[idx, ["asset_class", "month"]].assign(v8=v8p[idx].values, mine=m.loc[idx, "flow_pct"].values).to_string())
