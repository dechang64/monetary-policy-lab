"""Fund-level sensitivity battery (Reject response, must-do #7 remainder).

Three checks the referee asked for that need the fund-level panel:
  (1) Equal-weighted class flows     -- current aggregates are TNA-weighted
  (2) Fund-level flow bounding       -- raw / +-25% / +-50% of lagged TNA
  (3) Leave-top-5-fund-out           -- drop the 5 largest funds (avg TNA) per class

All on the OFFICIAL JK series, re-running both headline specs:
  H2: government-bond class flow ~ MP + CBI + controls        (HC1 + month-clustered)
  H1: pooled ladder  flow ~ MP + CBI + Risk x MP + Risk x CBI + controls (month-clustered)

Usage
  WRDS mode  (JupyterHub, has wrds + credentials):
      db = wrds.Connection()   # approve Duo push on your phone
      python fund_level_sensitivity.py --wrds
  Local mode (uses dumps produced by wrds_pull_p5_p19.py):
      python fund_level_sensitivity.py --local <dir_with_dumps>

Required files in <dir> for local mode:
  monthly_tna_ret_nav_dump.csv   (crsp_fundno, caldt, mret, mtna)
  fund_style_dump.csv            (crsp_fundno, begdt, enddt, crsp_obj_cd, lipper_class_name, lipper_obj_name)
  jk_shocks_meeting.csv          (date, mp_jk, cbi_jk)   <- copy from monetary-policy-lab/data/
  fomc_dataset_2006_latest.csv   (date, ...)             <- copy from monetary-policy-lab/results/

Output: fund_level_sensitivity.json (side-by-side with the TNA-weighted headline).
"""
import argparse, json, sys
import numpy as np, pandas as pd
import statsmodels.api as sm

RISK = {"government_bonds":1,"corporate_bonds":2,"real_assets":3,"large_cap_equity":4,
        "developed_market_equity":5,"emerging_market_equity":6,"small_cap_equity":7}
CONTROLS = ["log_tna", "flow_vol_12m"]
OBJ_CLASS = {"GBDI":"government_bonds","GDBD":"government_bonds","GMBD":"government_bonds",
 "CBDI":"corporate_bonds","CNVD":"corporate_bonds","CHYD":"corporate_bonds",
 "REIT":"real_assets","CMBD":"real_assets","EDYG":"large_cap_equity","EDCI":"large_cap_equity",
 "EDYD":"developed_market_equity","EDYF":"developed_market_equity",
 "EDYE":"emerging_market_equity","EDYS":"small_cap_equity","EDCM":"small_cap_equity",
 "EDYB":"small_cap_equity"}
def _s(v): return "" if pd.isna(v) else str(v)
def kw_class(row):
    lip = f"{_s(row['lipper_class_name'])} {_s(row['lipper_obj_name'])}".lower()
    for k, v in [("emerging","emerging_market_equity"),("small","small_cap_equity"),
                 ("real estate","real_assets"),("commodit","real_assets"),
                 ("precious","real_assets"),("gold","real_assets"),
                 ("government","government_bonds"),("treasury","government_bonds"),
                 ("high yield","corporate_bonds"),("corporate","corporate_bonds"),
                 ("international","developed_market_equity"),("global","developed_market_equity"),
                 ("large","large_cap_equity")]:
        if k in lip: return v
    return None

def load_fund_panel(arg):
    if arg.wrds:
        import wrds
        db = wrds.Connection()
        style = db.raw_sql("SELECT crsp_fundno, begdt, enddt, crsp_obj_cd, lipper_class_name, lipper_obj_name FROM crsp_q_mutualfunds.fund_style WHERE crsp_fundno IS NOT NULL")
        mret = db.raw_sql("SELECT crsp_fundno, caldt, mret, mtna FROM crsp_q_mutualfunds.monthly_tna_ret_nav WHERE caldt BETWEEN '2006-01-01' AND '2026-06-30' AND crsp_fundno IS NOT NULL")
        db.close()
    else:
        style = pd.read_csv(f"{arg.local}/fund_style_dump.csv")
        mret = pd.read_csv(f"{arg.local}/monthly_tna_ret_nav_dump.csv")
    style = style.copy(); mret = mret.copy()
    style["asset_class"] = style.apply(lambda r: OBJ_CLASS.get(_s(r["crsp_obj_cd"]).strip(), kw_class(r)), axis=1)
    sm_ = style[style["asset_class"].notna()]
    m = mret.merge(sm_[["crsp_fundno","begdt","enddt","asset_class"]], on="crsp_fundno", how="inner")
    m["caldt"] = pd.to_datetime(m["caldt"]); m["begdt"] = pd.to_datetime(m["begdt"]); m["enddt"] = pd.to_datetime(m["enddt"])
    m = m[(m["caldt"] >= m["begdt"]) & (m["caldt"] <= m["enddt"])].sort_values(["crsp_fundno","caldt"])
    # --- pipeline-matched continuity filter (flow_server_agg.py):
    # keep a fund-month only if the previous record for that fund is within 3
    # calendar months (first record dropped, like SQL's m.prev_month IS NOT NULL) ---
    m["prev_caldt"] = m.groupby("crsp_fundno")["caldt"].shift(1)
    gap = (m["caldt"].dt.to_period("M").astype(int) - m["prev_caldt"].dt.to_period("M").astype(int))
    m = m[(gap >= 1) & (gap <= 3)]
    m["mtna_lag"] = m.groupby("crsp_fundno")["mtna"].shift(1)
    m = m[m["mtna_lag"] > 0]
    m["mret"] = pd.to_numeric(m["mret"], errors="coerce")
    # fund-level dollar flow: mtna_t - mtna_{t-1} * (1 + mret_t), % of lagged TNA
    m["fund_flow_dollar"] = m["mtna"] - m["mtna_lag"] * (1 + m["mret"].fillna(0))
    m["fund_flow_pct"] = m["fund_flow_dollar"] / m["mtna_lag"]
    return m

def class_aggregate(fp, weight, bound=None, drop_top5=False):
    """Aggregate fund-level flows to class-months.
    weight: 'vw' (TNA) | 'ew'. bound: None | float (bounds |flow_pct| <= bound before aggregation).
    drop_top5: drop the 5 largest funds (mean lagged TNA) within each class."""
    d = fp.copy()
    if drop_top5:
        big = (d.groupby(["asset_class","crsp_fundno"])["mtna_lag"].mean()
                .reset_index().sort_values("mtna_lag", ascending=False)
                .groupby("asset_class").head(5))
        d = d.merge(big[["asset_class","crsp_fundno"]], on=["asset_class","crsp_fundno"],
                    how="left", indicator=True)
        d = d[d["_merge"] != "both"]
    if bound is not None:
        d["flow_used"] = d["fund_flow_pct"].clip(-bound, bound)
    else:
        d["flow_used"] = d["fund_flow_pct"]
    def agg(g):
        if weight == "ew":
            return pd.Series({"flow_pct": g["flow_used"].mean(), "tna_lag": g["mtna_lag"].sum(),
                              "n_funds": len(g)})
        return pd.Series({"flow_pct": (g["flow_used"]*g["mtna_lag"]).sum()/g["mtna_lag"].sum()
                          if g["mtna_lag"].sum() else np.nan,
                          "tna_lag": g["mtna_lag"].sum(), "n_funds": len(g)})
    return d.groupby(["asset_class","caldt"]).apply(agg, include_groups=False).reset_index()

def build_panels(agg_cls, jk, fomc):
    a = agg_cls.copy()
    a["month"] = pd.to_datetime(a["caldt"])
    a = a.sort_values(["asset_class","month"])
    a["log_tna"] = np.log(a["tna_lag"].where(a["tna_lag"] > 0))
    a["flow_vol_12m"] = a.groupby("asset_class")["flow_pct"].transform(lambda s: s.rolling(12, min_periods=6).std())
    out = {}
    for w, off in [("same",0), ("post",1)]:
        d = a.copy()
        d["key"] = (d["month"] - pd.DateOffset(months=off)).dt.to_period("M")
        # fomc already carries mp_jk/cbi_jk (merged in main); do not re-merge (suffix collision)
        fm = fomc.copy()
        fm["key"] = fm["date"].dt.to_period("M")
        p = d.merge(fm[["key","mp_jk","cbi_jk"]], on="key", how="inner")
        p["flow"] = p["flow_pct"]*100
        p["risk"] = p["asset_class"].map(RISK)
        p["month_id"] = p["key"].astype(str)
        p["risk_x_mp"], p["risk_x_cbi"] = p["risk"]*p["mp_jk"], p["risk"]*p["cbi_jk"]
        out[w] = p.dropna(subset=["flow","mp_jk","cbi_jk","risk_x_cbi"]+CONTROLS)
    return out

def fit(pan, xs, y="flow", groups="month_id", hc1=True):
    r = sm.OLS(pan[y], sm.add_constant(pan[xs])).fit(
        cov_type="cluster", cov_kwds={"groups": pan[groups]})
    res = {"beta": round(float(r.params[xs[-1]]),3), "cluster_se": round(float(r.bse[xs[-1]]),3),
           "cluster_p": round(float(r.pvalues[xs[-1]]),4), "n": int(r.nobs)}
    if hc1:
        r1 = sm.OLS(pan[y], sm.add_constant(pan[xs])).fit(cov_type="HC1")
        res["hc1_se"] = round(float(r1.bse[xs[-1]]),3)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wrds", action="store_true")
    ap.add_argument("--local", metavar="DIR")
    # Jupyter kernels pass "-f <connection.json>" to ipykernel_launcher; ignore extras
    arg, _unknown = ap.parse_known_args()
    if not (arg.wrds or arg.local):
        ap.error("need --wrds or --local DIR")
    fp = load_fund_panel(arg)
    jk = pd.read_csv(f"{arg.local}/jk_shocks_meeting.csv" if arg.local else "jk_shocks_meeting.csv",
                     parse_dates=["date"])
    fomc = pd.read_csv(f"{arg.local}/fomc_dataset_2006_latest.csv" if arg.local else "fomc_dataset_2006_latest.csv",
                       parse_dates=["date"]).merge(jk[["date","mp_jk","cbi_jk"]], on="date", how="inner").dropna(subset=["mp_jk","cbi_jk"])

    H2_X = ["mp_jk","cbi_jk"] + CONTROLS
    H1_X = ["mp_jk","cbi_jk","risk_x_mp","risk_x_cbi"] + CONTROLS
    out = {"meta": {"mode": "wrds" if arg.wrds else "local",
                    "note": "Fund-level sensitivity battery on the official JK series, pipeline-matched: 3-month continuity filter and fund-level +-50% default cap mirror flow_server_agg.py (v8). pipeline_matched_vw_50pct should reproduce the paper's H1/H2; other variants are the referee-requested sensitivity checks (equal weighting, tighter cap, top-5-fund exclusion). H2 = gov-bond class flow on MP/CBI (HC1 + month-clustered); H1 = pooled ladder with Risk x shock interactions (month-clustered). fund-level flow = mtna_t - mtna_{t-1}*(1+mret_t)."}}

    variants = [
        ("pipeline_matched_vw_50pct",    dict(weight="vw", bound=0.50,  drop_top5=False)),
        ("vw_raw_no_bound",              dict(weight="vw", bound=None,  drop_top5=False)),
        ("equal_weighted_capped_50pct",  dict(weight="ew", bound=0.50,  drop_top5=False)),
        ("equal_weighted_capped_25pct",  dict(weight="ew", bound=0.25,  drop_top5=False)),
        ("vw_capped_drop_top5_funds",    dict(weight="vw", bound=0.50,  drop_top5=True)),
        ("ew_capped_drop_top5_funds",    dict(weight="ew", bound=0.50,  drop_top5=True)),
    ]
    for name, kw in variants:
        agg = class_aggregate(fp, **kw)
        pans = build_panels(agg, jk, fomc)
        g = pans["same"][pans["same"]["asset_class"]=="government_bonds"]
        v = {"H2_gov_cbi_same": fit(g, H2_X), "H2_gov_cbi_post": fit(pans["post"][pans["post"]["asset_class"]=="government_bonds"], H2_X),
             "H1_ladder_same": fit(pans["same"], H1_X), "H1_ladder_post": fit(pans["post"], H1_X)}
        out[name] = v
        print(f"[{name}] H2 gov same {v['H2_gov_cbi_same']} | H1 ladder same {v['H1_ladder_same']}")

    json.dump(out, open("fund_level_sensitivity.json","w"), indent=1)
    print("written fund_level_sensitivity.json")

if __name__ == "__main__":
    main()
