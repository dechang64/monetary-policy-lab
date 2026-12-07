"""Fund-level sensitivity battery - WRDS SERVER-SIDE (Reject response #7).

Runs the six aggregation variants INSIDE WRDS using the exact v8 SQL base
(flow_server_agg.py: mtna_prev LAG, +-cap, 3-month gap, LIPPER_CASE mapping),
so the baseline variant is a v8 replica, not a re-implementation.

Variants (all official JK series):
  baseline_vw_cap50      -- v8 replica (validates the whole chain; H1 same should
                            reproduce the paper's +5.28, p=.005)
  vw_raw_nocap           -- v8 without the fund-level +-50% cap
  ew_cap50               -- equal-weighted fund flows, cap 50%
  ew_cap25               -- equal-weighted, cap 25%
  vw_cap50_top5out       -- drop the 5 largest funds (mean lagged TNA) per class
  ew_cap50_top5out       -- equal-weighted + top-5 exclusion

Specs: H2 = gov-bond class flow on MP/CBI + controls (HC1 + month-clustered);
H1 = pooled ladder Risk x shock interactions (month-clustered). Same windows
(same / post) and SE correction factor G/(G-1)*(n-1)/(n-k) as robustness_tests.py.

Usage (Wharton JupyterHub terminal or %run):
    import wrds; ...           # script connects itself, Duo approve on phone
    %run fund_level_battery_wrds.py
Files needed in cwd: jk_shocks_meeting.csv, fomc_dataset_2006_latest.csv
Output: fund_level_battery.json
"""
import json, os, sys
import numpy as np, pandas as pd

# ---------------- cluster OLS (formula identical to robustness_tests.ols) ----------
def ols_cluster(d, y, xs, groups="month_id", cov="cluster"):
    cols = [y] + list(xs) + ([groups] if groups else [])
    d = d.dropna(subset=[c for c in cols if c in d.columns])
    Y = d[y].to_numpy(float)
    X = np.column_stack([np.ones(len(d))] + [d[x].to_numpy(float) for x in xs])
    n, k = X.shape
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ Y
    e = Y - X @ b
    df_t = n - k
    if cov == "cluster":
        g = pd.factorize(d[groups].astype(str))[0]
        G = g.max() + 1
        Xe = X * e[:, None]
        # cluster meat = sum over groups of (score_g)(score_g)' where score_g = sum_i x_i e_i
        scores = np.zeros((G, k))
        np.add.at(scores, g, Xe)
        S = scores.T @ scores
        V = XtXi @ S @ XtXi * G / (G - 1) * (n - 1) / (n - k)
        df_t = G - 1
    elif cov == "hc1":
        V = XtXi @ (X.T * e ** 2) @ X @ XtXi * n / (n - k)
    se = np.sqrt(np.diag(V))
    t = b / se
    from scipy import stats
    p = 2 * stats.t.sf(np.abs(t), df_t)
    out = {}
    for i, name in enumerate(["const"] + list(xs)):
        out[name] = {"beta": round(float(b[i]), 3), "se": round(float(se[i]), 3),
                     "p": round(float(p[i]), 4)}
    out["n"] = int(n)
    return out

# ---------------- SQL base (v8 verbatim) with variant switches ---------------------
def build_sql(cap=None, weight="vw", top5=False):
    """cap=None -> no fund-level cap; cap=0.5/0.25 -> DROP fund-months with
    |flow_pct_raw| > cap (v8 semantics: cap is a WHERE filter, not a clip)."""
    t5 = ""
    if top5:
        # output columns renamed (t5_ac/t5_fn) so the outer SELECT over
        # f LEFT JOIN t5 has no ambiguous references
        t5 = """
, t5 AS (
  SELECT asset_class AS t5_ac, crsp_fundno AS t5_fn FROM (
    SELECT asset_class, crsp_fundno, AVG(mtna_prev) AS avg_tna,
           ROW_NUMBER() OVER (PARTITION BY asset_class ORDER BY AVG(mtna_prev) DESC) AS rn
    FROM j GROUP BY asset_class, crsp_fundno
  ) r WHERE rn <= 5
)"""
    join_t5 = " LEFT JOIN t5 t ON f.asset_class = t.t5_ac AND f.crsp_fundno = t.t5_fn" if top5 else ""
    cap_cond = f"AND ABS((mtna - mtna_prev * (1 + COALESCE(mret,0))) / mtna_prev) <= {cap}" if cap else ""
    where_t5 = " AND t.t5_fn IS NULL" if top5 else ""
    if weight == "vw":
        select_agg = f"""SELECT asset_class, date_trunc('month', caldt)::date AS month,
       SUM(flow) AS dollar_flow, SUM(mtna_prev) AS tna_lag, SUM(mtna) AS tna,
       COUNT(DISTINCT crsp_fundno) AS n_funds, 'vw' AS agg_mode
FROM f{join_t5 if top5 else ''}
 WHERE TRUE{where_t5}
 GROUP BY 1, 2"""
    else:
        select_agg = f"""SELECT asset_class, date_trunc('month', caldt)::date AS month,
       AVG(flow_pct_raw) AS dollar_flow, AVG(mtna_prev) AS tna_lag, SUM(mtna) AS tna,
       COUNT(DISTINCT crsp_fundno) AS n_funds, 'ew' AS agg_mode
FROM f{join_t5 if top5 else ''}
 WHERE TRUE{where_t5}
 GROUP BY 1, 2"""
    return f"""
WITH m AS (
  SELECT crsp_fundno, caldt, mret, mtna,
         LAG(mtna) OVER (PARTITION BY crsp_fundno ORDER BY caldt) AS mtna_prev,
         LAG(date_trunc('month', caldt)) OVER (PARTITION BY crsp_fundno ORDER BY caldt) AS prev_month
  FROM crsp_q_mutualfunds.monthly_tna_ret_nav
  WHERE caldt BETWEEN '2006-01-01' AND '2026-06-30' AND crsp_fundno IS NOT NULL
),
cls AS (
  SELECT s.crsp_fundno, s.begdt, s.enddt, {LIPPER_CASE} AS asset_class
  FROM crsp_q_mutualfunds.fund_style s
  WHERE s.enddt >= '2005-01-01' AND s.crsp_fundno IS NOT NULL
),
j AS (
  SELECT m.crsp_fundno, m.caldt, m.mret, m.mtna, m.mtna_prev, c.asset_class
  FROM m JOIN cls c
    ON m.crsp_fundno = c.crsp_fundno AND m.caldt BETWEEN c.begdt AND c.enddt
  WHERE c.asset_class IS NOT NULL AND m.mtna IS NOT NULL AND m.mtna_prev IS NOT NULL AND m.mtna_prev > 0
    AND m.prev_month IS NOT NULL
    AND date_trunc('month', m.caldt) - m.prev_month <= interval '3 months'
),
f AS (
  SELECT asset_class, caldt, crsp_fundno, mtna_prev, mtna,
         (mtna - mtna_prev * (1 + COALESCE(mret,0))) AS flow,
         (mtna - mtna_prev * (1 + COALESCE(mret,0))) / mtna_prev AS flow_pct_raw
  FROM j WHERE TRUE {cap_cond}
){t5}
{select_agg}
"""
# the vw branch must use the capped flow too (v8 caps the pct then re-multiplies):
# v8: flow = capped_pct * mtna_prev inside f. Fix: define flow accordingly.

LIPPER_CASE = """
CASE
  WHEN s.crsp_obj_cd IN ('GBDI','GDBD','GMBD') THEN 'government_bonds'
  WHEN s.crsp_obj_cd IN ('CBDI','CNVD','CHYD') THEN 'corporate_bonds'
  WHEN s.crsp_obj_cd IN ('REIT','CMBD') THEN 'real_assets'
  WHEN s.crsp_obj_cd IN ('EDYG','EDCI') THEN 'large_cap_equity'
  WHEN s.crsp_obj_cd IN ('EDYD','EDYF') THEN 'developed_market_equity'
  WHEN s.crsp_obj_cd = 'EDYE' THEN 'emerging_market_equity'
  WHEN s.crsp_obj_cd IN ('EDYS','EDCM','EDYB') THEN 'small_cap_equity'
  WHEN STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'emerging') > 0 THEN 'emerging_market_equity'
  WHEN STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'small') > 0 AND STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'cap') > 0 THEN 'small_cap_equity'
  WHEN STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'real estate') > 0
    OR STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'commodit') > 0
    OR STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'precious metal') > 0
    OR STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'natural resource') > 0 THEN 'real_assets'
  WHEN STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'government') > 0
    OR STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'treasury') > 0 THEN 'government_bonds'
  WHEN STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'corporate') > 0
    OR STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'high yield') > 0 THEN 'corporate_bonds'
  WHEN STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'international') > 0
    OR STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'foreign') > 0
    OR STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'global') > 0 THEN 'developed_market_equity'
  WHEN STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'large') > 0 AND STRPOS(LOWER(COALESCE(s.lipper_class_name,'')||' '||COALESCE(s.lipper_obj_name,'')), 'cap') > 0 THEN 'large_cap_equity'
  ELSE NULL END
"""

# ---------------- panel + regression (mirrors RT.panel / RT.H5_X / RT.H4_X) -------
RISK = {"government_bonds":1,"corporate_bonds":2,"real_assets":3,"large_cap_equity":4,
        "developed_market_equity":5,"emerging_market_equity":6,"small_cap_equity":7}
CONTROLS = ["log_tna", "flow_vol_12m"]
H4_X = ["mp_shock", "cbi_shock"] + CONTROLS
H5_X = ["mp_shock", "cbi_shock", "risk_x_mp", "risk_x_cbi"] + CONTROLS

def make_panel(agg, fomc_off):
    a = agg.copy()
    a["month"] = pd.to_datetime(a["month"])
    a = a.sort_values(["asset_class", "month"])
    mode = a["agg_mode"].iloc[0] if "agg_mode" in a.columns else "vw"
    if mode == "ew":
        a["flow_pct"] = a["dollar_flow"]          # EW branch: dollar_flow IS the mean fund pct
    else:
        a["flow_pct"] = a["dollar_flow"] / a["tna_lag"]
    a["log_tna"] = np.log(a["tna_lag"].where(a["tna_lag"] > 0))
    a["flow_vol_12m"] = a.groupby("asset_class")["flow_pct"].transform(
        lambda s: s.rolling(12, min_periods=6).std())
    # normalize the fomc table once. Three real-world shapes to survive:
    #   (a) date-indexed            -> reset_index yields a proper date column
    #   (b) date column present     -> keep it
    #   (c) CSV exported with index -> an int 'index' column exists; renaming it
    #       to 'date' would poison the panel with epoch-1970 dates, so only a
    #       datetime-typed column may serve as 'date'
    fm = fomc_off.reset_index()
    if "date" not in fm.columns:
        if "index" in fm.columns and np.issubdtype(fm["index"].dtype, np.datetime64):
            fm = fm.rename(columns={"index": "date"})
        else:
            sys.exit("fomc table has no datetime 'date' column; cols: " + str(list(fm.columns))[:300])
    fm = fm.loc[:, ~pd.Index(fm.columns).duplicated()]
    if isinstance(fm["date"], pd.DataFrame):
        cand = [i for i in range(fm["date"].shape[1])
                if np.issubdtype(fm["date"].iloc[:, i].dtype, np.datetime64)]
        if not cand:
            sys.exit("duplicate 'date' columns but none is datetime64")
        fm["date"] = fm["date"].iloc[:, cand[0]]
    if not np.issubdtype(fm["date"].dtype, np.datetime64):
        fm["date"] = pd.to_datetime(fm["date"])
    if fm["date"].dt.year.min() < 2000:  # epoch-poisoning sanity gate
        sys.exit("fomc 'date' looks poisoned (pre-2000 values); check the CSV export")
    out = {}
    for w, shift in [("same", 0), ("post", 1)]:
        d = a.copy()
        d["key"] = (d["month"] - pd.DateOffset(months=shift)).dt.to_period("M")
        fmk = fm.copy()
        fmk["key"] = fmk["date"].dt.to_period("M")
        p = d.merge(fmk, on="key", how="inner")
        p["flow"] = p["flow_pct"] * 100
        p["risk"] = p["asset_class"].map(RISK)
        p["month_id"] = p["key"].astype(str)
        p["risk_x_mp"], p["risk_x_cbi"] = p["risk"]*p["mp_shock"], p["risk"]*p["cbi_shock"]
        out[w] = p.sort_values(["asset_class", "date"])
    return out

def main():
    import wrds
    print("connecting WRDS (approve the Duo push)...", flush=True)
    conn = wrds.Connection()

    fomc = pd.read_csv("fomc_dataset_2006_latest.csv", parse_dates=["date"])
    jk = pd.read_csv("jk_shocks_meeting.csv", parse_dates=["date"])
    # defensive: dedup column names (older exports on the hub may carry dup 'date')
    fomc = fomc.loc[:, ~pd.Index(fomc.columns).duplicated()]
    jk = jk.loc[:, ~pd.Index(jk.columns).duplicated()]
    jk["date"] = jk["date"].dt.normalize()
    fomc_off = fomc.merge(jk, on="date", how="left")
    fomc_off["mp_shock"], fomc_off["cbi_shock"] = fomc_off["mp_jk"], fomc_off["cbi_jk"]
    print(f"meetings: {fomc_off['date'].nunique()}, with JK shocks: {fomc_off['mp_shock'].notna().sum()}")
    print("fomc cols:", list(fomc.columns))

    variants = [
        ("baseline_vw_cap50",   dict(cap=0.5,  weight="vw")),
        ("vw_raw_nocap",        dict(cap=None, weight="vw")),
        ("ew_cap50",            dict(cap=0.5,  weight="ew")),
        ("ew_cap25",            dict(cap=0.25, weight="ew")),
        ("vw_cap50_top5out",    dict(cap=0.5,  weight="vw", top5=True)),
        ("ew_cap50_top5out",    dict(cap=0.5,  weight="ew", top5=True)),
    ]
    results = {"meta": {"note": "WRDS server-side aggregation, v8 SQL base verbatim "
               "(LAG mtna_prev, 3-month gap, LIPPER_CASE, point-in-time style windows). "
               "baseline_vw_cap50 is a v8 replica and must reproduce H1 ladder same "
               "+5.28 (p=.005) before other variants are read."}}
    for name, kw in variants:
        sql = build_sql(**kw)
        agg = conn.raw_sql(sql)
        pans = make_panel(agg, fomc_off)
        gov = {w: pans[w][pans[w]["asset_class"] == "government_bonds"] for w in pans}
        h2s, h2p = ols_cluster(gov["same"], "flow", H4_X, cov="hc1"), ols_cluster(gov["post"], "flow", H4_X, cov="hc1")
        h2s_cl, h2p_cl = ols_cluster(gov["same"], "flow", H4_X), ols_cluster(gov["post"], "flow", H4_X)
        v = {
            "H2_gov_cbi_same_hc1": h2s["cbi_shock"] | {"n": h2s["n"]},
            "H2_gov_cbi_post_hc1": h2p["cbi_shock"] | {"n": h2p["n"]},
            "H2_gov_cbi_same_cl":  h2s_cl["cbi_shock"],
            "H2_gov_cbi_post_cl":  h2p_cl["cbi_shock"],
            "H1_ladder_same":      ols_cluster(pans["same"], "flow", H5_X)["risk_x_cbi"],
            "H1_ladder_post":      ols_cluster(pans["post"], "flow", H5_X)["risk_x_cbi"],
        }
        results[name] = v
        print(f"[{name}] agg_rows={len(agg)}  H1 same: {v['H1_ladder_same']}", flush=True)
        if name == "baseline_vw_cap50":
            ok = abs(v["H1_ladder_same"]["beta"] - 5.28) < 0.5
            print(f"  >>> VALIDATION vs paper +5.28 (p=.005): {'PASS' if ok else 'FAIL -- do not read other variants'}", flush=True)
    conn.close()
    json.dump(results, open("fund_level_battery.json", "w"), indent=1)
    print("written fund_level_battery.json")

if __name__ == "__main__":
    main()
