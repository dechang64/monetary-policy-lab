"""Reconciliation v2: replicate the v8 csv construction EXACTLY and compare.

Round-1 finding (reconciliation_results.json): same-data aggregation gives
+2.88 (p=.51) at the class level -- v8's +5.28 does NOT reproduce. Remaining
construction differences vs v8 (fund_level_sensitivity.py, the 12-05 rerun):

  (1) cap method: v8 CLIPS fund flow_pct at +-0.5 (rows kept, values truncated);
      our SQL WHERE deletes the rows.          <-- fixed here (T1)
  (2) v8 fills missing mret with 0.            <-- fixed here (T2)
  (3) v8 style-window join via fund_style_dump; ours uses the same tables but a
      slightly different keyword fallback ("foreign" vs "global").  (T3: rerun
      aggregation restricted to crsp_obj_cd matches only, no kw fallback)

Tiers (all gap<=3, mtna_lag>0, TNA-weighted):
  T1: clip cap, mret fillna(0)            -- should reproduce v8's +5.28 if
                                             cap-method is the whole story
  T2: clip cap, mret dropped if missing   -- isolates the fillna(0) effect
  T3: obj_cd-only mapping (no kw fallback)
Each tier: class headline reg (no FE, month-clustered) + fund WLS two-way FE.

Usage: %cd ~/wrds_out && %run reconciliation_v2.py
Output: reconciliation_v2_results.json
"""
import json
import numpy as np, pandas as pd
import fund_level_fe_wrds as F

OBJ_CLASS = {"GBDI": "government_bonds", "GDBD": "government_bonds", "GMBD": "government_bonds",
             "CBDI": "corporate_bonds", "CNVD": "corporate_bonds", "CHYD": "corporate_bonds",
             "REIT": "real_assets", "CMBD": "real_assets", "EDYG": "large_cap_equity",
             "EDCI": "large_cap_equity", "EDYD": "developed_market_equity",
             "EDYF": "developed_market_equity", "EDYE": "emerging_market_equity",
             "EDYS": "small_cap_equity", "EDCM": "small_cap_equity", "EDYB": "small_cap_equity"}

def class_reg(g, jk_map, label):
    jk = jk_map.rename_axis("month_id").reset_index()
    q = g.merge(jk, on="month_id", how="inner")
    q["flow"] = q["flow_pct"] * 100
    q["risk"] = q["asset_class"].map(F.RISK)
    q["risk_x_cbi"] = q["risk"] * q["cbi_jk"]
    q["risk_x_mp"] = q["risk"] * q["mp_jk"]
    d = q.dropna(subset=["flow", "risk_x_cbi", "risk_x_mp", "mp_jk", "cbi_jk"])
    Y = d["flow"].to_numpy(float)
    X = np.column_stack([np.ones(len(d)), d["mp_jk"], d["cbi_jk"],
                         d["risk_x_mp"], d["risk_x_cbi"]])
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ Y
    e = Y - X @ b
    Xe = X * e[:, None]
    codes = pd.factorize(d["month_id"].astype(str))[0]
    G = codes.max() + 1
    S = np.zeros((G, X.shape[1])); np.add.at(S, codes, Xe)
    V = XtXi @ (S.T @ S * (G / (G - 1) * (len(d) - 1) / (len(d) - 5))) @ XtXi
    se = np.sqrt(np.diag(V))
    from scipy import stats
    t = b / se; p = 2 * stats.t.sf(np.abs(t), G - 1)
    r = {"beta": round(float(b[4]), 3), "se": round(float(se[4]), 3),
         "t": round(float(t[4]), 3), "p": round(float(p[4]), 4), "n": int(len(d))}
    print(f"class-reg [{label:10s}] risk_x_cbi: {r}", flush=True)
    return r

def fund_wls(df, jk_map, label):
    e = df.copy()
    e["y"] = e["flow_pct"].astype(float) * 100.0
    e["risk_x_cbi"] = e["risk"] * e["month_id"].map(jk_map["cbi_jk"]).astype(float)
    e["risk_x_mp"] = e["risk"] * e["month_id"].map(jk_map["mp_jk"]).astype(float)
    e["month_id"] = e["month_id"].astype(str)
    e = e.dropna(subset=["y", "risk_x_cbi", "risk_x_mp", "mtna_prev"])
    e["w"] = e["mtna_prev"].astype(float); e["w"] = e["w"] / e["w"].mean()
    wv = e["w"].to_numpy(float)
    e["y_d"], _ = F.demean_twoway(e["y"].to_numpy(float), e["crsp_fundno"], e["month_id"], w=wv)
    for x in ("risk_x_cbi", "risk_x_mp"):
        e[f"{x}_d"], _ = F.demean_twoway(e[x].to_numpy(float), e["crsp_fundno"], e["month_id"], w=wv)
    e["y"] = e["y_d"]
    res = F.ols_cov(e, ["risk_x_cbi_d", "risk_x_mp_d"], e["crsp_fundno"], e["month_id"], wcol="w")
    print(f"fund-WLS  [{label:10s}] risk_x_cbi: {res['risk_x_cbi_d']}", flush=True)
    return res["risk_x_cbi_d"]

def main():
    import wrds
    print("connecting WRDS (Duo approve)...", flush=True)
    conn = wrds.Connection()
    # v8-style pull: raw fund-month, NO cap, NO gap in SQL (we filter locally to
    # mirror the dump pipeline), share-class level
    sql = """
    SELECT j.crsp_fundno, j.caldt AS month, j.mtna, j.mret, s.crsp_obj_cd,
           s.lipper_class_name, s.lipper_obj_name
    FROM crsp_q_mutualfunds.monthly_tna_ret_nav AS j
    JOIN crsp_q_mutualfunds.fund_style AS s
      ON j.crsp_fundno = s.crsp_fundno AND j.caldt BETWEEN s.begdt AND s.enddt
    """
    df = conn.raw_sql(sql)
    conn.close()
    print(f"rows: {len(df):,}", flush=True)

    df["month"] = pd.to_datetime(df["month"])
    df["month_id"] = df["month"].dt.to_period("M")
    _s = lambda v: "" if pd.isna(v) else str(v)
    df["asset_class"] = df["crsp_obj_cd"].map(lambda x: OBJ_CLASS.get(_s(x).strip()))
    # kw fallback (same as v8)
    lip = (df["lipper_class_name"].fillna("").astype(str) + " " +
           df["lipper_obj_name"].fillna("").astype(str)).str.lower()
    for k, v in [("emerging", "emerging_market_equity"), ("small", "small_cap_equity"),
                 ("real estate", "real_assets"), ("commodit", "real_assets"),
                 ("precious", "real_assets"), ("gold", "real_assets"),
                 ("government", "government_bonds"), ("treasury", "government_bonds"),
                 ("high yield", "corporate_bonds"), ("corporate", "corporate_bonds"),
                 ("international", "developed_market_equity"), ("global", "developed_market_equity"),
                 ("large", "large_cap_equity")]:
        m = df["asset_class"].isna() & lip.str.contains(k, regex=False)
        df.loc[m, "asset_class"] = v
    df = df[df["asset_class"].notna()]
    df["mtna"] = pd.to_numeric(df["mtna"], errors="coerce")
    df["mret"] = pd.to_numeric(df["mret"], errors="coerce")
    df = df.dropna(subset=["mtna"])
    df = df.sort_values(["crsp_fundno", "month"])
    g = df.groupby("crsp_fundno")
    df["prev_caldt"] = g["month"].shift(1)
    gap = (df["month"].dt.to_period("M").astype(int) - df["prev_caldt"].dt.to_period("M").astype(int))
    df = df[(gap >= 1) & (gap <= 3)]
    df["mtna_lag"] = df.groupby("crsp_fundno")["mtna"].shift(1)
    df = df[df["mtna_lag"] > 0]
    df["flow_d"] = df["mtna"] - df["mtna_lag"] * (1 + df["mret"].fillna(0))
    df["flow_pct_raw"] = df["flow_d"] / df["mtna_lag"]
    print(f"fund-months after continuity: {len(df):,}", flush=True)

    jk = pd.read_csv(F.JK_FILE, parse_dates=["date"])
    jk["month_id"] = jk["date"].dt.to_period("M")
    jk_map = jk.groupby("month_id")[["mp_jk", "cbi_jk"]].first()

    def aggregate(d):
        return d.groupby(["asset_class", "month_id"]).apply(
            lambda gg: pd.Series({
                "flow_pct": (gg["flow_used"] * gg["mtna_lag"]).sum() / gg["mtna_lag"].sum()
                            if gg["mtna_lag"].sum() else np.nan,
                "n_funds": gg["crsp_fundno"].nunique()}),
            include_groups=False).reset_index()

    out = {"tiers": {}, "meta": {"cap": "clip +-0.5 (v8 method)", "mret": "see tier",
                                 "note": "v8 csv expected: +5.28 (p=.005)"}}
    tiers = {
        "T1_clip_fillna0": dict(cap="clip", mret="fillna0", map="full"),
        "T2_clip_dropna": dict(cap="clip", mret="drop", map="full"),
        "T3_objcd_only": dict(cap="clip", mret="fillna0", map="objcd"),
    }
    for name, kw in tiers.items():
        d = df.copy()
        if kw["map"] == "objcd":
            d = d[d["crsp_obj_cd"].astype(str).str.strip().isin(OBJ_CLASS)]
        if kw["mret"] == "drop":
            d = d[d["mret"].notna()]
            d["flow_d"] = d["mtna"] - d["mtna_lag"] * (1 + d["mret"])
        d["flow_used"] = d["flow_pct_raw"].clip(-0.5, 0.5)
        g = aggregate(d)
        out["tiers"][name] = {"class_reg": class_reg(g, jk_map, name)}
        d2 = d.copy()
        d2["flow_pct"] = d2["flow_pct_raw"].clip(-0.5, 0.5) if kw["cap"] == "clip" else d2["flow_pct_raw"]
        d2["risk"] = d2["asset_class"].map(F.RISK)
        out["tiers"][name]["fund_wls"] = fund_wls(d2, jk_map, name)

    json.dump(out, open("reconciliation_v2_results.json", "w"), indent=1)
    print("written reconciliation_v2_results.json")

if __name__ == "__main__":
    main()
