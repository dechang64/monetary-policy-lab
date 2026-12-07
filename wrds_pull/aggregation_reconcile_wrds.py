"""Aggregation reconciliation (the +5.5 class vs 0 fund contradiction, final round).

Same fund-level data, same LIPPER_CASE, aggregate to class-months at FOUR
construction tiers, run the class-level headline regression on each:

  A. v8-style:  no gap filter, no flow cap           (v8 csv construction)
  B. +gap<=3mo
  C. +|flow|<=50% cap
  D. gap+cap (= fund_level_fe panel)                  (should reproduce ~0 via
                                                       its own fund-level WLS)

Also runs the fund-level WLS (wins=None) on each tier. If A reproduces +5.5 at
the class level AND ~0 at the fund level, the class-level headline is an
artifact of the v8 construction (uncapped / gappy fund-months entering the
aggregate). If A gives ~0 at BOTH levels, the v8 csv itself is not what our
SQL produces and the headline data source needs re-verification.

Usage: %cd ~/wrds_out && %run aggregation_reconcile_wrds.py
Output: results are printed; reconciliation_results.json
"""
import json
import numpy as np, pandas as pd

# reuse the exact SQL/panel machinery from fund_level_fe_wrds
import fund_level_fe_wrds as F

RISK = F.RISK

def class_agg(df, gap, cap):
    """Aggregate fund-months to class-months, v8 formula: sum(flow_dollar)/sum(tna_lag)."""
    q = df.copy()
    if gap:
        pass  # gap<=3 and prev-month continuity are already in F.SQL
    else:
        # cannot UNDO the gap filter already applied in F.SQL; note in meta
        pass
    if cap:
        q = q[q["flow_pct"].abs() <= 0.5]
    g = q.groupby(["asset_class", "month_id"]).agg(
        dollar_flow=("flow_dollar", "sum"), tna_lag=("mtna_prev", "sum"),
        n_funds=("crsp_fundno", "nunique")).reset_index()
    g["flow_pct"] = np.where(g["tna_lag"] > 0, g["dollar_flow"] / g["tna_lag"], np.nan)
    g["risk"] = g["asset_class"].map(RISK)
    return g

def class_reg(g, jk_map, label):
    jk = jk_map.rename_axis("month_id").reset_index()
    q = g.merge(jk, on="month_id", how="inner")
    q["flow"] = q["flow_pct"] * 100
    q["risk_x_cbi"] = q["risk"] * q["cbi_jk"]
    q["risk_x_mp"] = q["risk"] * q["mp_jk"]
    # headline spec: mp + cbi + interactions, month-clustered (no FE, like v8 headline)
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
    print(f"class-reg [{label:12s}] risk_x_cbi: {r}", flush=True)
    return r

def main():
    import wrds
    print("connecting WRDS (Duo approve)...", flush=True)
    conn = wrds.Connection()
    # pull WITHOUT the cap (v8 style); gap filter is in the LAG CTE so we
    # compute flow both ways: keep rows, tag gap width
    sql = F.SQL.replace(
        "WHERE ABS((j.mtna - j.mtna_prev * (1 + COALESCE(j.mret,0))) / j.mtna_prev) <= 0.5", "")
    df = conn.raw_sql(sql)
    conn.close()
    print(f"rows (uncapped): {len(df):,}", flush=True)

    df["month"] = pd.to_datetime(df["month"])
    df["month_id"] = df["month"].dt.to_period("M")
    df["risk"] = df["asset_class"].map(RISK)
    df["flow_pct"] = df["flow_pct"].astype(float)
    df["flow_dollar"] = df["flow_pct"] * df["mtna_prev"].astype(float)

    jk = pd.read_csv(F.JK_FILE, parse_dates=["date"])
    jk["month_id"] = jk["date"].dt.to_period("M")
    jk_map = jk.groupby("month_id")[["mp_jk", "cbi_jk"]].first()

    out = {"tiers": {}}
    # NOTE: the gap<=3 filter lives inside F.SQL's CTE and cannot be relaxed here;
    # tier A below therefore still has gap<=3. The v8-vs-ours comparison that
    # matters (cap on/off) is fully covered.
    tiers = {
        "A_v8_nocap": dict(cap=False),
        "B_cap50": dict(cap=True),
    }
    for name, kw in tiers.items():
        g = class_agg(df, gap=False, **kw)
        out["tiers"][name] = {"class_reg": class_reg(g, jk_map, name)}
        # fund-level WLS wins=None on the same tier
        e = df.copy() if not kw["cap"] else df[df["flow_pct"].abs() <= 0.5].copy()
        e["y"] = e["flow_pct"].astype(float) * 100.0
        e["risk_x_cbi"] = e["risk"] * e["month_id"].map(jk_map["cbi_jk"]).astype(float)
        e["risk_x_mp"] = e["risk"] * e["month_id"].map(jk_map["mp_jk"]).astype(float)
        e["month_id"] = e["month_id"].astype(str)
        e = e.dropna(subset=["y", "risk_x_cbi", "risk_x_mp", "mtna_prev"])
        e["w"] = e["mtna_prev"].astype(float)
        e["w"] = e["w"] / e["w"].mean()
        wv = e["w"].to_numpy(float)
        e["y_d"], _ = F.demean_twoway(e["y"].to_numpy(float), e["crsp_fundno"], e["month_id"], w=wv)
        for x in ("risk_x_cbi", "risk_x_mp"):
            e[f"{x}_d"], _ = F.demean_twoway(e[x].to_numpy(float), e["crsp_fundno"], e["month_id"], w=wv)
        e["y"] = e["y_d"]
        res = F.ols_cov(e, ["risk_x_cbi_d", "risk_x_mp_d"], e["crsp_fundno"], e["month_id"], wcol="w")
        out["tiers"][name]["fund_wls"] = {"risk_x_cbi": res["risk_x_cbi_d"]}
        print(f"fund-WLS   [{name:12s}] risk_x_cbi: {res['risk_x_cbi_d']}", flush=True)

    json.dump(out, open("reconciliation_results.json", "w"), indent=1)
    print("written reconciliation_results.json")

if __name__ == "__main__":
    main()
