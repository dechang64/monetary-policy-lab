"""Fund-level FE regression (Referee Major 1 + Major 7b, the JF minimum).

Spec: fund-month flows on risk-rank x official-JK shocks with fund FE + month FE.

    flow_it = b1*(risk_k(i) x CBI_t) + b2*(risk_k(i) x MP_t) + fund FE + month FE

Month FE absorbs shock main effects; fund FE absorbs risk-rank levels, so the
interaction is identified off within-fund, cross-month variation. Two-way
cluster-robust SE (month x fund, Cameron-Gelbach-Miller) -- directly answers
the referee's "7 clusters" criticism, since fund-level clustering has ~10k
clusters.

Also outputs: leave-one-MEETING-out interaction betas (DFBETAS at the meeting
level). (A fund-FE-only variant is not implemented; the class-level comparison
lives in results/referee_local_battery.json.)

Usage (Wharton JupyterHub):
    %cd /home/xjtlu/dechang/wrds_out     # files: jk_shocks_meeting.csv
    %run fund_level_fe_wrds.py
Output: fund_level_fe_results.json  (~2-4 GB RAM, a few minutes)
"""
import json, sys
import numpy as np, pandas as pd

# ---------------- config ----------------
RISK = {"government_bonds":1,"corporate_bonds":2,"real_assets":3,"large_cap_equity":4,
        "developed_market_equity":5,"emerging_market_equity":6,"small_cap_equity":7}
JK_FILE = "jk_shocks_meeting.csv"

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

SQL = f"""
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
)
SELECT DISTINCT j.crsp_fundno, date_trunc('month', j.caldt)::date AS month, j.asset_class,
       j.mtna_prev, j.mtna,
       (j.mtna - j.mtna_prev * (1 + COALESCE(j.mret,0))) / j.mtna_prev AS flow_pct
FROM (
  SELECT m.crsp_fundno, m.caldt, m.mret, m.mtna, m.mtna_prev, c.asset_class
  FROM m JOIN cls c
    ON m.crsp_fundno = c.crsp_fundno AND m.caldt BETWEEN c.begdt AND c.enddt
  WHERE c.asset_class IS NOT NULL AND m.mtna IS NOT NULL AND m.mtna_prev IS NOT NULL
    AND m.mtna_prev > 0 AND m.prev_month IS NOT NULL
    AND date_trunc('month', m.caldt) - m.prev_month <= interval '3 months'
) j
WHERE ABS((j.mtna - j.mtna_prev * (1 + COALESCE(j.mret,0))) / j.mtna_prev) <= 0.5
"""

# ---------------- two-way FE via iterative demeaning ----------------
def demean_twoway(y, g1, g2, tol=1e-10, max_iter=60, w=None):
    """Absorb fund (g1) and month (g2) FE by alternating projections.

    Pure numpy grouping (factorize + bincount): no pandas index alignment,
    so duplicate/ragged frame indices cannot trigger reindex errors.
    w: optional WLS weights -- group means are weighted means.
    Returns (demeaned_y, n_iter_used); n_iter == max_iter means NOT converged."""
    y = np.asarray(y, dtype=float).copy()
    c1 = pd.factorize(pd.Series(np.asarray(g1)).to_numpy())[0]
    c2 = pd.factorize(pd.Series(np.asarray(g2)).to_numpy())[0]
    if w is None:
        s1 = np.bincount(c1, minlength=c1.max() + 1)
        s2 = np.bincount(c2, minlength=c2.max() + 1)
        wy = y
    else:
        w = np.asarray(w, dtype=float)
        s1 = np.bincount(c1, weights=w, minlength=c1.max() + 1)
        s2 = np.bincount(c2, weights=w, minlength=c2.max() + 1)
        wy = w * y
    it = max_iter
    for i in range(max_iter):
        it = i + 1
        prev = y.copy()
        m1 = np.bincount(c1, weights=wy, minlength=c1.max() + 1) / np.maximum(s1, 1e-300)
        y -= m1[c1]
        wy = y if w is None else w * y
        m2 = np.bincount(c2, weights=wy, minlength=c2.max() + 1) / np.maximum(s2, 1e-300)
        y -= m2[c2]
        wy = y if w is None else w * y
        if np.max(np.abs(y - prev)) < tol * (1 + np.max(np.abs(y))):
            break
    if it == max_iter:
        print(f"  [WARN] demean_twoway hit max_iter={max_iter} without converging "
              f"(last delta={np.max(np.abs(y - prev)):.2e})", flush=True)
    return y, it

def ols_cov(d, xs, g1, g2, wcol=None):
    """(W)OLS with two-way cluster SE (CGM): V = XtWXi (Sw1 + Sw2 - Sw12) XtWXi * corrections.
    Passing the SAME column as g1 and g2 degenerates to one-way cluster SE.
    wcol: optional weight column name -> WLS (scores = w * x * e, FWL weighted FE)."""
    d = d.dropna(subset=xs + ["y"] + ([wcol] if wcol else []))
    Y = d["y"].to_numpy(float)
    X = np.column_stack([np.ones(len(d))] + [d[x].to_numpy(float) for x in xs])
    if wcol is None:
        w = np.ones(len(d))
    else:
        w = d[wcol].to_numpy(float)
    n, k = X.shape
    Xw = X * np.sqrt(w)[:, None]
    Yw = Y * np.sqrt(w)
    XtWXi = np.linalg.pinv(Xw.T @ Xw)
    b = XtWXi @ Xw.T @ Yw
    e = Y - X @ b
    Xe = (X * e[:, None]) * w[:, None]   # WLS cluster scores: w * x * e
    def meat(g):
        codes = pd.factorize(pd.Series(g).astype(str))[0]
        G = codes.max() + 1
        S = np.zeros((G, k))
        np.add.at(S, codes, Xe)
        return S.T @ S, G
    g1s = pd.Series(np.asarray(g1)).astype(str).to_numpy()
    g2s = pd.Series(np.asarray(g2)).astype(str).to_numpy()
    Sm, Gm = meat(g1s)
    Sf, Gf = meat(g2s)
    Smf, Gmf = meat(g1s + "|" + g2s)
    c = lambda G: G / (G - 1) * (n - 1) / (n - k)
    Vm = c(Gm)*Sm + c(Gf)*Sf - c(Gmf)*Smf
    # CGM meat can be non-PSD (negative diag after sandwich => sqrt NaN);
    # eigenvalue-trim to PSD: congruence by XtWXi preserves PSDness
    evals, P = np.linalg.eigh(Vm)
    if (evals < 0).any():
        Vm = P @ np.diag(np.clip(evals, 0, None)) @ P.T
        trimmed = int((evals < 0).sum())
    else:
        trimmed = 0
    V = XtWXi @ Vm @ XtWXi
    se = np.sqrt(np.diag(V))
    from scipy import stats
    df_t = min(Gm, Gf) - 1
    # constant term is structurally 0/0 after two-way demeaning (demeaned y has
    # no intercept) -- report beta/se only, skip t/p
    t = np.where(se > 0, b / np.where(se > 0, se, 1.0), np.nan)
    p = np.where((se > 0) & np.isfinite(t), 2 * stats.t.sf(np.abs(t), df_t), np.nan)
    names = ["const"] + list(xs)
    out = {"n": int(n), "G_month": int(Gm), "G_fund": int(Gf), "cgm_neg_eig_trimmed": trimmed}
    for i, nm in enumerate(names):
        entry = {"beta": round(float(b[i]), 3), "se": round(float(se[i]), 3)}
        if se[i] > 0 and np.isfinite(t[i]):
            entry |= {"t": round(float(t[i]), 3), "p": round(float(p[i]), 4)}
        else:  # constant term: structurally unidentified after two-way demeaning
            entry |= {"t": None, "p": None}
        out[nm] = entry
    return out

def build_panel(df, jm, shift, wins="p99"):
    """shift=0: same month; shift=1: flow taken from the month AFTER the shock.
    wins: weight winsorization quantile ('p99', 'p999', None). The class-level
    aggregate does NOT winsorize, so wins=None is the micro counterpart."""
    cols = ["crsp_fundno", "month", "month_id", "risk", "flow_pct", "mtna_prev"]
    if shift == 0:
        e = df[df["month_id"].isin(jm.index)][cols].copy()
    else:
        # column-pruned copy: avoids duplicating the full frame in RAM
        nxt = df[cols].copy()
        nxt["month_id"] = (nxt["month"] - pd.DateOffset(months=1)).dt.to_period("M")
        e = nxt[nxt["month_id"].isin(jm.index)].copy()
    e = e.merge(jm, left_on="month_id", right_index=True, how="left")
    e["y"] = e["flow_pct"].astype(float) * 100.0
    e["risk_x_cbi"] = e["risk"] * e["cbi_jk"]
    e["risk_x_mp"] = e["risk"] * e["mp_jk"]
    e["month_id"] = e["month_id"].astype(str)
    # lag-TNA weight (millions)
    w = pd.to_numeric(e["mtna_prev"], errors="coerce")
    e["w"] = w.where(w > 0).fillna(w.quantile(0.5))
    if wins == "p99":
        e["w"] = e["w"].clip(upper=e["w"].quantile(0.99))
    elif wins == "p999":
        e["w"] = e["w"].clip(upper=e["w"].quantile(0.999))
    elif wins is not None:
        raise ValueError(f"unknown wins={wins}")
    e["w"] = e["w"] / e["w"].mean()
    # defensive dropna: a single NaN would poison bincount group means
    e = e.dropna(subset=["y", "risk_x_cbi", "risk_x_mp", "crsp_fundno", "month_id", "w"])
    return e

# ---------------- main ----------------
def main():
    import wrds
    print("connecting WRDS (Duo approve)...", flush=True)
    conn = wrds.Connection()
    print("pulling fund-month panel (v8 base: cap +-50%, gap<=3mo, LIPPER_CASE)...", flush=True)
    df = conn.raw_sql(SQL)
    conn.close()
    print(f"fund-month rows: {len(df):,}, funds: {df['crsp_fundno'].nunique():,}", flush=True)

    jk = pd.read_csv(JK_FILE, parse_dates=["date"])
    jk["date"] = jk["date"].dt.normalize()
    jk = jk.loc[:, ~pd.Index(jk.columns).duplicated()]
    jk["month"] = jk["date"].dt.to_period("M")
    jm = jk.groupby("month")[["mp_jk", "cbi_jk"]].first()   # one shock per month
    # FIX (2026-12-07 reconciliation round-1 diagnosis): jk_shocks_meeting.csv
    # contains months OUTSIDE the sample window (pre-2006 history) and in-window
    # non-meeting months (2007-06, 2008-11, 2010-05, 2020-03, ...). The class-level
    # headline pipeline (RT.panel) filters through the FOMC meeting table; this
    # panel must use the same month set or the two pipelines are not comparable.
    # valid_meeting_months.csv = 161 FOMC meeting months with shocks (generated
    # from FOMC_DATA + jk_shocks_meeting.csv, archived in results/reconciliation_v2/).
    meet = pd.read_csv("valid_meeting_months.csv")
    meet_months = pd.PeriodIndex(meet["month"], freq="M")
    dropped = sorted(set(jm.index) - set(meet_months))
    jm = jm[jm.index.isin(meet_months)]
    print(f"jm month filter: kept {len(jm)} meeting months, dropped {len(dropped)} "
          f"non-meeting/out-of-window months: {dropped[:6]}{'...' if len(dropped)>6 else ''}", flush=True)

    df["month"] = pd.to_datetime(df["month"])
    df["month_id"] = df["month"].dt.to_period("M")
    df["risk"] = df["asset_class"].map(RISK)
    df["flow_pct"] = df["flow_pct"].astype(float)

    out = {"meta": {"spec": "flow_pct x100 ~ risk x {CBI,MP} + fund FE + month FE; "
                    "two-way cluster (month x fund, CGM); fund-month v8 base "
                    "(cap 50% drop, gap<=3mo); official JK (jk_shocks_meeting.csv)",
                    "loo_note": "leave-one-meeting-out reuses demeaned resid approx "
                    "(no re-demean per dropped month); diagnostic use only"}}

    X = ["risk_x_cbi", "risk_x_mp"]

    # 1. headline fund-level FE regression (two-way FE + CGM two-way cluster SE)
    out["fe_fund_month_twoway"] = {}
    out["demean_convergence"] = {}
    for wn, sh in [("same", 0), ("post", 1)]:
        d = build_panel(df, jm, sh)
        print(f"[{wn}] rows: {len(d):,}", flush=True)
        d["y_d"], it0 = demean_twoway(d["y"].to_numpy(float), d["crsp_fundno"], d["month_id"])
        for x in X:
            d[f"{x}_d"], _ = demean_twoway(d[x].to_numpy(float), d["crsp_fundno"], d["month_id"])
        d["y"] = d["y_d"]
        out["demean_convergence"][wn] = it0
        res = ols_cov(d, [f"{x}_d" for x in X], d["crsp_fundno"], d["month_id"])
        out["fe_fund_month_twoway"][wn] = res
        print(f"[FE {wn}] risk_x_cbi: {res['risk_x_cbi_d']}", flush=True)

    # 1b. TNA-weighted WLS (same spec) at three winsorization levels --
    #     the class-level aggregate is TNA-weighted and NOT winsorized, so
    #     wins=None is the exact micro counterpart. If the ladder lives in the
    #     giants, only wins=None recovers it.
    out["fe_fund_month_twoway_wls"] = {}
    out["wls_weight_concentration"] = {}
    for wins in ("p99", "p999", None):
        key = wins or "none"
        out["fe_fund_month_twoway_wls"][key] = {}
        for wn, sh in [("same", 0), ("post", 1)]:
            d = build_panel(df, jm, sh, wins=wins)
            wv = d["w"].to_numpy(float)
            d["y_d"], _ = demean_twoway(d["y"].to_numpy(float), d["crsp_fundno"], d["month_id"], w=wv)
            for x in X:
                d[f"{x}_d"], _ = demean_twoway(d[x].to_numpy(float), d["crsp_fundno"], d["month_id"], w=wv)
            d["y"] = d["y_d"]
            res = ols_cov(d, [f"{x}_d" for x in X], d["crsp_fundno"], d["month_id"], wcol="w")
            out["fe_fund_month_twoway_wls"][key][wn] = res
            ww = d["w"].sort_values(ascending=False)
            out["wls_weight_concentration"][key] = round(
                float(ww.iloc[:max(1, len(ww)//100)].sum() / ww.sum()), 4)
            print(f"[FE-WLS wins={key} {wn}] risk_x_cbi: {res['risk_x_cbi_d']} | top1% share: "
                  f"{out['wls_weight_concentration'][key]}", flush=True)

    # 2. leave-one-MEETING-out on the interaction (DFBETAS diagnostic)
    e = build_panel(df, jm, 0)
    e["y_d"], _ = demean_twoway(e["y"].to_numpy(float), e["crsp_fundno"], e["month_id"])
    for x in X:
        e[f"{x}_d"], _ = demean_twoway(e[x].to_numpy(float), e["crsp_fundno"], e["month_id"])
    base = out["fe_fund_month_twoway"]["same"]["risk_x_cbi_d"]["beta"]
    loo = {}
    for m in sorted(e["month_id"].unique()):
        d = e[e["month_id"] != m]
        loo[m] = round(float(_quick_beta(d, "y_d", [f"{x}_d" for x in X])[1]), 3)  # [1]=interaction, [0]=const(=0)
    arr = np.array(list(loo.values()))
    out["loo_meeting_risk_x_cbi"] = {
        "baseline_beta": base, "n_months": len(months := sorted(e["month_id"].unique())),
        "min": round(float(arr.min()), 3), "max": round(float(arr.max()), 3),
        "pct5": round(float(np.percentile(arr, 5)), 3), "pct95": round(float(np.percentile(arr, 95)), 3),
        "same_sign_share": round(float((np.sign(arr) == np.sign(base)).mean()), 3),
        "per_month": loo}
    print(f"[LOO] sign share: {out['loo_meeting_risk_x_cbi']['same_sign_share']}, "
          f"range [{arr.min():.2f},{arr.max():.2f}]", flush=True)

    # 3. month-FE-only variant (no fund FE): the spec closest to the class-level
    #    aggregate -- identifies cross-fund reallocation within class-months.
    #    Passing month_id as BOTH groups degenerates demean/CGM to one-way.
    out["fe_month_only"] = {}
    for w, sh in [("same", 0), ("post", 1)]:
        d = build_panel(df, jm, sh)
        d["y_d"], _ = demean_twoway(d["y"].to_numpy(float), d["month_id"], d["month_id"])
        for x in X:
            d[f"{x}_d"], _ = demean_twoway(d[x].to_numpy(float), d["month_id"], d["month_id"])
        d["y"] = d["y_d"]
        res = ols_cov(d, [f"{x}_d" for x in X], d["month_id"], d["month_id"])
        out["fe_month_only"][w] = res
        print(f"[FE month-only {w}] risk_x_cbi: {res['risk_x_cbi_d']}", flush=True)

    json.dump(out, open("fund_level_fe_results.json", "w"), indent=1)
    print("written fund_level_fe_results.json")

def _quick_beta(d, y, xs):
    D = d.dropna(subset=[y] + xs)
    Y = D[y].to_numpy(float)
    X = np.column_stack([np.ones(len(D))] + [D[x].to_numpy(float) for x in xs])
    return np.linalg.pinv(X.T @ X) @ X.T @ Y

if __name__ == "__main__":
    main()
