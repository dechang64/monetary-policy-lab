"""Local robustness battery for the referee report (runs on the v8 panel, no WRDS).

Covers:
  R1  two-way clustered SE (month x asset_class) for the H1 ladder (Major 1i)
  R2  seven class-level coefficients + monotonicity tests (Major 1ii):
      weighted Spearman vs ladder, isotonic fit, per-class betas
  R3  leave-one-MEETING-out DFBETAS on the ladder interaction (Major 1iii)
  R4  pre-trend event plot data: windows -3..+2 (Major 3i)
  R5  FG-subsample variance decomposition + VIF + orthogonalized horse race (Major 5ii-iii)
  R6  beta-ordering variants under the OFFICIAL series (Major 7a)
  R7  lagged class return + lagged flow controls (dynamic panel, Major 7c)
  R8  unified SD recalibration of the TOST narrative numbers (Major 2b)
Output: results/referee_local_battery.json
"""
import sys, os, json
import numpy as np, pandas as pd

ROOT = "/home/z/my-project/monetary-policy-lab"
sys.path.insert(0, os.path.join(ROOT, "direction2"))
import robustness_tests as RT

OUT = {"meta": {"panel": "flows_by_class_month_v8.csv", "shocks": "official JK (jk_shocks_meeting.csv)"}}

fomc = RT.load_fomc()
jk = pd.read_csv(RT.JK_FILE); jk["date"] = pd.to_datetime(jk["date"]).dt.normalize()
jk = jk.set_index("date")[["mp_jk", "cbi_jk"]]
fomc_off = fomc.join(jk, how="left")
fomc_off["mp_shock"], fomc_off["cbi_shock"] = fomc_off["mp_jk"], fomc_off["cbi_jk"]
agg = RT.load_flows()
p = RT.panel(agg, fomc_off, "same")
p_post = RT.panel(agg, fomc_off, "post")

# ---------------- R1: two-way cluster (month x asset_class) ----------------
r = RT.ols(p, "flow", RT.H5_X, "twoway", ["month_id", "asset_class"])
OUT["R1_twoway_cluster"] = {"risk_x_cbi": {"beta": round(float(r["risk_x_cbi"]["beta"]), 3),
                                            "se": round(float(r["risk_x_cbi"]["se"]), 3),
                                            "p": round(float(r["risk_x_cbi"]["p"]), 4)}}
r_cl = RT.ols(p, "flow", RT.H5_X, "cluster", "month_id")
OUT["R1_twoway_cluster"]["month_cluster_baseline"] = {"beta": round(float(r_cl["risk_x_cbi"]["beta"]), 3),
                                                       "se": round(float(r_cl["risk_x_cbi"]["se"]), 3),
                                                       "p": round(float(r_cl["risk_x_cbi"]["p"]), 4)}
print("R1 twoway:", OUT["R1_twoway_cluster"])

# ---------------- R2: seven class coefficients + monotonicity ----------------
per_class = {}
for c in RT.RISK:
    f = RT.ols(p[p["asset_class"] == c], "flow", RT.H4_X, "cluster", "month_id")
    per_class[c] = {"risk": RT.RISK[c], "beta": round(float(f["cbi_shock"]["beta"]), 2),
                    "p": round(float(f["cbi_shock"]["p"]), 4), "n": int(f.n)}
df7 = pd.DataFrame(per_class).T.sort_values("risk")
ws = []
for c in df7.index:
    f = RT.ols(p[p["asset_class"] == c], "flow", RT.H4_X, "cluster", "month_id")
    ws.append(1.0 / f["cbi_shock"]["se"] ** 2)
df7["w"] = ws
def weighted_spearman(x, y, w):
    rx = pd.Series(x).rank(); ry = pd.Series(y).rank()
    w = np.asarray(w) / np.sum(w)
    mx, my = np.average(rx, weights=w), np.average(ry, weights=w)
    cov = np.sum(w * (rx - mx) * (ry - my))
    vx = np.sum(w * (rx - mx) ** 2); vy = np.sum(w * (ry - my) ** 2)
    return cov / np.sqrt(vx * vy)
ws_coef = weighted_spearman(df7["risk"].to_numpy(float), df7["beta"].to_numpy(float), df7["w"].to_numpy(float))
plain_spearman = df7["beta"].corr(df7["risk"], method="spearman")
# isotonic fit residual vs linear fit
from sklearn.isotonic import IsotonicRegression
iso = IsotonicRegression()
y_iso = iso.fit_transform(df7["risk"].to_numpy(float), df7["beta"].to_numpy(float), sample_weight=df7["w"])
sse_iso = np.sum(df7["w"].to_numpy() * (df7["beta"].to_numpy() - y_iso) ** 2)
lin = np.polyfit(df7["risk"], df7["beta"], 1, w=np.sqrt(df7["w"]))
sse_lin = np.sum(df7["w"].to_numpy() * (df7["beta"].to_numpy() - np.polyval(lin, df7["risk"])) ** 2)
OUT["R2_class_betas"] = {
    "per_class": per_class,
    "weighted_spearman": round(float(ws_coef), 3), "plain_spearman": round(float(plain_spearman), 3),
    "isotonic_vs_linear_sse_ratio": round(float(sse_iso / sse_lin), 3),
    "monotone_increasing": bool(np.all(np.diff(y_iso) >= 0))}
print("R2:", {k: OUT["R2_class_betas"][k] for k in ("weighted_spearman", "plain_spearman", "isotonic_vs_linear_sse_ratio")})

# ---------------- R3: leave-one-MEETING-out DFBETAS ----------------
d = p.dropna(subset=["flow"] + RT.H5_X + ["month_id"])
b_full = RT.ols(p, "flow", RT.H5_X, "cluster", "month_id")["risk_x_cbi"]["beta"]
loo = {}
for m in d["month_id"].unique():
    sub = p[p["month_id"] != m]
    b = RT.ols(sub, "flow", RT.H5_X, "cluster", "month_id")["risk_x_cbi"]["beta"]
    loo[str(m)] = round(float(b), 3)
arr = np.array(list(loo.values()))
dfbetas = {m: round(float((b - b_full) / float(RT.ols(p[p["month_id"] != m], "flow", RT.H5_X, "cluster", "month_id")["risk_x_cbi"]["se"])), 3)
           for m, b in loo.items()}
worst = max(dfbetas.items(), key=lambda kv: abs(kv[1]))
OUT["R3_loo_meeting"] = {"baseline_beta": round(float(b_full), 3), "n_months": len(months := sorted(d["month_id"].unique())),
                          "min": round(float(arr.min()), 2), "max": round(float(arr.max()), 2),
                          "same_sign_share": round(float((np.sign(arr) == np.sign(b_full)).mean()), 3),
                          "worst_dfbeta": {"month": worst[0], "dfbeta": worst[1]},
                          "beta_2008_09_16": loo.get("2008-09", None),
                          "per_month": loo}
print("R3 LOO:", {k: OUT["R3_loo_meeting"][k] for k in ("min", "max", "same_sign_share", "worst_dfbeta")})

# ---------------- R4: pre-trend event plot (windows -3..+2) ----------------
event = {}
agg_m = agg.copy()
for w in [-3, -2, -1, 0, 1, 2]:
    sh = -w  # panel(): shift months back by -w to align window w
    pw = RT.panel(agg, fomc_off, "same") if w == 0 else None
    if w == 0:
        pp = RT.panel(agg, fomc_off, "same")
    else:
        # construct window w: flow at month t+w regressed on shock at t
        a = agg.copy()
        a["key"] = (a["month"] - pd.DateOffset(months=w)).dt.to_period("M")
        fm = fomc_off.reset_index()
        fm["key"] = fm["date"].dt.to_period("M")
        pp = a.merge(fm, on="key", how="inner")
        pp["flow"] = pp["flow_pct"] * 100
        pp["risk"] = pp["asset_class"].map(RT.RISK)
        pp["month_id"] = pp["key"].astype(str)
        for s in ("mp", "cbi"):
            pp[f"risk_x_{s}"] = pp["risk"] * pp[f"{s}_shock"]
    f = RT.ols(pp, "flow", RT.H5_X, "cluster", "month_id")
    event[str(w)] = {"beta": round(float(f["risk_x_cbi"]["beta"]), 3),
                     "p": round(float(f["risk_x_cbi"]["p"]), 4)}
OUT["R4_pretrend_event"] = event
print("R4 event:", event)

# ---------------- R5: FG subsample variance decomposition + VIF + orth horse race ----------------
tone_cols = [c for c in fomc_off.reset_index().columns if c in ("sentiment", "lm_score", "cb_score", "llm_hawk", "hawk100", "tone100")]
fg = fomc_off.reset_index()
fg["fg"] = ((fg["date"] >= "2008-12-16") & (fg["date"] <= "2015-12-16")).astype(int)
fgsub = fg[fg["fg"] == 1]
vardec = {}
for c in ("sentiment", "lm_score", "cb_score", "llm_hawk", "hawk100", "tone100"):
    if c in fgsub.columns:
        vardec[c] = {"fg_std": round(float(fgsub[c].std()), 3), "full_std": round(float(fg[c].std()), 3)}
# VIF among tone measures + shocks in FG subsample
def vif(X):
    X = X.dropna()
    out = {}
    for c in X.columns:
        others = [x for x in X.columns if x != c]
        b = np.linalg.lstsq(np.column_stack([np.ones(len(X))]+ [X[others].to_numpy(float)]), X[c].to_numpy(float), rcond=None)[0]
        e = X[c].to_numpy(float) - np.column_stack([np.ones(len(X))]+ [X[others].to_numpy(float)]) @ b
        r2 = 1 - e @ e / ((X[c].to_numpy(float) - X[c].mean()) ** 2 @ np.ones(len(X)) ) if False else 1 - (e @ e) / np.sum((X[c].to_numpy(float) - X[c].to_numpy(float).mean())**2)
        out[c] = round(1.0 / max(1 - r2, 1e-9), 2)
    return out
tone_avail = [c for c in ("sentiment", "lm_score", "cb_score", "llm_hawk", "hawk100", "tone100") if c in fgsub.columns]
vif_tbl = vif(fgsub[["target_shock", "path_shock"] + tone_avail]) if tone_avail else {}
OUT["R5_fg_variance"] = {"variance": vardec, "vif": vif_tbl, "n_fg": int(len(fgsub.dropna(subset=["target_shock"])))}
print("R5:", OUT["R5_fg_variance"])

# ---------------- R6: beta-ordering variants under the OFFICIAL series ----------------
# ladder mapping variants: baseline rank, downsided/upside beta ranks unavailable here ->
# continuous-beta rank built from class x market returns if present in agg; else rank permutations only
# We test: official CBI interaction under (a) baseline ladder, (b) reversed ladder, (c) equity-vs-bond binary
OUT["R6_official_beta_ordering"] = {}
variants = {"baseline_ladder": dict(RT.RISK),
            "reversed_ladder": {k: 8 - v for k, v in RT.RISK.items()},
            "equity_binary": {k: (2 if "equity" in k else 1) for k in RT.RISK}}
for name, mapping in variants.items():
    q = p.copy()
    q["rk"] = q["asset_class"].map(mapping)
    q["rk_x_cbi"] = q["rk"] * q["cbi_shock"]
    q["rk_x_mp"] = q["rk"] * q["mp_shock"]
    f = RT.ols(q, "flow", ["mp_shock", "cbi_shock", "rk_x_mp", "rk_x_cbi"] + RT.CONTROLS, "cluster", "month_id")
    OUT["R6_official_beta_ordering"][name] = {"beta": round(float(f["rk_x_cbi"]["beta"]), 3),
                                               "p": round(float(f["rk_x_cbi"]["p"]), 4)}
print("R6:", OUT["R6_official_beta_ordering"])

# ---------------- R7: dynamic panel -- lagged class return + lagged flow ----------------
a = agg.copy()
a = a.sort_values(["asset_class", "month"])
a["flow_lag1"] = a.groupby("asset_class")["flow_pct"].shift(1) * 100
# class-level monthly return: v8 dump has tna & dollar flow but not mret; approximate with
# flow identity is NOT a return proxy. Use TNA growth as the class return proxy:
a["ret_lag1"] = a.groupby("asset_class")["tna_lag"].pct_change().shift(0)  # placeholder; recompute properly below
a["tna_ret"] = a["tna"] / a.groupby("asset_class")["tna"].shift(1) - 1.0
a["ret_lag1"] = a.groupby("asset_class")["tna_ret"].shift(1) * 100
q = a.merge(fomc_off.reset_index(), left_on=a["month"].dt.to_period("M"), right_on=fomc_off.reset_index()["date"].dt.to_period("M"), how="inner")
q = q.drop(columns=["key_0"])
q["flow"] = q["flow_pct"] * 100
q["risk"] = q["asset_class"].map(RT.RISK)
q["month_id"] = q["month"].dt.to_period("M").astype(str)
for s in ("mp", "cbi"):
    q[f"risk_x_{s}"] = q["risk"] * q[f"{s}_shock"]
X7 = ["mp_shock", "cbi_shock", "risk_x_mp", "risk_x_cbi", "flow_lag1", "ret_lag1"] + RT.CONTROLS
f7 = RT.ols(q, "flow", X7, "cluster", "month_id")
OUT["R7_dynamic_panel"] = {"risk_x_cbi": {"beta": round(float(f7["risk_x_cbi"]["beta"]), 3),
                                            "p": round(float(f7["risk_x_cbi"]["p"]), 4), "n": int(f7.n)},
                             "flow_lag1_coef": round(float(f7["flow_lag1"]["beta"]), 3),
                             "ret_lag1_coef": round(float(f7["ret_lag1"]["beta"]), 4)}
f7b = RT.ols(q, "flow", ["mp_shock", "cbi_shock", "risk_x_mp", "risk_x_cbi"] + RT.CONTROLS, "cluster", "month_id")
OUT["R7_dynamic_panel"]["no_lag_baseline"] = {"beta": round(float(f7b["risk_x_cbi"]["beta"]), 3),
                                                "p": round(float(f7b["risk_x_cbi"]["p"]), 4)}
print("R7:", OUT["R7_dynamic_panel"])

# ---------------- R8: unified SD recalibration (Major 2b) ----------------
sd_cbi = float(fomc_off["cbi_shock"].std())
sd_mp = float(fomc_off["mp_shock"].std())
b_cbi = float(r_cl["risk_x_cbi"]["beta"])
se_mp = float(RT.ols(p, "flow", RT.H5_X, "cluster", "month_id")["risk_x_mp"]["se"])
b_mp = float(RT.ols(p, "flow", RT.H5_X, "cluster", "month_id")["risk_x_mp"]["beta"])
ci_mp_up = b_mp + 1.96 * se_mp
OUT["R8_sd_recalibration"] = {
    "sd_cbi": round(sd_cbi, 4), "sd_mp": round(sd_mp, 4),
    "mp_ci_upper_beta": round(ci_mp_up, 3),
    "per_SD_mp_upper": round(ci_mp_up * sd_mp, 4),
    "per_SD_cbi_point": round(b_cbi * sd_cbi, 4),
    "ratio_mp_upper_to_cbi": round(ci_mp_up * sd_mp / (b_cbi * sd_cbi), 3),
    "note": "referee's 1/5 claim replaced by per-SD ratio"}
print("R8:", OUT["R8_sd_recalibration"])

json.dump(OUT, open(os.path.join(ROOT, "results/referee_local_battery.json"), "w"), indent=1)
print("written results/referee_local_battery.json")
