"""P3 fix (reviewer #20): five covariance estimators for every headline
coefficient -- classical / HC1 / month-clustered / Newey-West(4) / wild
cluster bootstrap (Rademacher, 1999 draws). Runs on the local WRDS dump."""
import io, re, json
import numpy as np, pandas as pd
from scipy import stats

ROOT = "/home/z/my-project/monetary-policy-lab"
RISK = {"government_bonds":1,"corporate_bonds":2,"real_assets":3,"large_cap_equity":4,
        "developed_market_equity":5,"emerging_market_equity":6,"small_cap_equity":7}

src = open(f"{ROOT}/direction2/run_flow_chapter_local.py", encoding="utf-8").read()
fomc = pd.read_csv(io.StringIO(re.search(r'FOMC_DATA = r"""(.*?)"""', src, re.S).group(1).strip()),
                   parse_dates=["date"]).set_index("date")
jk = pd.read_csv(f"{ROOT}/data/jk_shocks_meeting.csv", parse_dates=["date"]).set_index("date")
fomc = fomc.join(jk, how="left"); fomc = fomc[fomc["cbi_jk"].notna()]
flows = pd.read_csv(f"{ROOT}/direction2/flow_rerun_output_v8/flows_by_class_month_v8.csv")
flows["month"] = pd.to_datetime(flows["month"])

def panel(shift=0):
    a = flows.copy()
    a["key"] = (a["month"] - pd.DateOffset(months=shift)).dt.to_period("M")
    fm = fomc.reset_index().rename(columns={"date":"key"}); fm["key"] = fm["key"].dt.to_period("M")
    pan = a.merge(fm, on="key", how="inner")
    pan["risk"] = pan["asset_class"].map(RISK)
    pan["risk_x_mp"], pan["risk_x_cbi"] = pan["risk"]*pan["mp_jk"], pan["risk"]*pan["cbi_jk"]
    cols = ["mp_jk","cbi_jk","risk_x_mp","risk_x_cbi","log_tna","flow_vol_12m"]
    return pan.dropna(subset=["flow_pct"]+cols), cols

def ols(X, y):
    XtXi = np.linalg.pinv(X.T @ X); b = XtXi @ (X.T @ y)
    return b, XtXi, y - X @ b, len(y), X.shape[1]

def five_se(Xv, y, cl, target):
    X = np.column_stack([np.ones(len(y)), Xv])
    names = ["const"] + list(target_cols)
    j = names.index(target)
    b, XtXi, e, N, k = ols(X, y)
    out = {}
    out["classical"] = b[j], np.sqrt((e@e)/(N-k) * XtXi[j,j])
    # HC1 (fixed 2026-12-07: previous version multiplied the HC0 meat by the
    # leverage h_i, shrinking SEs by ~sqrt(k/N) ~ 0.08x. HC0 meat = X' diag(e^2) X.)
    meat = (X * (np.asarray(e)**2)[:,None]).T @ X
    out["HC1"] = b[j], np.sqrt((XtXi @ meat @ XtXi)[j,j] * N/(N-k))
    # month cluster CR1
    G = cl.nunique()
    dfm = pd.DataFrame({"m": cl.values, "e": np.asarray(e)}); Xf = X
    meat2 = np.zeros((k,k))
    for m, idx in dfm.groupby("m").groups.items():
        u = Xf[list(idx)].T @ e[list(idx)]; meat2 += np.outer(u,u)
    out["cluster_month"] = b[j], np.sqrt((G/(G-1))*((N-1)/(N-k)) * (XtXi @ meat2 @ XtXi)[j,j])
    # Newey-West on time-sorted unique months (aggregate to month means is
    # wrong for panel; apply NW to cluster sums, bandwidth 4)
    agg = dfm.groupby("m").apply(lambda d: Xf[list(d.index)].T @ np.asarray(e)[list(d.index)], include_groups=False)
    agg = np.stack(agg.values); L = len(agg)
    S = agg.T @ agg
    for l in range(1, 5):
        w = 1 - l/5
        S += w * (agg[l:].T @ agg[:-l] + agg[:-l].T @ agg[l:])
    out["NW4"] = b[j], np.sqrt((XtXi @ S @ XtXi)[j,j])
    # wild cluster bootstrap (Rademacher, 999 draws, null-imposed on target)
    rng = np.random.default_rng(42)
    b0 = b.copy(); b0[j] = 0.0; e0 = y - X @ b0
    obs_t = b[j]/out["cluster_month"][1]
    cnt = 0; B = 999
    for _ in range(B):
        w = rng.choice([-1.0, 1.0], size=G)
        eb = np.asarray(e0) * cl.map(dict(zip(cl.unique(), w))).values
        bb = XtXi @ (X.T @ eb)
        tb = bb[j] / out["cluster_month"][1]
        if abs(tb) >= abs(obs_t): cnt += 1
    out["wild_boot"] = b[j], None, {"boot_p": (cnt+1)/(B+1)}
    return out

pan0, cols0 = panel(0); pan1, cols1 = panel(1)
target_cols = cols0
res = {}
for wname, pan, cols in [("same", pan0, cols0), ("post", pan1, cols1)]:
    Xv = pan[cols].values; y = (pan["flow_pct"]*100).values; cl = pan["key"]
    for t in ["risk_x_cbi", "cbi_jk", "mp_jk"]:
        r = five_se(Xv, y, cl, t)
        res[f"{wname}:{t}"] = {
            "beta": float(r["classical"][0]),
            "se": {k: (float(v[1]) if v[1] is not None else None) for k, v in r.items()},
            "p_classical": float(2*stats.norm.sf(abs(r["classical"][0]/r["classical"][1]))),
            "p_cluster": float(2*stats.t.sf(abs(r["cluster_month"][0]/r["cluster_month"][1]), cl.nunique()-1)),
            "p_wild": float(r["wild_boot"][2]["boot_p"]),
        }
        v = res[f"{wname}:{t}"]
        print(f"{wname}:{t:12s} beta {v['beta']:+8.3f} | se C {v['se']['classical']:.3f} HC1 {v['se']['HC1']:.3f} CL {v['se']['cluster_month']:.3f} NW {v['se']['NW4']:.3f} | p CL {v['p_cluster']:.3f} wild {v['p_wild']:.3f}")

json.dump(res, open(f"{ROOT}/results/p3_five_se.json","w"), indent=1)
print("written results/p3_five_se.json")
