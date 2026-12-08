"""P0 fix (reviewer Major #1): CBI mechanically comoves with announcement-day
stock returns (JK construction, c~(i-r)/2). Equity-class flow response may be
return-chasing, not information revelation. Two orthogonalizations:
  S1: CBI residualized on announcement-day CRSP VW return (same window as JK
      split) -> rerun ladder (same/post), month-clustered.
  S2: keep raw CBI but add risk x CRSP-VW interaction (per-rung return control).
Plus permutation test (5,000 reshuffles of the risk ranking) on both specs.
Data: local WRDS dump flows_by_class_month_v8.csv + official JK series + FOMC_DATA
(same-day CRSP VW). No WRDS connection needed."""
import io, re, json, itertools
import numpy as np, pandas as pd

ROOT = "/home/z/my-project/monetary-policy-lab"
RISK = {"government_bonds":1,"corporate_bonds":2,"real_assets":3,"large_cap_equity":4,
        "developed_market_equity":5,"emerging_market_equity":6,"small_cap_equity":7}

def ols_cluster(y, X, cl):
    X = X.copy(); y = y.copy()
    keep = X.notna().all(1) & y.notna()
    X, y, cl = X[keep], y[keep], cl[keep]
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ (X.T @ y)
    e = y - X @ b
    meat = np.zeros((X.shape[1], X.shape[1]))
    df = pd.DataFrame({"m": cl.values, "e": e.values})
    Xv = X.values
    for m, idx in df.groupby("m").groups.items():
        u = Xv[list(idx)].T @ e.values[list(idx)]
        meat += np.outer(u, u)
    G = cl.nunique(); k = X.shape[1]
    V = (G/(G-1)) * ((len(y)-1)/(len(y)-k)) * (XtXi @ meat @ XtXi)
    se = np.sqrt(np.diag(V))
    from scipy import stats
    t = b/se; p = 2*stats.t.sf(np.abs(t), G-1)
    return {"beta": dict(zip(X.columns, b)), "se": dict(zip(X.columns, se)),
            "p": dict(zip(X.columns, p)), "n": int(len(y)), "ncl": int(G)}

src = open(f"{ROOT}/direction2/run_flow_chapter_local.py", encoding="utf-8").read()
fomc = pd.read_csv(io.StringIO(re.search(r'FOMC_DATA = r"""(.*?)"""', src, re.S).group(1).strip()),
                   parse_dates=["date"]).set_index("date")
fomc["crsp_vw"] = pd.to_numeric(fomc["crsp_vw"], errors="coerce")/100.0
jk = pd.read_csv(f"{ROOT}/data/jk_shocks_meeting.csv", parse_dates=["date"]).set_index("date")
fomc = fomc.join(jk, how="left")
fomc = fomc[fomc["mp_jk"].notna() | fomc["cbi_jk"].notna()]
print("meetings with JK shocks:", len(fomc))

# S1 residualization (announcement-day CRSP VW, in decimals)
reg = fomc.dropna(subset=["cbi_jk", "crsp_vw"])
A = np.column_stack([np.ones(len(reg)), reg["crsp_vw"]])
for col in ["mp_jk", "cbi_jk"]:
    b = np.linalg.lstsq(A, reg[col], rcond=None)[0]
    fomc.loc[reg.index, col+"_o"] = reg[col] - A @ b
print("corr CBI raw vs resid:", np.corrcoef(reg["cbi_jk"], fomc.loc[reg.index,"cbi_jk_o"])[0,1].round(3))
print("corr CBI resid vs CRSP VW:", np.corrcoef(fomc.loc[reg.index,"cbi_jk_o"], reg["crsp_vw"])[0,1].round(3))

flows = pd.read_csv(f"{ROOT}/direction2/flow_rerun_output_v8/flows_by_class_month_v8.csv")
flows["month"] = pd.to_datetime(flows["month"])

def ladder(shift, resid=False, ret_control=False):
    a = flows.copy()
    a["key"] = (a["month"] - pd.DateOffset(months=shift)).dt.to_period("M")
    fm = fomc.reset_index().rename(columns={"date":"key"})
    fm["key"] = fm["key"].dt.to_period("M")
    pan = a.merge(fm, on="key", how="inner")
    pan["risk"] = pan["asset_class"].map(RISK)
    mp = "mp_jk_o" if resid else "mp_jk"
    cb = "cbi_jk_o" if resid else "cbi_jk"
    pan["risk_x_mp"], pan["risk_x_cbi"] = pan["risk"]*pan[mp], pan["risk"]*pan[cb]
    cols = [mp, cb, "risk_x_mp", "risk_x_cbi", "log_tna", "flow_vol_12m"]
    if ret_control:
        pan["crsp_vw_c"] = pan["crsp_vw"].fillna(0.0)
        pan["risk_x_ret"] = pan["risk"]*pan["crsp_vw_c"]
        cols += ["crsp_vw_c", "risk_x_ret"]
    pan = pan.dropna(subset=["flow_pct"]+cols)
    return ols_cluster(pan["flow_pct"]*100, pan[cols], pan["key"])

out = {}
for w, sh in [("same",0), ("post",1)]:
    out[f"raw_{w}"] = ladder(sh)
    out[f"orth_{w}"] = ladder(sh, resid=True)
    out[f"orthret_{w}"] = ladder(sh, resid=True, ret_control=True)
    out[f"retctl_{w}"] = ladder(sh, ret_control=True)

print("\n== Risk x CBI under four specs ==")
for k, v in out.items():
    rc = v["p"]["risk_x_cbi"]
    print(f"{k:12s} n={v['n']:4d} Risk x CBI {v['beta']['risk_x_cbi']:+8.3f} (p={rc:.3f})")

# Permutation: reshuffle risk ranking 5000x on raw_same and orth_same
def perm(spec_key, B=5000, seed=42):
    rng = np.random.default_rng(seed)
    base = out[spec_key]
    obs = base["beta"]["risk_x_cbi"]
    a = flows.copy()
    a["key"] = (a["month"] - pd.DateOffset(months=0)).dt.to_period("M")
    fm = fomc.reset_index().rename(columns={"date":"key"}); fm["key"]=fm["key"].dt.to_period("M")
    pan0 = a.merge(fm, on="key", how="inner")
    resid = spec_key.startswith("orth")
    mp = "mp_jk_o" if resid else "mp_jk"; cb = "cbi_jk_o" if resid else "cbi_jk"
    cnt = 0; vals=[]
    classes = list(RISK)
    for _ in range(B):
        perm_map = dict(zip(classes, rng.permutation(list(RISK.values()))))
        p = pan0.copy()
        p["risk"] = p["asset_class"].map(perm_map)
        p["risk_x_cbi"] = p["risk"]*p[cb]
        cols = [mp, cb, "risk_x_cbi", "log_tna", "flow_vol_12m"]
        p = p.dropna(subset=["flow_pct"]+cols)
        r = ols_cluster(p["flow_pct"]*100, p[cols], p["key"])
        vals.append(r["beta"]["risk_x_cbi"])
        if abs(r["beta"]["risk_x_cbi"]) >= abs(obs): cnt += 1
    return {"obs": obs, "emp_p_two_sided": (cnt+1)/(B+1), "B": B,
            "q90": float(np.quantile(vals,.9)), "q95": float(np.quantile(vals,.95))}

out["perm_raw_same"] = perm("raw_same")
out["perm_orth_same"] = perm("orth_same")
print("\n== Permutation (5,000 reshuffles of risk ranking) ==")
for k in ["perm_raw_same","perm_orth_same"]:
    v = out[k]
    print(f"{k}: obs {v['obs']:+.3f} emp_p={v['emp_p_two_sided']:.4f} q90={v['q90']:.3f}")

json.dump(out, open(f"{ROOT}/results/p0_orthogonalization.json","w"), indent=1, default=float)
print("\nwritten results/p0_orthogonalization.json")
