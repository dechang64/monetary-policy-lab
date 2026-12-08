"""P4 fix (reviewer #19): predictive returns test -- the JF revival key.
Chain: CBI shock (t) -> class flow (t) -> future class return (t+h), h=1..3.
Competing readings:
  - price pressure:   CBI drives flow, flow pushes NEXT month's return up
  - return chasing:   flow follows past return; future return shows reversal
  - information:      CBI predicts future returns independent of flow
Spec: ret_{i,t+h} = a + b1*CBI_t + b2*flow_pct_{i,t} + b3*ret_{i,t} + FE,
month-clustered SEs (cross-class correlation within month). Also lagged-flow
h=1..3 with flow measured at t (no CBI, pure pressure test).
Outputs: results/p4_predictive.json"""
import io, re, json
import numpy as np, pandas as pd
from scipy import stats

ROOT = "/home/z/my-project/monetary-policy-lab"
src = open(f"{ROOT}/direction2/run_flow_chapter_local.py", encoding="utf-8").read()
fomc = pd.read_csv(io.StringIO(re.search(r'FOMC_DATA = r"""(.*?)"""', src, re.S).group(1).strip()),
                   parse_dates=["date"]).set_index("date")
jk = pd.read_csv(f"{ROOT}/data/jk_shocks_meeting.csv", parse_dates=["date"]).set_index("date")
fomc = fomc.join(jk, how="left"); fomc = fomc[fomc["cbi_jk"].notna()].reset_index()
fomc["month"] = fomc["date"].dt.to_period("M")
sh = fomc.groupby("month")[["mp_jk","cbi_jk"]].last()

ret = pd.read_csv("/home/z/my-project/upload/6b15f790f08fcf3c508c36da_class_returns_month.csv",
                  parse_dates=["caldt"])
ret["month"] = ret["caldt"].dt.to_period("M")
fl = pd.read_csv(f"{ROOT}/direction2/flow_rerun_output_v8/flows_by_class_month_v8.csv")
fl["month"] = pd.to_datetime(fl["month"]).dt.to_period("M")
fl = fl[["asset_class","month","flow_pct","log_tna","flow_vol_12m"]]

pan = ret.merge(fl, on=["asset_class","month"], how="left").merge(sh, on="month", how="left")
pan = pan.sort_values(["asset_class","month"]).reset_index(drop=True)
for h in range(1, 4):
    pan[f"ret_{h}"] = pan.groupby("asset_class")["ret_ew"].shift(-h)
    pan[f"ret_vw_{h}"] = pan.groupby("asset_class")["ret_vw"].shift(-h)
pan["ret_0"] = pan["ret_ew"]

def month_cluster_ols(df, y, X):
    d = df.dropna(subset=[y]+X).copy()
    dm = pd.get_dummies(d["asset_class"], prefix="c", drop_first=True, dtype=float)
    Xm = np.column_stack([np.ones(len(d)), d[X].values, dm.values])
    yv = d[y].values * 100.0
    k = Xm.shape[1]; XtXi = np.linalg.pinv(Xm.T @ Xm)
    b = XtXi @ (Xm.T @ yv); e = yv - Xm @ b
    months = d["month"]; G = months.nunique()
    meat = np.zeros((k, k))
    for m, idx in pd.DataFrame({"m": months.values, "e": e}).groupby("m").groups.items():
        u = Xm[list(idx)].T @ e[list(idx)]; meat += np.outer(u, u)
    V = (G/(G-1)) * ((len(d)-1)/(len(d)-k)) * (XtXi @ meat @ XtXi)
    j = 1 + X.index("cbi_jk"); j2 = 1 + X.index("flow_pct"); j3 = 1 + X.index("ret_0")
    out = {"n": len(d), "G": G}
    for name, jj in [("cbi", j), ("flow", j2), ("ret_0", j3)]:
        se = np.sqrt(V[jj, jj])
        out[name] = {"beta": float(b[jj]), "se": float(se),
                     "p": float(2*stats.t.sf(abs(b[jj]/se), G-1))}
    return out

X = ["cbi_jk", "flow_pct", "ret_0", "log_tna", "flow_vol_12m"]
res = {}
for h in range(1, 4):
    res[f"h{h}_ew"] = month_cluster_ols(pan, f"ret_{h}", X)
    res[f"h{h}_vw"] = month_cluster_ols(pan, f"ret_vw_{h}", X)
    r = res[f"h{h}_ew"]; v = res[f"h{h}_vw"]
    print(f"h={h} EW : CBI {r['cbi']['beta']:+.3f} (p={r['cbi']['p']:.3f}) | "
          f"flow {r['flow']['beta']:+.3f} (p={r['flow']['p']:.3f}) | lagret {r['ret_0']['beta']:+.3f} (p={r['ret_0']['p']:.3f}) n={r['n']}")
    print(f"h={h} VW : CBI {v['cbi']['beta']:+.3f} (p={v['cbi']['p']:.3f}) | "
          f"flow {v['flow']['beta']:+.3f} (p={v['flow']['p']:.3f}) n={v['n']}")
json.dump(res, open(f"{ROOT}/results/p4_predictive.json", "w"), indent=1)
print("written results/p4_predictive.json")
