"""Rebuild the dove/hawk class-level table (Referee Major 6, P0).

The original flow_class_response_v1.json has no surviving generation script and
its N=432 contradicts the text's "245 months". This v2 is fully reproducible:

  panel:  flows_by_class_month_v8.csv (class-month, 2006-2026)
  shocks: data/jk_official/.../shocks_fed_jk_m.csv (official JK monthly MP_pm/CBI_pm)

Symbol convention (Section 3.1, explicit):
  positive CBI_pm = favourable economic news (rates and stocks move together UP)
  favourable CBI  = max(CBI_pm, 0)   adverse CBI = min(CBI_pm, 0)
  regression per class: flow ~ favourable + adverse + linear trend, month-clustered

Also re-runs the v1 labels (Dove=min(CBI,0), Hawk=max(CBI,0)) to identify which
definition generated the v1 numbers.
Output: direction2/flow_class_response_v2.json
"""
import json, os, sys
import numpy as np, pandas as pd

ROOT = "/home/z/my-project/monetary-policy-lab"
sys.path.insert(0, os.path.join(ROOT, "direction2"))
import robustness_tests as RT

JK_M = os.path.join(ROOT, "data/jk_official/jkshocks_update_fed_202401-main/shocks_fed_jk_m.csv")
OUT = os.path.join(ROOT, "direction2/flow_class_response_v2.json")

RISK = RT.RISK
ORDER = sorted(RISK, key=RISK.get)

jm = pd.read_csv(JK_M)
jm["month"] = pd.to_datetime(dict(year=jm.year, month=jm.month, day=1))
jm = jm.set_index("month")[["MP_pm", "CBI_pm"]]

agg = RT.load_flows()
a = agg.copy()
a["month_key"] = a["month"].dt.to_period("M").dt.to_timestamp()
months_avail = set(jm.index.unique())
print("class panel:", len(a), "months", a["month"].min().date(), "->", a["month"].max().date())
print("JK monthly series:", len(jm), "months", jm.index.min().date(), "->", jm.index.max().date())

results = []
for ac in ORDER:
    q = a[a["asset_class"] == ac].copy()
    q["month_key"] = q["month"].dt.to_period("M").dt.to_timestamp()
    q = q.merge(jm, left_on="month_key", right_index=True, how="inner")
    q["flow"] = q["flow_pct"] * 100
    q["favourable"] = q["CBI_pm"].clip(lower=0)
    q["adverse"] = q["CBI_pm"].clip(upper=0)
    # v1-label variants for provenance check
    q["dove_v1"] = q["CBI_pm"].clip(upper=0)
    q["hawk_v1"] = q["CBI_pm"].clip(lower=0)
    q["trend"] = np.arange(len(q))
    d = q.dropna(subset=["flow", "CBI_pm"])
    for shock, xs in [("favourable", ["favourable", "adverse", "trend"]),
                      ("v1_dove_min", ["dove_v1", "trend"]),
                      ("v1_hawk_max", ["hawk_v1", "trend"])]:
        f = RT.ols(d, "flow", xs, "cluster", "month_key")
        beta = f[{"favourable": "favourable", "v1_dove_min": "dove_v1", "v1_hawk_max": "hawk_v1"}[shock]]
        results.append({"asset_class": ac, "risk": RISK[ac], "shock": shock,
                        "beta": round(float(beta["beta"]), 6), "se": round(float(beta["se"]), 6),
                        "p": round(float(beta["p"]), 4), "n": int(f.n), "months": int(len(d))})

json.dump(results, open(OUT, "w"), indent=1)
print("written", OUT)

# --- comparison table: v2 favourable vs v1 dove, side by side ---
r = pd.DataFrame(results)
fav = r[r["shock"] == "favourable"].set_index("asset_class")
d1 = r[r["shock"] == "v1_dove_min"].set_index("asset_class")
h1 = r[r["shock"] == "v1_hawk_max"].set_index("asset_class")
print("\n{:28s} {:>10s} {:>10s} {:>10s} {:>8s}".format("class", "v2_fav", "v1_dove", "v1_hawk", "n_months"))
for ac in ORDER:
    print("{:28s} {:>10.5f} {:>10.5f} {:>10.5f} {:>8d}".format(
        ac, fav.loc[ac, "beta"], d1.loc[ac, "beta"], h1.loc[ac, "beta"], int(fav.loc[ac, "months"])))
