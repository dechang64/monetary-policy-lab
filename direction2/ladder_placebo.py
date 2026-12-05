# -*- coding: utf-8 -*-
"""Feature-matched ladder placebos for the H5 risk-ladder result.

Borrows the stratified/homophily placebo design of Yu (2026, PSP409) --
does the *economic* risk ladder do work that arbitrary or feature-based
orderings cannot? -- and applies it to the paper's headline flows result.

Test A (permutation).  The 1..7 risk ranks are randomly permuted across the
seven asset classes; the H5 pooled regression (Risk x CBI, month-clustered,
controls log_tna + flow_vol_12m) is re-estimated for each of 5,000 draws.
Reports the placebo distribution and the empirical two-sided p for the true
ladder.  Answers: is +5.28 special to the economic ladder, or does any
ladder give it?

Test B (feature ladders).  Three alternative orderings built WITHOUT the
economic ranking -- classes ranked by (i) mean 12m flow volatility,
(ii) mean lagged log TNA, (iii) mean |flow| activity -- run through the same
regression.  If the true ladder dominates, the result is not a mechanical
feature gradient.

Shock series: official JK (headline).  Windows: same / post / diff.
Seed 42.  Output: results/ladder_placebo.json + stdout table.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robustness_tests as RT  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results", "ladder_placebo.json")
CLASSES = list(RT.RISK.keys())
TRUE_RANK = RT.RISK
N_PERM = 5000
SEED = 42


def fit_ladder(p, rank_map, window_label):
    """H5 pooled regression under a given class->rank map."""
    q = p.copy()
    q["risk"] = q["asset_class"].map(rank_map)
    q["risk_x_mp"] = q["risk"] * q["mp_shock"]
    q["risk_x_cbi"] = q["risk"] * q["cbi_shock"]
    f = RT.ols(q, "flow", RT.H5_X, "cluster", "month_id")
    return {"beta": f["risk_x_cbi"]["beta"], "p": f["risk_x_cbi"]["p"],
            "n": int(f.n), "window": window_label}


def main():
    rng = np.random.default_rng(SEED)
    fomc = RT.load_fomc()
    jk = pd.read_csv(RT.JK_FILE)
    jk["date"] = pd.to_datetime(RT.JK_DATE_COL and jk[RT.JK_DATE_COL]).dt.normalize()
    jk = jk.set_index("date")[["mp_jk", "cbi_jk"]]
    fomc = fomc.join(jk, how="left")
    fomc["mp_shock"], fomc["cbi_shock"] = fomc["mp_jk"], fomc["cbi_jk"]

    agg = RT.load_flows(RT.FLOWS)
    feats = agg.groupby("asset_class").agg(
        mean_flow_vol=("flow_vol_12m", "mean"),
        mean_log_tna=("log_tna", "mean"),
        mean_abs_flow=("flow_pct", lambda s: s.abs().mean()))

    out = {"design": "feature-matched ladder placebos (Yu 2026 homophily design)",
           "shock_series": "official JK", "n_perm": N_PERM, "seed": SEED,
           "true_ladder": TRUE_RANK, "tests": {}}

    for w in ("same", "post", "diff"):
        p = RT.panel(agg, fomc, w)

        # -- Test A: permutation distribution ----------------------------
        true = fit_ladder(p, TRUE_RANK, w)
        placebos = np.empty(N_PERM)
        for i in range(N_PERM):
            perm = dict(zip(CLASSES, rng.permutation(np.arange(1, 8))))
            placebos[i] = fit_ladder(p, perm, w)["beta"]
        emp_p = float(np.mean(np.abs(placebos) >= abs(true["beta"])))
        pos_sig = 0.0  # share of placebo runs "significant" at 5%
        # (coefficient magnitude alone is the placebo statistic; significance
        #  of placebos is summarised by the p-quantiles below)
        out["tests"][w] = {
            "true": true,
            "placebo_mean": float(placebos.mean()),
            "placebo_sd": float(placebos.std()),
            "placebo_p975": float(np.quantile(placebos, 0.975)),
            "placebo_p025": float(np.quantile(placebos, 0.025)),
            "empirical_p_two_sided": emp_p,
        }
        print(f"[{w}] true {true['beta']:+.3f} (p {true['p']:.3f}) | "
              f"placebo mean {placebos.mean():+.3f} sd {placebos.std():.3f} "
              f"| 95% [{np.quantile(placebos, 0.025):+.3f}, "
              f"{np.quantile(placebos, 0.975):+.3f}] "
              f"| empirical p {emp_p:.4f}")

        if w == "same":
            # -- Test B: feature ladders (same window only) ----------------
            fb = {}
            ladders = {
                "flow_vol_ladder": feats["mean_flow_vol"].rank(method="first").astype(int).to_dict(),
                "tna_ladder": feats["mean_log_tna"].rank(method="first").astype(int).to_dict(),
                "abs_flow_ladder": feats["mean_abs_flow"].rank(method="first").astype(int).to_dict(),
            }
            for name, lm in ladders.items():
                fb[name] = fit_ladder(p, lm, w)
                print(f"[{w}] feature ladder {name:18s} "
                      f"{fb[name]['beta']:+.3f} (p {fb[name]['p']:.3f})")
            out["feature_ladders"] = fb

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("written ->", OUT)


if __name__ == "__main__":
    main()
