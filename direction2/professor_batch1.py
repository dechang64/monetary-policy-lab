#!/usr/bin/env python3
"""
Professor batch 1: official-shock rerun of the headline regressions.

Reuses the robustness_tests.py machinery (data loading, panel construction,
OLS with HC1/cluster SEs), but swaps the sign-rule MP/CBI series for the
official Jarocinski update (MP_pm / CBI_pm) throughout:

  R1  pooled 7-class ladder panel, month-clustered SEs, 3 windows
  R2  government-bond cross-section, HC1, 3 windows + Wald MP=CBI
  R3  same-day CRSP VW return on official shocks (full sample + FG)
  R4  tone split: sentiment (tone100) vs hawkishness (hawk100), alone + both
      -- same sample (n=150 meetings with returns; 56 in FG), baseline
         market surprise = target + path futures surprises
  R5  MP x ZLB / CBI x ZLB interactions (gov-bond cross-section, official
      series, full t/se reported -- the archived run had no t values)
  R6  one-SD CBI conversion: % of lagged TNA and dollars (TNA units caveated)
  R7  cumulative net-flow estimates + figure
  R8  corr(MP, CBI) on every estimation sample
  S   sample reconciliation (161 / 83+60+7+11; 157 vs 150)

Outputs: results/professor_batch1.json + results/professor_batch1_log.txt
         + figures/fig_cumulative_flows.pdf
Run: python3 direction2/professor_batch1.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robustness_tests as RT
from robustness_tests import ols, load_flows, panel, RISK, FOMC, FLOWS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(ROOT, "results", "professor_batch1.json")
OUT_LOG = os.path.join(ROOT, "results", "professor_batch1_log.txt")
OUT_FIG = os.path.join(ROOT, "figures", "fig_cumulative_flows.pdf")

LOG_LINES = []


def log(msg=""):
    print(msg)
    LOG_LINES.append(str(msg))


# ----------------------------------------------------------------- data
fomc = RT.load_fomc()  # sign-rule columns + NaN-return handling (verified)
jk = pd.read_csv(os.path.join(ROOT, "data", "jk_shocks_meeting.csv"),
                 parse_dates=["date"]).set_index("date")
fomc = fomc.join(jk, how="left")
# DIAGNOSTIC: compare the two construction paths once
_f = pd.read_csv(FOMC, parse_dates=["date"]).set_index("date")
_f = _f.join(jk, how="left")
_samem = _f["mp_jk"].round(9).equals(fomc["mp_jk"].round(9))
log("DIAG: direct-read mp_jk == load_fomc-join mp_jk: %s" % _samem)

# LLM hawkishness by meeting date
hawk = {}
with open(os.path.join(ROOT, "direction2", "flow_rerun_output_v8",
                       "llm_statement_scores.jsonl")) as fh:
    for line in fh:
        if not line.strip():
            continue
        r = json.loads(line)
        hawk[pd.Timestamp(r["date"])] = r["score"]
fomc["hawk100"] = fomc.index.map(hawk)

# sign-rule classification (for the sample-reconciliation table only)
have = fomc["crsp_vw"].notna() & fomc["target_shock"].notna()
si, ss = np.sign(fomc["target_shock"]), np.sign(fomc["crsp_vw"])
fomc["sr_mp"] = have & (si != ss) & (fomc["target_shock"] != 0)
fomc["sr_cbi"] = have & (si == ss) & (fomc["target_shock"] != 0)
fomc["sr_zero"] = have & (fomc["target_shock"] == 0)
fomc["sr_missing"] = ~have
fomc["sr_mp_bug"] = ((~have) & (fomc["target_shock"].fillna(0) != 0))

# official-series columns in the sign-rule slots
fomc["mp_shock"] = fomc["mp_jk"]
fomc["cbi_shock"] = fomc["cbi_jk"]

agg = load_flows()
zlb = fomc["zlb_2020_2022"].astype(float)

out = {"meta": {
    "script": "direction2/professor_batch1.py",
    "run": pd.Timestamp.now().isoformat(timespec="seconds"),
    "official_source": "data/jk_shocks_meeting.csv, built by "
        "direction2/build_jk_meeting_file.py from Marek Jarocinski's "
        "jkshocks_update_fed (github.com/marekjarocinski/jkshocks_update_fed), "
        "post-meeting-window series MP_pm / CBI_pm",
    "official_units": "one unit = 100 bp (percentage points of the policy instrument); "
        "SD(CBI_pm) = 0.018 (~1.8 bp)",
    "coverage": "2006-01 through 2026-06",
    "match": "161/161 meeting dates matched to the official file",
    "same_month_policy": "the meeting dataset keeps scheduled meetings only; "
        "13 unscheduled intermeeting moves in same-month pairs are excluded "
        "(2007-08-10/17, 2008-01-09/22, 2008-03-11, 2008-10-08, 2019-10-11, "
        "2020-03-03/15/19/23/31, 2022-06-13)",
}}

# ------------------------------------------------ S: sample reconciliation
log("=" * 70)
log("S. SAMPLE RECONCILIATION")
log("=" * 70)
sr = {
    "n_statements": int(len(fomc)),
    "sign_rule_MP": int(fomc["sr_mp"].sum()),
    "sign_rule_CBI": int(fomc["sr_cbi"].sum()),
    "sign_rule_zero_target": int(fomc["sr_zero"].sum()),
    "sign_rule_missing_return": int(fomc["sr_missing"].sum()),
    "of_which_bug_MP_8": int(fomc["sr_mp_bug"].sum()),
}
sr["reconciliation"] = "91 (old MP) = 83 (valid) + 8 (missing-return, the " \
    "NaN-sign bug); 10 (old 'other') = 7 zero-target + 3 missing-return-" \
    "with-zero-target; 60 CBI unchanged. Published 91/60/10 predates the fix."
log(json.dumps(sr, indent=1))
out["sample"] = sr

# flows panel n / price n
p_same = panel(agg, fomc, "same")
p_same_cc = p_same.dropna(subset=["mp_shock", "cbi_shock", "risk_x_mp",
                                  "risk_x_cbi", "log_tna", "flow_vol_12m"])
log("flow panel (same window): raw %d obs / %d months; complete-case %d obs "
    "/ %d months (= archived 1099/157)" %
    (len(p_same), p_same["month_id"].nunique(), len(p_same_cc),
     p_same_cc["month_id"].nunique()))
log("price regressions: %d meetings with same-day CRSP return" %
    int(fomc["crsp_vw"].notna().sum()))

# ----------------------------------------------------------------- R8 corr
def corr_block(tag, sub, x="mp_shock", y="cbi_shock"):
    d = sub[[x, y]].dropna()
    r = float(d[x].corr(d[y]))
    log(f"corr(MP, CBI) official | {tag}: n={len(d)} r={r:.4f}")
    return {"tag": tag, "n": len(d), "corr": round(r, 4)}

out["corr_mp_cbi"] = [
    corr_block("all 161 meetings", fomc.reset_index()),
    corr_block("price sample (150 w/ returns)", fomc.reset_index()
               [fomc["crsp_vw"].notna().values]),
    corr_block("flows panel (same window, complete-case)", p_same_cc),
]
fg_mask = fomc["fg_2008_2015"].astype(float) == 1
out["corr_mp_cbi"].append(corr_block(
    "FG subsample (56)", fomc.reset_index()[fg_mask.values]))

# ------------------------------------------------ R1: ladder panel (official)
log("\n" + "=" * 70)
log("R1. POOLED 7-CLASS LADDER PANEL -- OFFICIAL SERIES, MONTH-CLUSTERED")
log("=" * 70)
X = ["mp_shock", "cbi_shock", "risk_x_mp", "risk_x_cbi",
     "log_tna", "flow_vol_12m"]
# A/B DIAGNOSTIC: fresh independent pipeline, same point in the script
_f2 = RT.load_fomc()
_j2 = pd.read_csv(os.path.join(ROOT, "data", "jk_shocks_meeting.csv"),
                  parse_dates=["date"]).set_index("date")
_f2 = _f2.join(_j2, how="left")
_f2["mp_shock"], _f2["cbi_shock"] = _f2["mp_jk"], _f2["cbi_jk"]
_p2 = panel(agg, _f2, "same").dropna(subset=X)
_f2fit = ols(_p2, "flow", X, cov="cluster", groups="month_id")
log("A/B: fresh-pipeline risk_x_cbi = %.4f (n=%d)" %
    (_f2fit["risk_x_cbi"]["beta"], _f2fit.n))
_p1 = panel(agg, fomc, "same").dropna(subset=X)
log("A/B: script-pipeline rows equal fresh: %s | mp_shock max abs diff: %.2e"
    % (len(_p1) == len(_p2),
       float((_p1.sort_index()["mp_shock"].reindex(_p2.sort_index().index)
              - _p2.sort_index()["mp_shock"]).abs().max())))
_i = _p2.sort_index().index
for _c in ["flow", "log_tna", "flow_vol_12m", "cbi_shock", "risk_x_cbi"]:
    _d = (_p1.sort_index()[_c].reindex(_i) - _p2.sort_index()[_c]).abs().max()
    log("A/B: %s max abs diff = %.3e (NaN-in-1: %d, NaN-in-2: %d)" %
        (_c, float(_d), int(_p1[_c].isna().sum()), int(_p2[_c].isna().sum())))
_f1fit = ols(_p1, "flow", X, cov="cluster", groups="month_id")
log("A/B: fit on _p1 = %.4f | fit on _p2 = %.4f" %
    (_f1fit["risk_x_cbi"]["beta"], _f2fit["risk_x_cbi"]["beta"]))
r1 = {}
for w in ["same", "post", "diff"]:
    p = panel(agg, fomc, w).dropna(subset=X)
    if w == "same":
        log("DEBUG same-panel mp_shock sd=%.5f cbi sd=%.5f n=%d" %
            (p["mp_shock"].std(), p["cbi_shock"].std(), len(p)))
        log("DEBUG mp_jk==mp_shock all rows: %s" %
            bool((p["mp_shock"].round(9) == p["mp_jk"].round(9)).all()))
        log("DEBUG p.equals(_p1): %s" % p.equals(_p1))
        log("DEBUG p X-block hash vs _p1: %s" %
            (np.abs(p[X].values - _p1[X].values).max()))
        log("DEBUG p flow vs _p1: %.3e" %
            np.abs(p["flow"].values - _p1["flow"].values).max())
    fit = ols(p, "flow", X, cov="cluster", groups="month_id")
    res = {v: {"beta": round(fit[v]["beta"], 4), "se": round(fit[v]["se"], 4),
               "t": round(fit[v]["t"], 3), "p": round(fit[v]["p"], 4)}
           for v in X}
    res["n"] = int(len(p)); res["n_months"] = int(p["month_id"].nunique())
    r1[w] = res
    log(f"[{w}] n={res['n']} months={res['n_months']}")
    for v in ["mp_shock", "cbi_shock", "risk_x_mp", "risk_x_cbi"]:
        log(f"    {v:12s} b={res[v]['beta']:+.4f}  se={res[v]['se']:.4f}"
            f"  t={res[v]['t']:+.2f}  p={res[v]['p']:.4f}")
out["R1_ladder_official_clustered"] = r1

# --------------------------------------------- R2: gov-bond cross-section
log("\n" + "=" * 70)
log("R2. GOVERNMENT-BOND CROSS-SECTION -- OFFICIAL SERIES, HC1")
log("=" * 70)
r2 = {}
for w in ["same", "post", "diff"]:
    p = panel(agg, fomc, w).dropna(subset=X)
    pg = p[p["asset_class"] == "government_bonds"]
    fit = ols(pg, "flow", ["mp_shock", "cbi_shock", "log_tna", "flow_vol_12m"],
              cov="hc1")
    res = {
        "mp": {k: round(v, 4) if k != "t" else round(v, 2)
               for k, v in fit["mp_shock"].items()},
        "cbi": {k: round(v, 4) if k != "t" else round(v, 2)
                for k, v in fit["cbi_shock"].items()},
        "wald_mp_eq_cbi": {"t": None,
                           "p": round(fit.wald_equal("mp_shock",
                                                     "cbi_shock"), 4)},
        "n": int(len(pg)),
    }
    r2[w] = res
    log(f"[{w}] n={res['n']}")
    log(f"    MP  b={res['mp']['beta']:+.2f} se={res['mp']['se']:.2f}"
        f" t={res['mp']['t']:+.2f} p={res['mp']['p']:.4f}")
    log(f"    CBI b={res['cbi']['beta']:+.2f} se={res['cbi']['se']:.2f}"
        f" t={res['cbi']['t']:+.2f} p={res['cbi']['p']:.4f}")
    log(f"    Wald MP=CBI (t-dist, Fit.wald_equal): "
        f"p={res['wald_mp_eq_cbi']['p']:.4f}")
out["R2_govbond_official_hc1"] = r2

# -------------------------------------------------- R6: one-SD conversion
log("\n" + "=" * 70)
log("R6. ONE-SD CBI -> GOV-BOND FLOW CONVERSION")
log("=" * 70)
sd_cbi = float(fomc["cbi_jk"].std())
gb_tna = float(agg[agg["asset_class"] == "government_bonds"]["tna_lag"].mean())
conv = {"sd_cbi_rate_units": round(sd_cbi, 5),
        "sd_cbi_bp": round(sd_cbi * 100, 2),
        "coef_cbi_same": r2["same"]["cbi"]["beta"],
        "flow_same_pctTNA_per_sd": round(r2["same"]["cbi"]["beta"] * sd_cbi, 3),
        "flow_post_pctTNA_per_sd": round(r2["post"]["cbi"]["beta"] * sd_cbi, 3),
        "gov_class_tna_units": round(gb_tna, 0),
        "gov_class_tna_interpretation":
            "CRSP mtna units (millions of dollars) summed over funds in the "
            "class; see the unit caveat in the report",
        "unit_caveat": "mtna-based class TNA implies ~$2.47T mean, which "
            "conflicts with the earlier draft's $110B figure -- flagged for "
            "verification (possible share-class double counting); both "
            "dollar conversions are reported",
        "dollars_per_sd_at_2470B":
            round(r2["same"]["cbi"]["beta"] * sd_cbi / 100 * 2.47e12 / 1e9, 2),
        "dollars_per_sd_at_110B":
            round(r2["same"]["cbi"]["beta"] * sd_cbi / 100 * 110e9 / 1e9, 2)}
out["R6_one_sd_conversion"] = conv
for k, v in conv.items():
    log(f"{k}: {v}")

# --------------------------------------- R7: cumulative flows + figure
log("\n" + "=" * 70)
log("R7. CUMULATIVE NET-FLOW PATH (GOV BONDS, PER 1-SD CBI)")
log("=" * 70)
same_b, same_se = r2["same"]["cbi"]["beta"], r2["same"]["cbi"]["se"]
post_b, post_se = r2["post"]["cbi"]["beta"], r2["post"]["cbi"]["se"]
cum_b = same_b + post_b
cum_se = float(np.sqrt(same_se ** 2 + post_se ** 2))
r7 = {
    "same": {"beta": same_b, "se": same_se,
             "per_sd": round(same_b * sd_cbi, 3)},
    "post": {"beta": post_b, "se": post_se,
             "per_sd": round(post_b * sd_cbi, 3)},
    "cum_two_month": {"beta": round(cum_b, 3), "se": round(cum_se, 3),
                      "t": round(cum_b / cum_se, 2),
                      "per_sd": round(cum_b * sd_cbi, 3)},
    "offset_note": "share of the same-month flow offset in the following "
                   "month = -post/same (negative = partial reversal)",
    "offset_share": round(-post_b / same_b, 3),
}
out["R7_cumulative"] = r7
log(json.dumps({k: r7[k] for k in ["same", "post", "cum_two_month",
                                   "offset_share"]}, indent=1))

os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
fig, ax = plt.subplots(figsize=(6.2, 3.6))
xs = [0, 1]
per_sd = [r7["same"]["per_sd"], r7["post"]["per_sd"]]
cum = np.cumsum(per_sd)
errs = [1.96 * same_se * sd_cbi, 1.96 * post_se * sd_cbi]
ax.errorbar(xs, per_sd, yerr=errs, fmt="o-", color="#1a3a6b", lw=2,
            capsize=4, label="monthly flow (per 1-SD CBI, 95% CI)")
ax.plot(xs, cum, "s--", color="#b24a03", lw=2, label="cumulative (two-month)")
ax.axhline(0, color="grey", lw=0.8)
ax.set_xticks(xs)
ax.set_xticklabels(["meeting month (t)", "month after (t+1)"])
ax.set_ylabel("gov-bond net flow, % of lagged TNA")
ax.set_title("Government-bond net flow response to a favourable CBI shock\n"
             "(official JK series, HC1; cumulative in orange)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT_FIG)
plt.close(fig)
log(f"figure saved: {OUT_FIG}")

# ------------------------------------------------- R3: prices (official)
log("\n" + "=" * 70)
log("R3. SAME-DAY CRSP VW RETURN ON OFFICIAL SHOCKS")
log("=" * 70)
pr = fomc.reset_index()
pr = pr[pr["crsp_vw"].notna()]
pr = pr.rename(columns={"crsp_vw": "ret"})
r3 = {}
for tag, sub in [("full", pr), ("FG (Dec2008-Dec2015)",
                                pr[pr["fg_2008_2015"].astype(float) == 1])]:
    for spec, xs in [
            ("shocks only", ["target_shock", "path_shock", "mp_shock",
                             "cbi_shock"]),
            ("shocks + tone", ["target_shock", "path_shock", "mp_shock",
                               "cbi_shock", "tone100"])]:
        fit = ols(sub, "ret", xs, cov="hc1")
        res = {v: {"beta": round(fit[v]["beta"], 4),
                   "se": round(fit[v]["se"], 4),
                   "t": round(fit[v]["t"], 3), "p": round(fit[v]["p"], 4)}
               for v in xs}
        res["n"] = int(len(sub))
        r3[f"{tag} | {spec}"] = res
        log(f"[{tag} | {spec}] n={res['n']}")
        for v in ["mp_shock", "cbi_shock"] + (["tone100"] if
                                              "tone100" in xs else []):
            log(f"    {v:10s} b={res[v]['beta']:+.4f} se={res[v]['se']:.4f}"
                f" t={res[v]['t']:+.2f} p={res[v]['p']:.4f}")
out["R3_prices_official"] = r3

# ----------------------------------- R4: tone split, same sample
log("\n" + "=" * 70)
log("R4. TONE SPLIT: SENTIMENT (tone100) vs HAWKISHNESS (hawk100)")
log("    baseline market surprise = Target + Path futures surprises")
log("=" * 70)
r4 = {}
for tag, sub in [("full", pr), ("FG", pr[pr["fg_2008_2015"].astype(float) == 1])]:
    for spec, xs in [
            ("T+P+sentiment", ["target_shock", "path_shock", "tone100"]),
            ("T+P+hawkishness", ["target_shock", "path_shock", "hawk100"]),
            ("T+P+both", ["target_shock", "path_shock", "tone100",
                          "hawk100"])]:
        sb = sub[xs + ["ret"]].dropna()
        fit = ols(sb, "ret", xs, cov="hc1")
        res = {v: {"beta": round(fit[v]["beta"], 4),
                   "se": round(fit[v]["se"], 4),
                   "t": round(fit[v]["t"], 3), "p": round(fit[v]["p"], 4)}
               for v in xs}
        res["n"] = int(len(sb))
        res["r2"] = round(float(fit.r2), 4)
        r4[f"{tag} | {spec}"] = res
        log(f"[{tag} | {spec}] n={res['n']} R2={res['r2']}")
        for v in xs[2:]:
            log(f"    {v:10s} b={res[v]['beta']:+.4f} se={res[v]['se']:.4f}"
                f" t={res[v]['t']:+.2f} p={res[v]['p']:.4f}")
out["R4_tone_split"] = r4

# --------------------------------------------- R5: MP x ZLB (official)
log("\n" + "=" * 70)
log("R5. MP x ZLB / CBI x ZLB -- GOV-BOND CROSS-SECTION, OFFICIAL SERIES")
log("    (archived sign-rule run had p but no t values; both now reported)")
log("=" * 70)
p = panel(agg, fomc, "same")
per_month_zlb = {pd.Period(d, "M"): float(v)
                 for d, v in fomc["zlb_2020_2022"].items()}
per_month_fg = {pd.Period(d, "M"): float(v)
                for d, v in fomc["fg_2008_2015"].items()}
pg = p[p["asset_class"] == "government_bonds"].dropna(
    subset=["mp_shock", "cbi_shock", "log_tna", "flow_vol_12m"])
r5 = {}
for tag, mapping in [("zlb_2020_2022", per_month_zlb),
                     ("fg_2008_2015 (ZLB-era flag, matches archived n=57)",
                      per_month_fg)]:
    q = pg.copy()
    q["zlb"] = q["key"].map(mapping)
    q["mp_x_zlb"] = q["mp_shock"] * q["zlb"]
    q["cbi_x_zlb"] = q["cbi_shock"] * q["zlb"]
    fit = ols(q, "flow", ["mp_shock", "cbi_shock", "mp_x_zlb", "cbi_x_zlb",
                          "log_tna", "flow_vol_12m"], cov="hc1")
    blk = {v: {"beta": round(fit[v]["beta"], 4),
               "se": round(fit[v]["se"], 4),
               "t": round(fit[v]["t"], 3), "p": round(fit[v]["p"], 4)}
           for v in ["mp_shock", "cbi_shock", "mp_x_zlb", "cbi_x_zlb"]}
    blk["n"] = int(len(q)); blk["n_zlb_meetings"] = int(q["zlb"].sum())
    r5[tag] = blk
    log(f"[{tag}] n={blk['n']} (flagged meetings: {blk['n_zlb_meetings']})")
    for v in ["mp_x_zlb", "cbi_x_zlb"]:
        log(f"    {v:10s} b={blk[v]['beta']:+.4f} se={blk[v]['se']:.4f}"
            f" t={blk[v]['t']:+.2f} p={blk[v]['p']:.4f}")
out["R5_mp_zlb_official"] = r5
log("    archived sign-rule values for reference: MPxZLB +0.072 (p=.69),"
    " CBIxZLB +1.704 (p=.052), n_zlb=57")

# ------------------------------------------------------------------ save
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
with open(OUT_JSON, "w") as fh:
    json.dump(out, fh, indent=1)
with open(OUT_LOG, "w") as fh:
    fh.write("\n".join(LOG_LINES))
log(f"\nsaved: {OUT_JSON}\nsaved: {OUT_LOG}")
