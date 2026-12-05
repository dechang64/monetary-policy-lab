"""Professor Batch 1 page: official-series rerun (Jarocinski MP_pm/CBI_pm).

Single data source: results/professor_batch1.json (commit 1e6d758),
produced by direction2/professor_batch1.py. Three-endpoint same-source:
paper tables, this page, and the professor's report all read the same
archived payload.
"""
import json
import os

import streamlit as st

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B1 = os.path.join(BASE, "results", "professor_batch1.json")
FIG = os.path.join(BASE, "figures", "fig_cumulative_flows.png")


def _load():
    if os.path.exists(B1):
        with open(B1) as fh:
            return json.load(fh)
    return None


def _coef_row(name, blk):
    c = blk[name]
    return {"term": name, "beta": c["beta"], "se": c["se"],
            "t": c.get("t"), "p": c["p"]}


def render():
    st.title("📐 Professor Batch 1: Official-Shock Series Rerun")
    st.info("**Contribution: asset allocation — where the money goes.** "
             "The measurement instrument is text; the object of study is "
             "portfolio reallocation across seven asset classes. Tone and "
             "sentiment serve as cross-checks on what the market prices, "
             "not as the paper's contribution.")
        st.caption("Jarociński (2024) official update MP_pm/CBI_pm as the primary "
               "specification · month-clustered SEs on the pooled ladder "
               "panel · HC1 on class cross-sections · archived payload "
               "`results/professor_batch1.json`")
    D = _load()
    if D is None:
        st.error("results/professor_batch1.json not found — run "
                 "`python direction2/professor_batch1.py` first.")
        return

    # ------------------------------------------------ sample reconciliation
    st.header("1 · Sample reconciliation")
    S = D["sample"]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"- **161 statements** = {S['sign_rule_MP']} MP (sign rule, "
            f"fixed) + {S['sign_rule_CBI']} CBI + "
            f"{S['sign_rule_zero_target']} zero-target + "
            f"{S['sign_rule_missing_return']} missing same-day return\n"
            f"- Published **91 MP** = 83 valid + 8 misclassified by the "
            f"NaN-sign bug (2025-26 meetings without returns)\n"
            f"- Published **'other 10'** = 7 zero-target + 3 no-return with "
            f"zero target")
    with c2:
        st.markdown(
            "- **157 meeting-months** = flow panel complete-case on "
            "controls (1,099 obs = 157 × 7 classes)\n"
            "- **150 meetings** = price regressions (11 meetings "
            "2025-01…2026-04 lack same-day CRSP returns)\n"
            "- Same-month policy: scheduled meetings only; 13 unscheduled "
            "intermeeting moves excluded (incl. 2020-03-03/15)")
    st.markdown("**corr(MP, CBI), official series, by estimation sample**")
    st.dataframe(
        [{"sample": c["tag"], "n": c["n"], "corr": c["corr"]}
         for c in D["corr_mp_cbi"]], hide_index=True)

    # ------------------------------------------------ ladder panel
    st.header("2 · Pooled 7-class ladder panel — official series, "
              "month-clustered")
    rows = []
    for w in ["same", "post", "diff"]:
        blk = D["R1_ladder_official_clustered"][w]
        for t in ["mp_shock", "cbi_shock", "risk_x_mp", "risk_x_cbi"]:
            r = _coef_row(t, blk)
            r["window"] = w
            rows.append(r)
    st.dataframe(rows, hide_index=True)
    st.caption("n = 1,099 / 1,106 / 1,099 across 157 / 158 / 157 "
               "meeting-months. Risk×CBI: +5.28 (p=.005), +3.45 (p=.006), "
               "−1.79 (p=.368) — reproduces the archived headline "
               "bit-for-bit.")

    # ------------------------------------------------ gov-bond + Wald
    st.header("3 · Government-bond cross-section — official series, HC1")
    g = D["R2_govbond_official_hc1"]
    rows = []
    for w in ["same", "post", "diff"]:
        for side in ["mp", "cbi"]:
            r = dict(g[w][side]); r["window"] = w; r["side"] = side.upper()
            rows.append(r)
        rows.append({"window": w, "side": "Wald MP=CBI",
                     "beta": None, "se": None, "t": None,
                     "p": g[w]["wald_mp_eq_cbi"]["p"], "n": g[w]["n"]})
    st.dataframe(rows, hide_index=True)

    # ------------------------------------------------ one-SD conversion
    st.header("4 · One-SD CBI → gov-bond flow")
    C = D["R6_one_sd_conversion"]
    st.markdown(
        f"- SD(CBI) = **{C['sd_cbi_rate_units']}** units = "
        f"**{C['sd_cbi_bp']:.2f} bp**\n"
        f"- Same-month flow: **{C['flow_same_pctTNA_per_sd']:.3f} pp** of "
        f"lagged TNA; two-month cumulative **−0.845 pp** (t=−2.93)\n"
        f"- Dollars: −$13.3B per SD at the mtna-implied class TNA "
        f"(~$2.47T) vs −$0.59B at the draft's $110B — "
        f"⚠️ **unit caveat flagged** (possible share-class double "
        f"counting; verification pending)")
    if os.path.exists(FIG):
        st.image(FIG, caption="Cumulative gov-bond net-flow path — the "
                 "post month continues at 57% of the same-month rate (no "
                 "reversal); the ladder 'unwind' is the diff-window "
                 "coefficient, a different object.")

    # ------------------------------------------------ MP x ZLB
    st.header("5 · MP × ZLB — both flag definitions, full t/se")
    r5 = D["R5_mp_zlb_official"]
    rows = []
    for tag, blk in r5.items():
        for t in ["mp_x_zlb", "cbi_x_zlb"]:
            r = _coef_row(t, blk)
            r["flag"] = tag.split(" (")[0]
            r["flagged_meetings"] = blk["n_zlb_meetings"]
            rows.append(r)
    st.dataframe(rows, hide_index=True)
    st.caption("Archived sign-rule run reported p but no t; n_zlb=57 "
               "corresponds to the FG-era flag, not zlb_2020_2022 (15 "
               "meetings). Under the 2020-22 flag MP×ZLB = −73.8 "
               "(t=−2.13, p=.034).")

    # ------------------------------------------------ tone split
    st.header("6 · Tone split — sentiment vs hawkishness "
              "(baseline: Target + Path surprises)")
    r4 = D["R4_tone_split"]
    rows = []
    for key, blk in r4.items():
        for t in ["tone100", "hawk100"]:
            if t in blk:
                rows.append({"spec": key, "n": blk["n"],
                             "R2": blk.get("r2"), "term": t,
                             "beta": blk[t]["beta"], "t": blk[t]["t"],
                             "p": blk[t]["p"]})
    st.dataframe(rows, hide_index=True)
    st.caption("FG window: sentiment alone −1.013 (p=.011); hawkishness "
               "alone −0.006 (p=.227); both — sentiment −1.113 (p=.005), "
               "hawkishness −0.008 (p=.081). Breadth, not direction.")

    # ------------------------------------------------ prices
    st.header("7 · Same-day CRSP VW return on official shocks")
    r3 = D["R3_prices_official"]
    rows = []
    for key, blk in r3.items():
        for t in ["mp_shock", "cbi_shock", "tone100"]:
            if t in blk:
                rows.append({"spec": key, "n": blk["n"], "term": t,
                             "beta": blk[t]["beta"], "se": blk[t]["se"],
                             "t": blk[t]["t"], "p": blk[t]["p"]})
    st.dataframe(rows, hide_index=True)
    st.caption("FG | shocks+tone reproduces the archived official horse "
               "race: mp −89.2 (p=.025), cbi −107.1 (p=.060), tone "
               "−0.9587 (p=.009).")
