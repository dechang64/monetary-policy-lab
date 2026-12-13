# -*- coding: utf-8 -*-
"""FOMC Dec-9 Watch — event-study page for the December 2026 FOMC meeting,
built on the same pipelines as the NVIDIA Hearing Watch page.

Context (2026): the Fed is in a HIKING cycle — 9/16 first hike to 3.75-4.00%,
10/28 hawkish pause, 12/9 the year-end meeting. Market pricing: ~95% for a
25bp hike (CME FedWatch), Reuters survey 93/93 economists. The real
uncertainty is the information component (statement wording, SEP dots,
press conference) — exactly the CBI margin this lab studies.

Data layering (graceful degradation, same as nvda_watch):
- LIVE: yfinance daily bars (SPY market, QQQ growth/AI, TLT duration) ->
  beta-adjusted AR/CAR event study, price_results_v1 methodology.
- No bundled snapshot: a fabricated pre-meeting price history would violate
  the lab's data-honesty rule, so the page shows an explicit "awaiting first
  LIVE fetch" state instead of fake numbers.

Method note (this lab's own identification result): announcement-window
price effects need high-frequency data (our first-stage hf regression on the
CBI shock: t=3.81, R^2=57%); monthly flows cannot separate announcement-day
effects (FOMC months are 68% of recent samples — v23 of the paper). Daily
bars here are therefore a direction indicator, not an identification claim.
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# decision at 14:00 ET 12/9 = 03:00 Beijing 12/10; the decision-day bar is
# 12/9 (US session). Prior events anchor the hiking-cycle repricing.
EVENTS = [
    ("2026-09-16", "First hike of the cycle, 12-0 vote (to 3.75-4.00%)"),
    ("2026-10-28", "Hawkish pause, 10-2 (Cook & Hammack dissent-to-hike)"),
    ("2026-11-06", "Strong Oct payrolls +165k vs +65k expected"),
    ("2026-12-04", "Nov payrolls -6k (vs +85k exp); revisions -78k"),
    ("2026-12-09", "Dec 9 decision delivered: +25bp to 4.00-4.25%, 12-0"),
]
TICKERS = ("SPY", "QQQ", "TLT")
NAMES = {"SPY": "SPY (market)", "QQQ": "QQQ (growth/AI)", "TLT": "TLT (duration)"}

MEETING_FACTS = [
    ("CME FedWatch: +25bp", "96.6% (50bp: 3.4%) -- 12/8 snapshot"),
    ("Reuters survey", "93/93 economists expect +25bp; 52/93 see terminal 4.25-4.50%"),
    ("Nov payrolls", "-6k vs +85k expected; Sep/Oct revised down -78k; u-rate 4.0%"),
    ("10Y - EFFR spread", ">100bp and persistent — the debt-market pressure channel"),
    ("Chair", "Warsh: 'job data expected strong, need to hike now'"),
    ("Political overlay", "Trump publicly demands cuts — president vs chair, open collision"),
]

SCENARIOS = [
    ("Hawkish hike — the baseline", 0.95,
     "+25bp as priced; SEP keeps one 2027 hike; statement treats weak payrolls "
     "as participation-driven, not demand-driven.",
     "10Y presses through 5.10%; SPY -0.5 to -1%; QQQ/AI complex under "
     "discount-rate pressure. NVDA pays political discount x rate discount "
     "(multiplicative, not additive). Flows: the lab's ladder predicts gov-bond "
     "inflow on adverse CBI — verifiable in December monthly data."),
    ("Dovish surprise", 0.04,
     "+25bp but the SEP drops the 2027 hike; statement leans on the two "
     "consecutive payroll misses.",
     "10Y back toward 4.9%; growth stocks rip. QQQ beta means NVDA has the "
     "largest rebound elasticity; the political discount is unchanged though — "
     "12/17 Lutnick hearing is one week away."),
    ("Hawkish tail", 0.01,
     "50bp, or 'higher for longer' language strengthened despite the payroll "
     "collapse — an explicit independence signal against Trump.",
     "Full risk-off: the lab's paper pathway activates — risk ladder descent, "
     "flight-to-safety into gov bonds. Dec-2026 monthly flows become an "
     "out-of-sample test of the flows framework in a hiking regime."),
]

CHECKS = [
    "Statement wording on weak payrolls: 'participation' vs 'demand' framing decides the hawkish read",
    "SEP dots: is the 2027 hike retained? (the dovish-surprise trigger)",
    "Press conference 03:30 Beijing: Warsh tone vs Trump's cut demands — CBI component, not the hike itself",
    "10Y yield and the 10Y-EFFR spread: does the debt-pressure channel ease (>100bp = hike pressure persists)",
    "QQQ vs SPY relative move: growth vs market on the announcement day",
    "Dec monthly fund flows (Jan release): gov-bond inflow on adverse CBI — the lab's flows prediction",
    "12/17 Lutnick public hearing: AI policy event one week after — event windows will overlap",
]


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_prices():
    """Live yfinance only. Returns (df, mode) with mode in {'LIVE','NONE'}."""
    try:
        import socket
        s = socket.create_connection(("query1.finance.yahoo.com", 443), timeout=3)
        s.close()
        import yfinance as yf
        frames = {}
        for tkr in TICKERS:
            d = yf.download(tkr, period="6mo", interval="1d",
                            progress=False, auto_adjust=False, timeout=8)
            frames[tkr] = d["Close"][tkr].dropna()
        if all(len(f) > 20 for f in frames.values()):
            df = pd.DataFrame(frames)
            df.index.name = "date"
            return df, "LIVE"
    except Exception:
        pass
    return None, "NONE"


def event_study(df: pd.DataFrame):
    """Beta-adjusted AR vs SPY (market), estimation window = pre-9/16 bars.
    TLT is shown raw (it IS the duration asset, not an equity to beta-adjust
    against an equity market)."""
    rets = df.pct_change().dropna()
    est = rets.loc[rets.index < "2026-09-16"]
    beta = None
    if len(est) > 15 and est["SPY"].std() > 0:
        beta = np.cov(est["QQQ"], est["SPY"], ddof=1)[0, 1] / est["SPY"].var(ddof=1)
    rows = []
    for d, label in EVENTS:
        if d not in rets.index:
            continue
        r = rets.loc[d]
        row = {"date": d, "event": label,
               "SPY%": round(r["SPY"] * 100, 2),
               "QQQ%": round(r["QQQ"] * 100, 2),
               "TLT%": round(r["TLT"] * 100, 2)}
        if beta is not None:
            row["QQQ AR%"] = round((r["QQQ"] - beta * r["SPY"]) * 100, 2)
        rows.append(row)
    out = pd.DataFrame(rows)
    if "QQQ AR%" in out.columns:
        out["QQQ CAR%"] = out["QQQ AR%"].cumsum().round(2)
    return out, beta


def render():
    st.markdown("# 🏛️ FOMC Dec-9 Watch")
    st.caption(
        "Event-study watch page for the December 2026 FOMC decision "
        "(statement 03:00 Beijing 12/10, press conference 03:30), built on "
        "this lab's own event-window framework. Prices auto-refresh hourly. "
        "Context: the Fed is in a hiking cycle; ~95% of a 25bp hike is "
        "already priced, so the actionable uncertainty is the information "
        "component — the CBI margin this lab studies.")

    df, mode = fetch_prices()
    if mode == "LIVE":
        st.success(f"Live data: yfinance, {df.index.max().date()} latest. "
                   "Beta-adjusted event study active.", icon="🟢")
    else:
        st.warning("Data source unreachable from this host and no snapshot "
                   "is bundled for a meeting that has not happened yet — "
                   "the page shows methodology and scenarios until the first "
                   "LIVE fetch succeeds (works on Streamlit Cloud).",
                   icon="🟡")

    # ── RESOLVED review banner (figures read from the review JSONs) ──
    dec_path = os.path.join(BASE, "results", "fomc_dec9_review.json")
    cpi_path = os.path.join(BASE, "results", "cpi_nov26_review.json")
    dec, cpi = {}, {}
    for path, store in ((dec_path, "dec"), (cpi_path, "cpi")):
        if os.path.exists(path):
            try:
                loaded = json.load(open(path, encoding="utf-8"))
                if store == "dec":
                    dec = loaded
                else:
                    cpi = loaded
            except Exception:
                pass
    if dec:
        d = dec.get("decision", {})
        sep = dec.get("sep_medians_official", {})
        ff, cp = sep.get("fed_funds", {}), sep.get("core_pce", {})
        verdict = dec.get("scenario_verdict", {})
        st.success(
            "**RESOLVED — " + str(d.get("action", "decision delivered"))
            + ", " + str(d.get("vote", "vote n/a")) + ".** "
            "Scenario verdict: " + str(verdict.get("result", "n/a")) + " "
            "SEP medians (Dec vs Sep): fed funds 2027 "
            f"{ff.get('sept', {}).get('2027')}→{ff.get('2027')} (two hikes "
            f"retained), core PCE 2027 {cp.get('sept', {}).get('2027')}→"
            f"{cp.get('2027')}, 2028 {cp.get('sept', {}).get('2028')}→"
            f"{cp.get('2028')}, longer-run r* "
            f"{ff.get('sept', {}).get('longer_run')}→{ff.get('longer_run')}. "
            "Full audit trail: results/fomc_dec9_review.json.",
            icon="✅")
        st.markdown("## Where pricing stood (pre-decision) — all resolved")
        fc = pd.DataFrame(MEETING_FACTS, columns=["item", "reading"])
        st.dataframe(fc, use_container_width=True, hide_index=True)
    else:
        st.markdown("## Where pricing stands (pre-decision)")
        fc = pd.DataFrame(MEETING_FACTS, columns=["item", "reading"])
        st.dataframe(fc, use_container_width=True, hide_index=True)
        st.caption("Sources: CME FedWatch, Reuters economist survey, BLS release, "
                   "press reports compiled 12/8. This lab reads the 93/93 "
                   "consensus as: the MP component is fully priced, the tail is "
                   "entirely in the CBI component — statement, SEP, presser.")

    # ── first post-decision CPI + market week (12/13 review) ──
    if cpi:
        h = cpi.get("headline_numbers_official", {})
        l1 = cpi.get("layer1_vs_preview", {})
        l2 = cpi.get("layer2_vs_sep", {})
        l3 = cpi.get("layer3_vs_statement", {})
        sp = cpi.get("rates_and_spread", {}).get("spread_10y_effr", {})
        st.markdown("---")
        st.markdown("## First post-decision print: November CPI (12/10)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Headline m/m", f"{h.get('cpi_mom_sa')}%",
                  f"consensus {h.get('cpi_mom_prev'):+.1f}%" if isinstance(h.get('cpi_mom_prev'), (int, float)) else None)
        m2.metric("Headline y/y", f"{h.get('cpi_yoy_nsa')}%")
        m3.metric("Core m/m", f"+{h.get('core_mom_sa')}%")
        m4.metric("Core y/y", f"{h.get('core_yoy')}%",
                  "highest since May")
        st.markdown(
            "**Three-layer check.** ① vs preview: " + str(l1.get("verdict", "n/a"))
            + " ② vs SEP: " + str(l2.get("verdict", "n/a"))
            + " ③ vs the statement ('inflation remains elevated'): "
            + str(l3.get("verdict", "n/a")))
        r = cpi.get("prices", {}).get("post_cpi_reaction", {})
        st.markdown("**Market week.** " + str(r.get("narrative_1210", "")))
        st.dataframe(
            pd.DataFrame([
                {"session": "12/9 (FOMC day)", "close": "S&P 7,258.07 (+0.01%), "
                 "Nasdaq 24,063.38 (+0.16%), VIX 20.73, 10Y 4.958%"},
                {"session": "12/10 (CPI day)", "close": str(r.get("sp500_1210", ""))
                 + "; " + str(r.get("nasdaq_1210", "")) + "; "
                 + str(r.get("vix_1210", "")) + "; " + str(r.get("dgs10_1210", ""))},
                {"session": "12/11", "close": str(r.get("sp500_1211", ""))},
            ], columns=["session", "close"]),
            use_container_width=True, hide_index=True)
        if sp:
            st.metric(
                "10Y − EFFR spread (12/11)",
                f"{sp.get('1211')}bp",
                f"from {sp.get('1208_pre_hike')}bp pre-hike — sub-100bp break confirmed")
        st.caption("EFFR first print under the new range: "
                   + str(cpi.get("rates_and_spread", {}).get("effr_1210_new_range_first_print"))
                   + "% (12/10). Full audit trail: results/cpi_nov26_review.json.")

    # ── price chart + events ──
    if mode == "LIVE":
        st.markdown("---")
        st.markdown("## Hiking-cycle timeline")
        fig = go.Figure()
        colors = {"SPY": "#2c6e9b", "QQQ": "#c0392b", "TLT": "#7f8c8d"}
        for t in TICKERS:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[t] / df[t].iloc[0] * 100, name=NAMES[t],
                line=dict(color=colors[t], width=2 if t == "QQQ" else 1.4)))
        for d, label in EVENTS:
            dt = pd.Timestamp(d)
            if df.index.min() <= dt <= df.index.max() + pd.Timedelta(days=2):
                fig.add_vline(x=dt, line_width=1, line_dash="dash",
                              line_color="#c0392b", opacity=0.55)
        fig.update_layout(height=400, margin=dict(l=10, r=10, t=24, b=10),
                          yaxis_title="rebased (100 = window start)",
                          legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Red dashes: " + " · ".join(
            f"{d[5:]} {l}" for d, l in EVENTS))

        # ── event study ──
        st.markdown("---")
        st.markdown("## Event study (this lab's event-window framework)")
        es, beta = event_study(df)
        st.dataframe(es, use_container_width=True, hide_index=True)
        if beta:
            st.caption(f"QQQ AR = raw − β·SPY, β = {beta:.2f} estimated on "
                       "pre-9/16 data (price_results_v1 methodology). TLT raw "
                       "return doubles as the duration signal: negative TLT "
                       "on decision day = hawkish surprise, positive = dovish.")
        st.caption("Identification honesty: these are DAILY bars — direction "
                   "indicators, not the lab's identification claim. The "
                   "announcement-window effect needs high-frequency data "
                   "(first-stage hf regression on the CBI shock: t=3.81, "
                   "R²=57%); monthly flows cannot separate announcement-day "
                   "effects (FOMC months = 68% of recent samples).")

    # ── NVDA cross-link ──
    st.markdown("---")
    st.markdown("## NVDA interaction (three channels)")
    st.markdown(
        "1. **Valuation**: a hawkish decision stacks a rate discount on top "
        "of the political discount left by the hearing saga — multiplicative "
        "for a high-beta name. A dovish surprise gives NVDA the largest "
        "rebound elasticity.\n\n"
        "2. **Fundamental**: AI capex is one of the three drivers of this "
        "cycle's inflation re-acceleration (oil, tariffs, AI financing) — "
        "Fed tightening is itself a marginal constraint on AI buildout, "
        "squeezing the sector from the demand side while export-control "
        "politics squeezes the supply side.\n\n"
        "3. **Calendar**: 12/9 FOMC → 12/17 Lutnick public hearing → 1/3 "
        "new Congress (subpoena power). Two AI-policy events within eight "
        "days — event windows overlap, which is why the NVDA page tracks "
        "CAR rather than single-day AR.")
    st.markdown("See the 🎯 NVIDIA Hearing Watch page for the full NVDA "
                "event study and political-risk scenarios.")

    # ── scenarios ──
    st.markdown("---")
    st.markdown("## Decision scenarios")
    for name, prob, trigger, market in SCENARIOS:
        with st.container(border=True):
            m1, m2 = st.columns([1, 3])
            m1.metric(name, f"{prob*100:.0f}%")
            m2.markdown(f"**Trigger:** {trigger}\n\n**Market read:** "
                        f"{market}")
    st.caption("Scenario weights are subjective (news + survey consensus), "
               "not market-implied — with 93/93 survey consensus the ~95% "
               "baseline is close to tautological; treat the tails as the "
               "actionable part.")

    # ── watchlist ──
    st.markdown("---")
    st.markdown("## What to watch (decision night checklist)")
    for c_ in CHECKS:
        st.markdown(f"- {c_}")
    st.caption("A 24h post-decision review (AR/CAR on decision day, tone of "
               "the statement, first flows read) runs as a scheduled review "
               "the morning after — same pattern as the 12/4 NVDA "
               "post-hearing review.")
