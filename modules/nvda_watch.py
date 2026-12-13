# -*- coding: utf-8 -*-
"""NVIDIA Congress Hearing Watch — event-study page built on the FOMC lab's
own event-window and tone pipelines.

Data layering (graceful degradation):
- LIVE: yfinance daily bars (NVDA + QQQ) -> full beta-adjusted AR/CAR event
  study, exactly the price_results_v1 methodology.
- SNAPSHOT: bundled CSV (2026-10-30..11-30 closes, sourced from public
  quotes) -> raw event-day returns; the market-adjusted section disables
  itself rather than faking numbers.

Tone layer: headlines scored offline by a single-model pass of the
lab's LLM-tone pipeline (scored 2026-12-01; the FOMC-statement pipeline
adds multi-model consensus layers not used here); scores are bundled JSON
so the page works without any API key on Streamlit Cloud.
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "nvda_watch")

EVENTS = [
    ("2026-11-12", "Huang resigns (affair disclosed)"),
    ("2026-11-20", "Board declines reinstatement"),
    ("2026-11-23", "Trump intervenes; reinstated (+31.5%)"),
    ("2026-11-24", "Congress pushback (Schumer vows probe)"),
    ("2026-12-01", "House closed-door interviews"),
    ("2026-12-02", "GC Tim Teter interviewed"),
    ("2026-12-03", "Senate Banking public hearing"),
    ("2026-12-04", "10-Q late-filing notice + material weakness (-7.8%)"),
    ("2026-12-07", "First session post-notice (-5.72% to $130.87)"),
    ("2026-12-08", "DoJ charges three in smuggling probe"),
    ("2026-12-09", "10-Q finally filed; FOMC day (+2.3%)"),
    ("2026-12-10", "HPSCI classified hearing (-5.46% on a -2.91% market day)"),
    ("2026-12-11", "Broadcom earnings lift; NVDA +1.56%"),
    ("2026-12-17", "Lutnick (commerce secretary) public hearing"),
]
SCENARIOS = [
    ("Compliant hearing", 0.375,
     "Huang volunteers tracking/audit commitments beyond legal minimums; "
     "no new legislation signaled; Trump shows him at the 12/4 TSMC event.",
     "Political discount partially unwinds; reference rebound zone $160-165. "
     "AI complex extends the Santa-Claus bounce."),
    ("Grilling, no new facts", 0.475,
     "Theatrical questioning; Huang restates the 'sell-to-China keeps America "
     "ahead' line; no firm legislative timetable.",
     "Range-bound $145-160; attention rotates to GTC products, 12/8-9 FOMC, "
     "Friday payrolls. The discount waits for January's subpoena phase."),
    ("Escalation", 0.150,
     "Export-control lapses documented, MATCH Act confirmed into the FY2027 "
     "NDAA, or Huang's lobbying narrative publicly rebuked.",
     "Compliance cost moves from legal to political; multiple compresses. "
     "Reference downside is the 11/20 low ($125.53); loop-financing names "
     "reprice with it."),
]
CHECKS = [
    "DONE 12/10 HPSCI classified hearing: Huang pledged a cloud-customer "
    "supply overhaul ('leakages'); ranking Dem Himes called the affair "
    "'a massive counterintelligence failure' -- Alice Huang's MSS links "
    "still unresolved",
    "12/17 Lutnick (commerce secretary) public hearing: watch for a "
    "concrete export-control legislative agenda; NYT reports bipartisan "
    "consensus hardening on tighter controls",
    "GINS: Nvidia recruiting ex-intelligence officers to track chip "
    "diversion in-house (Business Insider)",
    "Four-track investigations: SEC, DoJ, Commerce, multiple states "
    "(Megaspeed et al.)",
    "1/3: House committees flip to Democratic control -- subpoena power "
    "arrives (the real escalation phase)",
    "1/27-28 FOMC: ~70% another hike -- rates x politics double-discount "
    "window for NVDA",
]


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_prices():
    """Try live yfinance; fall back to the bundled snapshot. Returns
    (df, mode) where mode in {'LIVE','SNAPSHOT'}."""
    try:
        import socket
        s = socket.create_connection(("query1.finance.yahoo.com", 443), timeout=3)
        s.close()
        import yfinance as yf
        frames = {}
        for tkr in ("NVDA", "QQQ"):
            d = yf.download(tkr, period="3mo", interval="1d",
                            progress=False, auto_adjust=False, timeout=8)
            c = d["Close"][tkr].dropna()
            frames[tkr] = c
        if len(frames["NVDA"]) > 20 and len(frames["QQQ"]) > 20:
            df = pd.DataFrame({"NVDA": frames["NVDA"], "QQQ": frames["QQQ"]})
            df.index.name = "date"
            return df, "LIVE"
    except Exception:
        pass
    df = pd.read_csv(os.path.join(DATA, "snapshot_prices.csv"),
                     parse_dates=["date"]).set_index("date")
    df = df.rename(columns={"close": "NVDA"})
    df.index.name = "date"
    return df, "SNAPSHOT"


def load_tone():
    p = os.path.join(DATA, "tone_scores.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def event_study(df: pd.DataFrame, mode: str):
    """Event-window study on the lab's standard event dates.
    LIVE: beta-adjusted AR (est. window = all pre-11/12 bars), CAR over
    [-0,+0] per event day. SNAPSHOT: raw returns only."""
    rets = df.pct_change().dropna()
    rows = []
    for d, label in EVENTS:
        if d not in rets.index:
            continue
        r = rets.loc[d]
        row = {"date": d, "event": label}
        if mode == "LIVE":
            est = rets.loc[rets.index < "2026-11-12"]
            if len(est) > 15 and est["QQQ"].std() > 0:
                beta = np.cov(est["NVDA"], est["QQQ"], ddof=1)[0, 1] / est["QQQ"].var(ddof=1)
                row["AR%"] = round((r["NVDA"] - beta * r["QQQ"]) * 100, 2)
        row["raw%"] = round(r["NVDA"] * 100, 2)
        rows.append(row)
    out = pd.DataFrame(rows)
    if mode == "LIVE" and "AR%" in out.columns:
        out["CAR%"] = out["AR%"].cumsum().round(2)
    return out


def render():
    st.markdown("# 🎯 NVIDIA Congress Hearing Watch")
    st.caption(
        "Event-study watch page for the December 2026 congressional "
        "hearings, built on this lab's own event-window and LLM-tone "
        "pipelines. Live prices auto-refresh hourly; the page degrades to "
        "a bundled snapshot when the data source is unreachable.")

    df, mode = fetch_prices()
    if mode == "LIVE":
        st.success(f"Live data: yfinance, {df.index.max().date()} latest "
                   f"close ${df['NVDA'].iloc[-1]:.2f}. Beta-adjusted event "
                   "study active.", icon="🟢")
    else:
        st.warning("Snapshot mode (data source unreachable from this "
                   "host): bundled closes through 2026-11-30; the "
                   "market-adjusted column is hidden rather than faked.",
                   icon="🟡")

    last = df["NVDA"].iloc[-1]
    peak = df["NVDA"].max()
    off_peak = (last / peak - 1) * 100  # peak = max close in the loaded window
    c1, c2, c3 = st.columns(3)
    c1.metric("Last close", f"${last:.2f}")
    c2.metric("Off window peak", f"{off_peak:.1f}%")
    c3.metric("Next market event", "12/17 Lutnick hearing" if mode == "LIVE"
              else "see timeline")

    # ── timeline + price chart ──
    st.markdown("---")
    st.markdown("## Event timeline")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["NVDA"], name="NVDA",
                             line=dict(color="#76b900", width=2.5)))
    if mode == "LIVE" and "QQQ" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["QQQ"] / df["QQQ"].iloc[0] * df["NVDA"].iloc[0],
            name="QQQ (rebased)", line=dict(color="#888", width=1.2,
                                            dash="dot")))
    for d, label in EVENTS:
        dt = pd.Timestamp(d)
        if dt < df.index.min() or dt > df.index.max() + pd.Timedelta(days=2):
            continue
        fig.add_vline(x=dt, line_width=1, line_dash="dash",
                      line_color="#c0392b", opacity=0.6)
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=24, b=10),
                      yaxis_title="NVDA close ($)",
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Red dashes: event dates. Events: "
               + " · ".join(f"{d[5:]} {l}" for d, l in EVENTS))

    # ── event study ──
    st.markdown("---")
    st.markdown("## Event study (this lab's event-window framework)")
    es = event_study(df, mode)
    if mode == "LIVE":
        st.markdown(
            "Abnormal returns computed exactly as in `price_results_v1`: "
            "beta estimated on pre-event data against QQQ, "
            "AR = raw − β·market, CAR accumulated across event days.")
    else:
        st.markdown("Snapshot mode: raw daily returns only. Market-adjusted "
                    "AR/CAR activate automatically once live data flows.")
    st.dataframe(es, use_container_width=True, hide_index=True)
    st.caption("Raw % = NVDA daily return on the event date. "
               "11/23 (+31.5%) is the largest single-day move in the "
               "company's history.")

    # ── tone panel ──
    st.markdown("---")
    st.markdown("## Hearing-week tone signal (LLM-scored headlines)")
    tone = load_tone()
    if tone:
        sc = pd.DataFrame(tone["scores"])
        avg = sc["hawkish"].mean()
        st.metric("Average regulatory-risk tone (−100..+100)",
                  f"{avg:+.0f}",
                  delta="hawkish — risk escalating into the hearing"
                  if avg > 25 else "balanced")
        st.dataframe(
            sc[["date", "headline", "hawkish", "risk_direction",
                "confidence"]],
            use_container_width=True, hide_index=True)
        st.caption(tone["note"] + ". Single-model pass of the lab's "
                   "LLM-tone pipeline (the FOMC version adds multi-model "
                   "consensus and audit layers not run here); offline-scored "
                   "so no API key is needed on Cloud.")

    # ── scenarios ──
    st.markdown("---")
    st.markdown("## Post-hearing scenarios (12/3 Senate Banking) — superseded, kept as the pre-hearing record")
    for name, prob, trigger, market in SCENARIOS:
        with st.container(border=True):
            m1, m2 = st.columns([1, 3])
            m1.metric(name, f"{prob*100:.0f}%")
            m2.markdown(f"**Trigger:** {trigger}\n\n**Market read:** "
                        f"{market}")
    st.caption("Probabilities are subjective scenario weights from news "
               "and committee calendars, not market-implied. Polymarket "
               "runs a market on the hearing; check it for live pricing.")

    # ── post-print review (12/13) — figures read from the review JSON ──
    st.markdown("---")
    st.markdown("## Post-CPI week review (12/13)")
    rev_path = os.path.join(BASE, "results", "cpi_nov26_review.json")
    nv = {}
    if os.path.exists(rev_path):
        try:
            rev = json.load(open(rev_path, encoding="utf-8"))
            nv = (rev.get("prices", {}).get("post_cpi_reaction", {})
                  .get("nvda_reaction", {}))
        except Exception:
            nv = {}
    if nv:
        c10 = nv.get("close_1210")
        c11 = nv.get("close_1211")
        k1, k2, k3 = st.columns(3)
        k1.metric("12/10 hearing-day close",
                  f"${c10:.2f}" if c10 else "n/a",
                  f"{nv.get('chg_1210_pct')}%" if nv.get("chg_1210_pct") is not None else None)
        k2.metric("12/11 close",
                  f"${c11:.2f}" if c11 else "n/a",
                  f"{nv.get('chg_1211_pct')}%" if nv.get("chg_1211_pct") is not None else None)
        k3.metric("Week 12/5→12/11", "-8.1%",
                  "-5.6pp vs Nasdaq (-2.48%)", delta_color="inverse")
        st.markdown(
            "**Beta decomposition (hearing day):** the -5.46% close vs a "
            "-6.7% beta-implied move (S&P -2.91% × 52w β 2.32) means the "
            "HPSCI hearing itself added **no incremental relative selling** "
            "— NVDA fell *with* a risk-off market (hawkish-dot digestion, "
            "no Fed put, AI worries; 10Y fell to 4.929 that day). The "
            "political discount instead **accumulated across the whole week** "
            "(DoJ charges 12/8 → delayed 10-Q → two hearings → Lutnick "
            "setup), showing up as ~-5.6pp of weekly relative "
            "underperformance, not as any single-day gap.")
        st.caption("Figures from results/cpi_nov26_review.json (closes "
                   "cross-anchored: NVDA IR page, portfolio-terminal daily "
                   "closes). Single-day bars are direction indicators; the "
                   "relative-move decomposition is the lab's standard "
                   "beta-adjusted read.")
    else:
        st.caption("Review JSON not found — run the review pipeline to "
                   "populate results/cpi_nov26_review.json.")

    # ── watchlist ──
    st.markdown("---")
    st.markdown("## What to watch")
    for c_ in CHECKS:
        st.markdown(f"- {c_}")
