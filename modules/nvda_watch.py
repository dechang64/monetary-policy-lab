# -*- coding: utf-8 -*-
"""NVIDIA Congress Hearing Watch — event-study page built on the FOMC lab's
own event-window and tone pipelines.

Data layering (graceful degradation):
- LIVE: yfinance daily bars (NVDA + QQQ) -> full beta-adjusted AR/CAR event
  study, exactly the price_results_v1 methodology.
- SNAPSHOT: bundled CSV (2026-10-30..11-30 closes, sourced from public
  quotes) -> raw event-day returns; the market-adjusted section disables
  itself rather than faking numbers.

Tone layer: headlines scored offline with the lab's LLM pipeline
(five-layer audit lineage, scored 2026-12-01); scores are bundled JSON so
the page works without any API key on Streamlit Cloud.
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
    "12/3 transcript keywords: tracking / MATCH Act / 'continuing to sell to China'",
    "Post-hearing options IV: fast IV crush = market reads political-risk peak as past",
    "12/4 Phoenix TSMC event: does Trump bring Huang on stage",
    "Independent-director investigation conclusion (the real endgame)",
    "January: House committees under Democratic control gain subpoena power",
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
                beta = np.cov(est["NVDA"], est["QQQ"])[0, 1] / est["QQQ"].var()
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
    c2.metric("Off 3-month peak", f"{off_peak:.1f}%")
    c3.metric("Next market event", "12/3 Senate hearing" if mode == "LIVE"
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
    ev_rows = [d for d, _ in EVENTS if d in df.index or d >= str(df.index.max().date())]
    st.caption("Red dashes: event dates. "
               + " · ".join(l for d, l in EVENTS
                            if "12" in d or d in ("2026-11-12", "2026-11-20",
                                                  "2026-11-23", "2026-11-24")))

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
        st.caption(tone["note"] + ". Pipeline lineage: the same five-layer "
                   "LLM-tone audit used for FOMC statements; offline-scored "
                   "so no API key is needed on Cloud.")

    # ── scenarios ──
    st.markdown("---")
    st.markdown("## Post-hearing scenarios (12/3 Senate Banking)")
    for name, prob, trigger, market in SCENARIOS:
        with st.container(border=True):
            m1, m2 = st.columns([1, 3])
            m1.metric(name, f"{prob*100:.0f}%")
            m2.markdown(f"**Trigger:** {trigger}\n\n**Market read:** "
                        f"{market}")
    st.caption("Probabilities are subjective scenario weights from news "
               "and committee calendars, not market-implied. Polymarket "
               "runs a market on the hearing; check it for live pricing.")

    # ── watchlist ──
    st.markdown("---")
    st.markdown("## What to watch")
    for c_ in CHECKS:
        st.markdown(f"- {c_}")
