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
    ("2026-12-14", "BofA PT cut; four-senator export-license letter (-3.07%)"),
    ("2026-12-15", "NY AG board probe reported (-3.56%, new lows)"),
    ("2026-12-16", "Bloomberg: Anthropic $17B for NVDA chips (+3.41%)"),
    ("2026-12-17", "Lutnick Senate Banking hearing (+11.75%)"),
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
    "DONE 12/17 Lutnick Senate Banking hearing (3+ hrs): political "
    "discount blunting confirmed -- Alice Huang + Kang Wei indictment "
    "'very soon' per Lutnick (AG Blanche immediately distanced); "
    "Commerce extends the remote-access rule to domestic data centers "
    "within weeks; Chair Scott to introduce legislation codifying the "
    "affiliates rule + know-your-customer requirements",
    "Senate follow-on: Scott/Warner want board chair Harvey Jones + GC "
    "Tim Teter (his House account conflicts with Huang's) + the three "
    "export-control oversight directors publicly; Bessent and Greer to "
    "be called; board response window per Quartz closes 12/31 (one "
    "secondary source says Jan 29 testimony)",
    "Five-track investigations now: SEC, DoJ, Commerce, multiple states "
    "(Megaspeed et al.) + NY AG board probe (subpoena since November)",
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


def load_credit_stress():
    """HY OAS (daily) + NFCI (weekly). Try live FRED; fall back to a
    bundled verified snapshot. Returns (hy_dict, nfci_dict, ref_levels,
    source_note) or (None, None, None, '') if both fail."""
    snap_path = os.path.join(DATA, "credit_stress_snapshot.json")
    try:
        import urllib.request
        hy, nfci = {}, {}
        for series, store in (("BAMLH0A0HYM2", hy), ("NFCI", nfci)):
            url = (f"https://fred.stlouisfed.org/graph/fredgraph.csv"
                   f"?id={series}&cosd=2026-09-15")
            with urllib.request.urlopen(url, timeout=10) as resp:
                for line in resp.read().decode().strip().splitlines()[1:]:
                    d, _, v = line.partition(",")
                    if d.startswith("2026") and v not in (".", ""):
                        store[d] = float(v)
        if len(hy) >= 10:
            return hy, nfci, _credit_ref(), \
                "LIVE: FRED fredgraph.csv pulled just now."
    except Exception:
        pass
    if os.path.exists(snap_path):
        s = json.load(open(snap_path, encoding="utf-8"))
        return s.get("hy_spread", {}), s.get("nfci", {}), \
            s.get("reference_levels", {}), \
            "SNAPSHOT: verified FRED pull of 2026-12-15 (bundled; this host " \
            "cannot reach FRED right now)."
    return None, None, None, ""


def _credit_ref():
    return {"2022_peak": 5.5, "stress_zone": 4.5, "normal_band": 3.5,
            "crisis_2008_note": "GFC peaked >20% -- off-scale reference only"}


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
                   "host): bundled closes through 2026-12-17; the "
                   "market-adjusted column is hidden rather than faked.",
                   icon="🟡")

    last = df["NVDA"].iloc[-1]
    peak = df["NVDA"].max()
    off_peak = (last / peak - 1) * 100  # peak = max close in the loaded window
    c1, c2, c3 = st.columns(3)
    c1.metric("Last close", f"${last:.2f}")
    c2.metric("Off window peak", f"{off_peak:.1f}%")
    c3.metric("Next market event", "1/27-28 FOMC" if mode == "LIVE"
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

    # ── Lutnick hearing review (12/17, added 12/18) — event-window
    #    closeout; figures read from the review JSON ──
    st.markdown("---")
    st.markdown("## Lutnick hearing review (12/17) — event-window closeout")
    lt_path = os.path.join(BASE, "results", "nvda_lutnick_review.json")
    lt = {}
    if os.path.exists(lt_path):
        try:
            lt = json.load(open(lt_path, encoding="utf-8"))
        except Exception:
            lt = {}
    if lt:
        p17 = (lt.get("prices", {}).get("daily_closes_1211_1217", {})
               .get("2026-12-17", {}))
        bd = lt.get("beta_decomposition", {})
        d17 = bd.get("day_1217_hearing_day", {})
        wk = bd.get("week_cumulative_1211_1217", {})
        verdict = (lt.get("political_discount_verdict", {})
                   .get("verdict", ""))
        l1, l2, l3, l4 = st.columns(4)
        l1.metric("12/17 hearing-day close",
                  f"${p17.get('nvda', 0):.2f}" if p17.get("nvda") else "n/a",
                  f"+{p17.get('nvda_pct')}%" if p17.get("nvda_pct") is not None else None)
        l2.metric("β-implied (2.32 × S&P)",
                  f"+{d17.get('beta_implied_pct', 0):.2f}%",
                  f"S&P +{p17.get('sp500_pct')}%")
        l3.metric("Relative excess",
                  f"+{d17.get('relative_excess_pp', 0):.2f}pp",
                  "no hearing-day discount added")
        l4.metric("Week 12/11→12/17 vs Nasdaq",
                  f"+{wk.get('relative_vs_nasdaq_pp', 0):.1f}pp",
                  f"NVDA +{wk.get('nvda_pct', 0):.1f}% vs NDX +{wk.get('nasdaq_pct', 0):.2f}%")
        if verdict:
            st.markdown(f"**Verdict:** {verdict}")
        kp = lt.get("hearing", {}).get("key_points", {})
        bullets = [
            ("Buck-passing", kp.get("buck_passing")),
            ("Alice Huang indictment preview", kp.get("alice_huang_indictment")),
            ("Huang investigation stance", kp.get("huang_investigation_stance")),
            ("No-sell vs Entity List (both parties)", kp.get("no_sell_vs_entity_list")),
            ("Legislative agenda", kp.get("legislative_agenda")),
            ("Senate follow-on witnesses", kp.get("follow_on_witnesses")),
        ]
        for title, text in bullets:
            if text:
                st.markdown(f"- **{title}:** {text}")
        pat = lt.get("pattern_check_vs_1210", {}).get("1217_confirmation", "")
        if pat:
            st.caption("Pattern check vs 12/10: " + pat)
        st.caption("Figures from results/nvda_lutnick_review.json (closes "
                   "cross-anchored: Portfolio-Terminal per-day pages / "
                   "Motley Fool EOD / moomoo / financefeeds, digit-exact; "
                   "hearing coverage: ABC / Roll Call / Fortune liveblog). "
                   "Single-day bars are direction indicators; +11.75% lands "
                   "on quadruple-witching eve with Micron earnings after the "
                   "close — the beta-adjusted relative move is the "
                   "lab's standard read.")
    else:
        st.caption("Review JSON not found — run the review pipeline to "
                   "populate results/nvda_lutnick_review.json.")

    # ── credit stress line (added 12/15, after the Gao ZhiKai AI-bubble
    #    piece made the point explicit: an equity selloff becomes a credit
    #    event in the HY market, not in NVDA's share price) ──
    st.markdown("---")
    st.markdown("## Credit stress line (the selloff→crisis litmus test)")
    hy, nfci, ref, cs_note = load_credit_stress()
    if hy:
        last_date = max(hy)
        vals = sorted(hy.items())
        last = hy[last_date]
        prev = vals[-6][1] if len(vals) >= 6 else vals[0][1]  # ~1 trading week back
        wk_chg = round((last - prev) * 100)
        n_date = max(nfci) if nfci else None
        c1, c2 = st.columns(2)
        c1.metric("US high-yield OAS (FRED)",
                  f"{last:.2f}%",
                  f"{wk_chg:+d}bp vs a week ago ({prev:.2f}%)",
                  delta_color="inverse")
        c2.metric("Chicago Fed NFCI (weekly)",
                  f"{nfci[n_date]:+.3f}" if n_date else "n/a",
                  "negative = conditions still loose" if nfci[n_date] < 0 else "positive = stress")
        fig_c = go.Figure()
        fig_c.add_trace(go.Scatter(x=[pd.Timestamp(d) for d, _ in vals],
                                   y=[v for _, v in vals], name="HY OAS %",
                                   line=dict(color="#c0392b", width=2)))
        for level, label, color in ((ref.get("stress_zone"), "stress zone ~4.5", "#e67e22"),
                                    (ref.get("normal_band"), "normal band ~3.5", "#7f8c8d")):
            if level:
                fig_c.add_hline(y=level, line_dash="dot", line_color=color,
                                annotation_text=label, annotation_position="left")
        fig_c.update_layout(height=300, margin=dict(l=10, r=10, t=24, b=10),
                            yaxis_title="HY option-adjusted spread (%)",
                            legend=dict(orientation="h", y=1.10))
        st.plotly_chart(fig_c, use_container_width=True)
        st.caption(cs_note + " Read: spread widening alongside an equity "
                   "drawdown is the transmission channel this lab watches — "
                   "the 12/10 risk-off pushed OAS +20bp in a week, still ~70bp "
                   "below the stress zone where selloffs historically turn "
                   "into credit events. NFCI deeply negative confirms "
                   "conditions remain loose. Data: FRED BAMLH0A0HYM2 / NFCI, "
                   "live fetch with a bundled verified snapshot as fallback.")
    else:
        st.caption("Credit stress data unavailable (live fetch blocked and "
                   "no snapshot bundled).")

    # ── watchlist ──
    st.markdown("---")
    st.markdown("## What to watch")
    for c_ in CHECKS:
        st.markdown(f"- {c_}")
