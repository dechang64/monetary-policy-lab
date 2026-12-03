# -*- coding: utf-8 -*-
"""Literature Radar page — daily-updated new-paper feed with short reviews.

Data source: results/literature_radar.json (scanned by literature_radar.py,
which monitors SSRN / arXiv / central banks / journals for monetary-policy +
NLP/LLM working papers and scores each hit 0-1 for relevance).

Daily update model: the page checks the last-scan date on load; if the scan
is stale (not from today), the user can trigger a fresh scan directly from
the page. Scans need outbound network; if unavailable the page degrades to
the last archived snapshot."""
import json
import os
import socket
import subprocess
import datetime as dt

import streamlit as st

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(BASE, "results", "literature_radar.json")
RADAR = os.path.join(BASE, "literature_radar.py")

THRESH = 0.40  # MEDIUM relevance floor used by the radar itself


def _load():
    with open(DB, encoding="utf-8") as f:
        return json.load(f)


def _last_scan_date(db):
    return str(db.get("last_scan", ""))[:10]


def _net_ok(timeout=3.0):
    try:
        socket.create_connection(("arxiv.org", 443), timeout=timeout).close()
        return True
    except OSError:
        return False


def _scan():
    """Run the radar scan as a subprocess with a hard timeout."""
    if not _net_ok():
        return False, "Network unreachable from this host — showing the last archived scan."
    try:
        r = subprocess.run(["python3", RADAR], cwd=BASE, timeout=150,
                           capture_output=True, text=True)
        return True, "Scan complete."
    except subprocess.TimeoutExpired:
        return False, "Scan timed out (150 s cap) — showing the last archived scan."
    except Exception as e:  # noqa: BLE001
        return False, f"Scan failed: {e}"


def _score_color(s):
    if s >= 0.40:
        return "🔴"
    if s >= 0.30:
        return "🟠"
    return "🟡"


def render():
    db = _load()
    papers = db.get("papers", [])
    history = db.get("scan_history", [])
    last = _last_scan_date(db)
    today = dt.date.today().isoformat()
    stale = last != today

    st.markdown("# 📡 Literature Radar")
    st.markdown(
        "Daily scan of SSRN, arXiv, central-bank and journal feeds for new "
        "working papers at the intersection of **monetary policy** and "
        "**NLP / LLM text methods**. Every hit is scored 0–1 for relevance "
        "to this lab's agenda and carries a one-line impact review.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Last scan", last or "unknown", None if not stale else "stale")
    c2.metric("Papers in library", len(papers))
    c3.metric("Scans run", len(history))
    if stale:
        st.info(f"Scan is from **{last}** — today is {today}. Run a fresh "
                "scan below to pull today's new papers.")

    # ── scan button ──
    if st.button("🔍 Run today's scan", disabled=not stale):
        with st.spinner("Scanning SSRN / arXiv / central banks / journals …"):
            ok, msg = _scan()
        if ok:
            db = _load()
            papers = db.get("papers", [])
            st.success(msg)
            hist = db.get("scan_history", [])
            if hist:
                h = hist[-1]
                st.caption(
                    f"New papers this scan: **{h.get('new_papers', '?')}** · "
                    f"high relevance: {h.get('high_relevance', 0)} · "
                    f"medium: {h.get('medium_relevance', 0)}")
            st.rerun()
        else:
            st.warning(msg)

    # ── filter ──
    col_a, col_b = st.columns(2)
    min_score = col_a.slider(
        "Minimum relevance score", 0.0, 1.0, 0.0, 0.05, format="%.2f")
    only_flagged = col_b.checkbox(
        "Only flagged candidates (score ≥ 0.40 or cited-status changes)",
        value=False)

    rows = [p for p in papers if (p.get("relevance_score") or 0) >= min_score]
    if only_flagged:
        rows = [p for p in rows
                if (p.get("relevance_score") or 0) >= THRESH
                or p.get("already_cited")]
    rows.sort(key=lambda p: (p.get("relevance_score") or 0,
                             p.get("discovered_date") or ""), reverse=True)

    st.markdown("---")
    st.markdown(f"### Feed ({len(rows)} papers shown)")

    for p in rows:
        score = p.get("relevance_score") or 0
        flag = _score_color(score)
        title = (p.get("title") or "").replace("[PDF] ", "").strip()
        with st.container(border=True):
            head = (f"{flag} **{title}**")
            st.markdown(head)
            meta_bits = [
                p.get("source", "?"),
                str(p.get("source_type", "?")).replace("_", " "),
                f"discovered {p.get('discovered_date', '?')}",
            ]
            if score:
                meta_bits.append(f"relevance **{score:.3f}**")
            if p.get("already_cited"):
                meta_bits.append("🗄️ already in our references")
            st.caption(" · ".join(meta_bits))
            kw = p.get("matched_keywords") or []
            if kw:
                st.caption("matched: " + ", ".join(kw[:6]))
            review = p.get("impact_description") or ""
            snippet = (p.get("snippet") or "").strip()
            if review:
                st.markdown(f"**Review:** {review}")
            if snippet:
                body = snippet if len(snippet) <= 400 else snippet[:397] + "…"
                st.markdown(f"> {body}")
            url = p.get("url") or ""
            if url:
                st.link_button("Open source", url, use_container_width=False)

    # ── recent scan log ──
    st.markdown("---")
    st.markdown("### Recent scan log")
    if history:
        log = history[-10:][::-1]
        st.table([{
            "date": h.get("date", "?"),
            "new papers": h.get("new_papers", 0),
            "high": h.get("high_relevance", 0),
            "medium": h.get("medium_relevance", 0),
            "low": h.get("low_relevance", 0),
        } for h in log])
    else:
        st.caption("No scan history recorded yet.")

    st.caption(
        "Scoring: 🔴 ≥ 0.40 flagged for manual review · 🟠 0.30–0.40 watch · "
        "🟡 < 0.30 tangential. Reviews are auto-generated at scan time from "
        "matched keywords and abstract context; flagged candidates get a "
        "human disposition recorded in the lab notebook before any citation "
        "decision.")
