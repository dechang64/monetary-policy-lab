# -*- coding: utf-8 -*-
"""Warren Buffett Memorial page (Dec 2026). English, black-gold style."""
import os

import streamlit as st

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(BASE, "assets", "buffett_ten.jpg")

TEN = [
    ("Patience & Compounding", "No one wants to get rich slowly.",
     "Let time be your friend — never interrupt compounding out of "
     "impatience."),
    ("Contrarian Thinking", "Be fearful when others are greedy, and greedy "
     "when others are fearful.",
     "Independent judgment matters more than following market sentiment."),
    ("Risk", "Only when the tide goes out do you discover who's been "
     "swimming naked.",
     "Prosperity always ends; real strength survives the cycle."),
    ("Rolling Snowball", "Life is like a snowball. Find very wet snow and a "
     "very long hill.",
     "Pick the right direction first, then hand the rest to time."),
    ("Price vs. Value", "Price is what you pay; value is what you get.",
     "Tell them apart, and don't be dragged around by short-term moves."),
    ("Margin of Safety", "Rule No. 1: Never lose money. Rule No. 2: Never "
     "forget Rule No. 1.",
     "Protecting the downside beats chasing quick money."),
    ("Long-Termism", "If you aren't willing to own a stock for ten years, "
     "don't even think about owning it for ten minutes.",
     "Before deciding, ask whether you can afford to be tested by time."),
    ("Reputation", "It takes 20 years to build a reputation and five "
     "minutes to ruin it.",
     "Character and credit are the most durable moats."),
    ("Circle of Competence", "You don't have to make many right calls in a "
     "life — just avoid the big mistakes.",
     "Stay inside your circle and steer clear of risks you don't "
     "understand."),
    ("Invest in Yourself", "The best investment you can make is in "
     "yourself.",
     "Keep learning; make cognition and ability your longest-lived "
     "assets."),
]

TIMELINE = [
    ("1930", "Born in Omaha, Nebraska — the 'ovarian lottery' he would "
     "spend a lifetime acknowledging."),
    ("1965", "Takes control of Berkshire Hathaway, a failing textile mill."),
    ("1998", "The ovarian-lottery thought experiment, University of "
     "Florida: 5.8 billion balls, and you don't know which one you'll "
     "draw."),
    ("2006", "Commits to giving away virtually all of his Berkshire stock; "
     "co-founds the Giving Pledge (2010)."),
    ("2007", "Senate Finance Committee testimony: ' dynastic wealth is the "
     "enemy of a meritocracy' — pick the 2020 Olympic team by choosing the "
     "2000 gold medalists' eldest sons."),
    ("2011", "New York Times op-ed: his own federal tax rate, 17.4%, lower "
     "than any of the 20 people in his office (avg. 36%)."),
    ("2025", "Final shareholder letter, Nov 10: 'Kindness also compounds — "
     "faster than anything Charlie and I ever bought.' And the last line: "
     "'Remember: the cleaning lady and the chairman are both people.'"),
    ("2026", "September: retires as Chairman. December 1: passes away "
     "peacefully at 96."),
]

FACTS = [
    ("$158B", "personal fortune at death"),
    ("$66B+", "given away over his lifetime"),
    ("19.7%", "Berkshire CAGR, 1965–2025"),
    ("10.5%", "S&P 500 incl. dividends, same span"),
]


def render():
    st.markdown("# 🕯️ Warren E. Buffett — In Memoriam")
    st.markdown(
        "**1930 – 2026** · Chairman Emeritus, Berkshire Hathaway Inc. "
        "· Passed away peacefully on December 1, 2026, in Omaha, aged 96.")
    st.markdown(
        "*\"Remember: the cleaning lady and the chairman are both "
        "people.\"* — final shareholder letter, November 10, 2025")

    if os.path.exists(IMG):
        c1, c2, c3 = st.columns([1, 2, 1])
        c2.image(IMG, use_container_width=True)

    # ── facts strip ──
    cols = st.columns(4)
    for col, (num, label) in zip(cols, FACTS):
        col.metric(num, label)
    st.caption("Sources: Berkshire Hathaway announcement (Dec 1, 2026) "
               "and public obituary reporting. 1965–2025 CAGR per company "
               "disclosures.")

    # ── the ten ──
    st.markdown("---")
    st.markdown("## Ten Principles of Wealth and Life")
    st.caption("Patience, value, and long-termism. English rendering of "
               "the widely shared ten-point card; translations are ours.")
    for i, (tag, quote, note) in enumerate(TEN, 1):
        with st.container(border=True):
            st.markdown(
                f"**{i:02d} · {tag}**\n\n> {quote}\n\n{note}")

    # ── timeline ──
    st.markdown("---")
    st.markdown("## A Life in Honesty")
    for year, text in TIMELINE:
        st.markdown(f"**{year}** — {text}")

    # ── the uncomfortable part ──
    st.markdown("---")
    st.markdown("## What He Refused to Sugar-Coat")
    st.markdown(
        "The obituaries all cite the returns. The rarer thing is what he "
        "insisted on saying from the winner's side of the table:\n\n"
        "- **He decomposed his own success into luck.** Healthy, smart, "
        "white, male, born in the right country at the right time — "
        "\"wow, thank you, Lady Luck.\"\n"
        "- **He filed his own tax return into evidence.** 17.4% against "
        "his office's 36%: *\"If you make money with money, your tax "
        "burden may be lower than mine; if you make money with your "
        "body, yours will surely be higher.\"*\n"
        "- **He declared which side started the class war.** \"There is "
        "class warfare, all right, but it's my class, the rich class, "
        "that's making war, and we're winning.\" (Ben Stein interview, "
        "NYT, Nov 26, 2006 — not a Civilization quote.)\n"
        "- **He discounted his own philanthropy.** Giving 99% \"cost\" "
        "him nothing he needed, while millions give up movie tickets and "
        "dinners; and time — a mentor's friendship to a child in "
        "trouble — is worth more than any check.")
    st.markdown(
        "A man at the very top of the market spent his last letter asking "
        "the market to remember the person who cleans the office. That "
        "was not sentiment. That was the whole thesis.")

    # ── market reaction ──
    st.markdown("---")
    st.markdown("## The Market's Reply")
    st.markdown(
        "The announcement came after hours on Dec 1. Berkshire Class B "
        "closed the next day at **$573.72 → $573.36** — essentially "
        "flat. Not indifference: architecture. Succession was settled in "
        "September, the portfolio runs itself, and the founder spent six "
        "decades making his own absence survivable. A company whose "
        "founder's death moves the price by 0.06% is his final argument "
        "that institutions should outlive individuals.")
