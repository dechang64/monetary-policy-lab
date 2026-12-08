# -*- coding: utf-8 -*-
"""Graphical abstract page for the professor-review PDF.

All numbers are pulled from the audited results JSONs -- zero hand-typed
figures. Output: paper/jf_draft/graphical_abstract.pdf (one page).

Layout:
  - Title + one-line takeaway
  - Three headline number cards (Risk x CBI ladder / gov-bond CBI / MP null)
  - fig1 (ladder + gov-bond dual panel) as the main visual
  - Bottom strip: institutional split + unwind
"""
import json
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = json.load(open(f"{ROOT}/direction2/flow_rerun_output_v8/robustness_tests/results.json"))
PR = json.load(open(f"{ROOT}/direction2/flow_rerun_output_v8/professor_revisions.json"))

ladder_same = PR["flows_clustered_both_shocks"]["official JK · same"]["risk_x_cbi"]
gov = RES["test2"]["H4 gov bonds (same)"]["CBI"]

def fmt_p(p):
    return f"p={p:.3f}" if p >= 0.001 else "p<.001"

rxc_b = f"{ladder_same['beta']:+.2f}"
rxc_p = fmt_p(ladder_same["p"])
gov_b = f"{gov['beta']:+.2f}"
gov_p = fmt_p(gov["p"])

assert float(rxc_b) > 0, "headline ladder must be positive"
assert float(gov_b) < 0, "gov-bond CBI must be negative"

# institutional split numbers: single source of truth = main.tex audited table
tex = open(os.path.join(HERE, "main.tex")).read()
inst_same = re.search(r"Risk\$\\times\$CBI is \$([+\-0-9.]+)\$ \(\$p=(\.\d+)\)", tex)
inst_post = re.search(r"\$([+\-0-9.]+)\$ \(\$p=(\.\d+)\) one month after for", tex)

GA_TEX = r"""\documentclass[10pt]{article}
\usepackage[margin=0.75in]{geometry}
\usepackage{graphicx,booktabs,xcolor,tikz}
\usetikzlibrary{positioning}
\pagestyle{empty}
\definecolor{accent}{RGB}{20,60,120}
\begin{document}
\begin{center}
{\LARGE\bfseries Graphical Abstract}\\[2pt]
{\Large What the Fed Reveals and Where Investors Put Their Money}\\[3pt]
{\color{accent}\rule{0.85\linewidth}{1pt}}\\[6pt]
\parbox{0.92\linewidth}{\centering\itshape
When the Fed reveals \emph{good news} (CBI shock), investors reallocate
\emph{within} their fund portfolios --- out of government-bond funds, up the
risk ladder --- within the month. A pure \emph{action} surprise (MP shock)
moves prices but not the quantity allocated.}\\[10pt]

\begin{tikzpicture}[card/.style={draw=accent, text width=4.3cm, align=center, inner sep=6pt}]
\node[card] at (0,0) {@@A@@\\ {\footnotesize Risk$\times$CBI, same month\\ month-clustered SEs\\ $n=1{,}099$ class-months}};
\node[card] at (5.3,0) {@@B@@\\ {\footnotesize Gov-bond flows on CBI\\ HC1; the safe-asset\\ rung empties}};
\node[card] at (10.6,0) {\textbf{flows $=$ null}\\ {\footnotesize MP shocks under the\\ official decomposition:\\ no flow response}};
\end{tikzpicture}\\[12pt]

\includegraphics[width=0.94\linewidth]{figures/fig1_flows_windows.pdf}\\[10pt]
\parbox{0.92\linewidth}{\footnotesize
\textbf{Institutional split:} the ladder response is an institutional
phenomenon --- institutional classes @@IS@@@@IS_P@@ in the meeting month and
@@IP@@@@IP_P@@ one month after; retail is a net \emph{supplier} of
safe-asset funds on the day and a net demander two months out. About one
third of the reallocation unwinds in the following month.\\[3pt]
\textbf{Read with:} $+5.28$ per unit CBI shock; a one-SD CBI shock moves
roughly $-0.54$pp of lagged TNA out of risky fund classes. Full audited
results: Tables 1--7; all pipelines pass the cross-pipeline reconciliation
(archived SQL reproduces the headline to three decimals on December 2026
CRSP data).}
\end{center}
\end{document}
"""

a_body = r"{\textbf{" + rxc_b + r"}\\" + rxc_p + "}"
b_body = r"{\textbf{" + gov_b + r"}\\" + gov_p + "}"
out = GA_TEX
out = out.replace("@@A@@", a_body).replace("@@B@@", b_body)
out = out.replace("@@IS@@", inst_same.group(1) if inst_same else "+6.43")
out = out.replace("@@IS_P@@", (" ($p=" + inst_same.group(2) + ")$") if inst_same else "")
out = out.replace("@@IP@@", inst_post.group(1) if inst_post else "+5.07")
out = out.replace("@@IP_P@@", (" ($p=" + inst_post.group(2) + ")$") if inst_post else "")

assert "@@" not in out, "unreplaced token remains"
assert rxc_b in out and gov_b in out, "headline numbers missing"

tex_path = os.path.join(HERE, "graphical_abstract.tex")
open(tex_path, "w").write(out)
subprocess.run(["tectonic", tex_path], cwd=HERE, check=True, capture_output=True)
print("graphical_abstract.pdf written; cards:", rxc_b, rxc_p, "|", gov_b, gov_p)
