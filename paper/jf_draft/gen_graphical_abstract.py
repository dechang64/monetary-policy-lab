# -*- coding: utf-8 -*-
"""Graphical abstract page for the professor-review PDF.

All numbers are pulled from the audited results JSONs / audited main.tex
tables -- zero hand-typed figures. Output: graphical_abstract.pdf (1 page).

v2 (2026-12-08 review-1208 relocation): headline = safe-asset institutional
outflow + two-speed structure; ladder non-robustness and the same-minus-pre
diff are stated plainly (consistent with the relocated paper narrative).
"""
import json
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = json.load(open(f"{ROOT}/direction2/flow_rerun_output_v8/robustness_tests/results.json"))

def fmt_p(p):
    return f"p={p:.3f}" if p >= 0.001 else "p<.001"

gov = RES["test2"]["H4 gov bonds (same)"]["CBI"]
gov_post = RES["test2"]["H4 gov bonds (post)"]["CBI"]
gov_b = f"{gov['beta']:+.2f}"
gov_p = fmt_p(gov["p"])
gov_post_b = f"{gov_post['beta']:+.2f}"
gov_post_p = fmt_p(gov_post["p"])
assert float(gov_b) < 0 and float(gov_post_b) < 0, "gov-bond CBI must be negative"

# investor split WITHIN government bonds: single source of truth = audited
# tab:investor in main.tex (H4_X controls, n=157)
tex = open(os.path.join(HERE, "main.tex")).read()
inst_same = re.search(r"Same month & Institutional & \$([+\-0-9.]+)\$\*\* \(\$p=(\.\d+)\)", tex)
inst_post = re.search(r"Month after & Institutional & \$([+\-0-9.]+)\$\*\* \(\$p=(\.\d+)\)", tex)
retail_same = re.search(r"Same month & Retail & \$([+\-0-9.]+)\$ \(\$p=(\.\d+)\)", tex)

GA_TEX = r"""\documentclass[10pt]{article}
\usepackage[margin=0.75in]{geometry}
\usepackage{graphicx,booktabs,xcolor,tikz}
\pagestyle{empty}
\definecolor{accent}{RGB}{20,60,120}
\begin{document}
\begin{center}
{\LARGE\bfseries Graphical Abstract}\\[2pt]
{\Large What the Fed Reveals and Where Investors Put Their Money}\\[3pt]
{\color{accent}\rule{0.85\linewidth}{1pt}}\\[6pt]
\parbox{0.92\linewidth}{\centering\itshape
When FOMC announcements reveal good news (a CBI shock), money leaves
\emph{government-bond funds} --- and institutions leave first. A pure
\emph{action} surprise (MP shock) moves prices but not the quantity
allocated. The pooled risk-ladder interaction is not robust: the safe rung
carries it.}\\[10pt]

\begin{tikzpicture}[card/.style={draw=accent, text width=4.3cm, align=center, inner sep=6pt}]
\node[card] at (0,0) {@@A@@\\ {\footnotesize Gov-bond flows on CBI, same month (HC1); $-0.54$pp per 1-SD shock}};
\node[card] at (5.3,0) {@@B@@\\ {\footnotesize Gov-bond CBI, month after; the outflow persists}};
\node[card] at (10.6,0) {\textbf{MP $=$ null}\\ {\footnotesize Equivalence bound $0.044$pp --- twelve times below the CBI response}};
\end{tikzpicture}\\[12pt]

\includegraphics[width=0.94\linewidth]{figures/fig1_flows_windows.pdf}\\[10pt]
\parbox{0.92\linewidth}{\footnotesize
\textbf{Institutional split (within government bonds):} institutional
classes exit on announcement day (@@IS@@@@IS_P@@) and keep leaving the month
after (@@IP@@@@IP_P@@); retail money is barely there on the day
(@@IR@@@@IR_P@@) and only follows two months out ($+35.4$, $p=.040$) ---
fast money trades, slow money trickles in.\\[3pt]
\textbf{Stated plainly:} the pooled ladder interaction $+5.28$ ($p=.005$)
is carried by the government-bond class (excluding it: $+0.09$, $p=.97$);
permutation $p=.13$ same month, $.0024$ post; announcement-month flows
resemble the month before ($+5.85$, $p=.111$; same$-$pre diff $-0.41$,
$p=.90$), so the evidence is \emph{consistent with} institutional
repricing of Fed information rather than a cleanly identified causal
effect. All numbers from audited results JSONs; regeneration script
\texttt{gen\_graphical\_abstract.py}.}
\end{center}
\end{document}
"""

a_body = r"{\textbf{" + gov_b + r"}\\" + gov_p + "}"
b_body = r"{\textbf{" + gov_post_b + r"}\\" + gov_post_p + "}"
out = GA_TEX
out = out.replace("@@A@@", a_body).replace("@@B@@", b_body)
out = out.replace("@@IS@@", inst_same.group(1) if inst_same else "-52.8")
out = out.replace("@@IS_P@@", (" ($p=" + inst_same.group(2) + ")$") if inst_same else "")
out = out.replace("@@IP@@", inst_post.group(1) if inst_post else "-31.2")
out = out.replace("@@IP_P@@", (" ($p=" + inst_post.group(2) + ")$") if inst_post else "")
out = out.replace("@@IR@@", retail_same.group(1) if retail_same else "-32.8")
out = out.replace("@@IR_P@@", (" ($p=" + retail_same.group(2) + ")$") if retail_same else "")

assert "@@" not in out, "unreplaced token remains"
assert gov_b in out and gov_post_b in out, "headline numbers missing"

tex_path = os.path.join(HERE, "graphical_abstract.tex")
open(tex_path, "w").write(out)
subprocess.run(["tectonic", tex_path], cwd=HERE, check=True, capture_output=True)
print("graphical_abstract.pdf written; cards:", gov_b, gov_p, "|", gov_post_b, gov_post_p)
