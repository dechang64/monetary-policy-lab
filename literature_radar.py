#!/usr/bin/env python3
"""
Literature Radar — Automated research paper monitoring for Monetary Policy Lab

Searches multiple sources for new papers related to FOMC/monetary policy/NLP,
scores relevance, generates comparison analysis, and maintains a database.

Sources: SSRN, arXiv q-fin, NBER, BIS/IMF/Fed working papers, RePEc
Output: literature_radar.json + daily digest
"""
import json
import os
import re
import time
import hashlib
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path

# ── Config ──
LAB_DIR = Path("/home/z/my-project/monetary-policy-lab")
RADAR_DB = LAB_DIR / "results" / "literature_radar.json"
DIGEST_DIR = LAB_DIR / "results" / "literature_digests"

# Keywords organized by dimension
KEYWORDS = {
    "core": [
        "FOMC", "monetary policy surprise", "central bank communication",
        "federal reserve", "monetary policy shock", "policy rate decision",
    ],
    "method": [
        "sentiment analysis", "NLP", "large language model", "LLM",
        "text analysis", "hawkish dovish", "FinBERT", "GPT",
        "natural language processing", "transformer", "CB-LM",
        "dictionary-based", "bag-of-words",
    ],
    "data": [
        "high-frequency identification", "target path factor", "Kuttner",
        "Gürkaynak Sack Swanson", "GSS", "high-frequency shock",
        "monetary policy surprises", "event study",
    ],
    "extension": [
        "forward guidance", "information shock", "term premium",
        "risk premium channel", "zero lower bound", "ZLB",
        "quantitative easing", "central bank language",
        "monetary policy transmission", "expectations channel",
    ],
}

# Our paper's core findings (for relevance scoring)
OUR_FINDINGS = {
    "target_shock_significant": "Target shock is significant predictor of FOMC sentiment (p=0.017)",
    "path_shock_not_significant": "Path shock is not significant for sentiment (p=0.152)",
    "low_r2": "R² is modest (1.57%), suggesting sentiment captures only a fraction of shock variation",
    "cb_beats_lm": "CB-only score outperforms combined LM+CB (R² 3.90% vs 1.57%)",
    "h4_null": "Forward guidance interaction is null (p=0.991)",
    "dual_channel_null": "Risk premium channel not detectable at daily frequency",
    "forward_looking_mismatch": "Forward-looking sentiment dimension does not improve path shock significance",
    "novelty_weighting": "Statement novelty weighting improves R² by 45%",
}

# Already-cited papers (to avoid duplicates)
# 2026-12-11 fix (SIXTH already_cited miss): radar reported Jarociński & Karadi
# (2025) "Monetary policy surprises with imperfect information" (CEPR DP19923
# = SSRN 7551819) as a NEW paper although it has been cited in our paper's
# bibliography since 12-04. Two root causes, both different from the 12-10
# fifth miss (which was a matching-scope bug inside a correct list):
#   (1) this hardcoded list had drifted from the actual bibliography
#       (27 strings vs 49 \bibitem entries — JK 2025 was never added here);
#   (2) accent mismatch: ref 'Jarociński' (LaTeX \'n) vs SSRN byline
#       'Jarocinski' (ASCII) — even present entries could not match.
# Fix: CITED_REFS is now parsed at import time from
# paper/jf_draft/main.tex (\bibitem[Label(Year)]{Key} + body title), accents
# folded on both sides; is_already_cited matches on structured refs. The
# list below is kept ONLY as a fallback when main.tex is missing/unparseable.
LEGACY_REFERENCES = [
    "Acosta 2022", "Apel Blix 2014", "Bauer Swanson 2023",
    "Blinder et al 2008", "Campbell et al 2012", "Chen Granville Matousek 2025",
    "Christiano et al 1999", "Cieslak et al 2019", "Devlin et al 2019",
    "Federal Reserve Board 2024", "Friedman Schwartz 1963",
    "Gambacorta et al 2024", "Gambacorta et al 2025",
    "Gertler Gilchrist 1994", "Gürkaynak et al 2005",
    "Hansen et al 2018", "Jarociński Karadi 2020",
    "Jarociński Karadi 2025",
    "Kuttner 2001", "Loughran McDonald 2011",
    "Nakamura Steinsson 2018", "Newey West 1987",
    "Romer Romer 2004", "Swanson 2021", "Tadle 2022",
    "Weinig 2025", "Yang et al 2020", "Yao Chai 2025",
]

# Surnames never worth author-line matching (org names / stat-method names)
_GENERIC_SURNAMES = {"and", "et", "al", "federal", "reserve", "board",
                     "united", "states", "central", "bank"}
# Words too common in this literature to discriminate titles
_TITLE_STOPWORDS = {"and", "the", "with", "from", "for", "that", "this",
                    "role", "evidence", "novel", "empirical", "response"}
_TITLE_GENERIC = {"monetary", "policy", "economic", "economics", "journal",
                  "working", "paper", "federal", "reserve", "bank",
                  "central", "market", "markets", "financial", "finance",
                  "money", "interest", "rate", "rates", "asset", "assets",
                  "prices", "price", "model", "models", "funds", "study",
                  "analysis", "communication", "announcements"}


def _fold_accents(s):
    """Fold LaTeX accent macros and Unicode diacritics to ASCII letters.

    Both directions of the sixth-miss root cause live here: our refs carry
    LaTeX accents ('Jaroci\\'{n}ski') while search-result bylines carry
    ASCII ('Jarocinski') or Unicode accents ('Jarociński') — fold all forms
    to the same ASCII baseline before comparing.
    """
    # LaTeX accent macros with braces: \'{n} \~{n} \"{u} \c{c} \v{s} ...
    s = re.sub(r"\\['`^\"~=.]\{\\?([a-zA-Z])\}", r"\1", s)
    s = re.sub(r"\\[cvuHbr]\{\\?([a-zA-Z])\}", r"\1", s)
    # Bare accents without braces: \'e, \"u
    s = re.sub(r"\\['`^\"~=.]([a-zA-Z])", r"\1", s)
    # Special letters
    s = re.sub(r"\\ss\b", "ss", s)
    s = re.sub(r"\\[oO]\b", lambda m: "o" if m.group(0)[1] == "o" else "O", s)
    s = re.sub(r"\\[aA]\b", lambda m: "a" if m.group(0)[1] == "a" else "A", s)
    # Unicode: decompose and drop combining marks (ń -> n, ü -> u)
    s = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def _parse_cited_refs(tex_path):
    """Parse \bibitem[label(Year)]{Key} entries from the paper bibliography.

    Returns structured refs: {'surnames': [...lowercase...],
    'year': int|None, 'distinctive_tokens': [...]}. Titles are taken from
    the body text after the '(Year).' marker (first sentence), distinctive
    tokens filtered against stopwords/generic words.
    """
    refs = []
    try:
        text = Path(tex_path).read_text(encoding="utf-8")
    except Exception:
        return refs
    for chunk in text.split("\\bibitem")[1:]:
        m = re.match(r"\s*\[([^\]]*)\]\s*\{([^{}]*)\}", chunk)
        if not m:
            continue
        label = _fold_accents(m.group(1))
        ym = re.search(r"\((\d{4})\)", label)
        year = int(ym.group(1)) if ym else None
        surnames = [t for t in re.split(r"[^A-Za-z]+", label)
                    if t and t[0].isupper() and t.lower() not in _GENERIC_SURNAMES]
        surnames = [s.lower() for s in surnames]
        body = _fold_accents(chunk[m.end():]).lower()
        tm = re.search(r"\(\d{4}\)\.\s*(.+?)\.", body, re.S)
        title = tm.group(1) if tm else ""
        toks = [t for t in re.split(r"[^a-z]+", title)
                if len(t) > 3 and not t.isdigit()
                and t not in _TITLE_STOPWORDS and t not in _TITLE_GENERIC]
        refs.append({"surnames": surnames, "year": year,
                     "distinctive_tokens": toks})
    return refs


CITED_REFS = _parse_cited_refs(LAB_DIR / "paper" / "jf_draft" / "main.tex")
_LEGACY_FOLDED = [_fold_accents(r).lower() for r in LEGACY_REFERENCES]


def load_db():
    """Load existing literature radar database."""
    if RADAR_DB.exists():
        with open(RADAR_DB, 'r') as f:
            return json.load(f)
    return {"papers": [], "last_scan": None, "scan_history": []}


def save_db(db):
    """Save literature radar database."""
    RADAR_DB.parent.mkdir(parents=True, exist_ok=True)
    with open(RADAR_DB, 'w') as f:
        json.dump(db, f, indent=2, ensure_ascii=False)


def paper_id(title, url="", authors="", year=""):
    """Generate unique ID for a paper.
    
    Prefers stable URL identifiers (SSRN abstractid, arXiv id) over title
    hashing. Rationale (2026-11-13): search-result titles carry unstable
    noise -- "[PDF]" prefixes, " - SSRN" suffixes, varying truncation --
    which changed the title hash and re-reported already-vetted papers as
    "new" (Crane et al. SSRN 7513339: 10-02/11-10/11-13; Espel SSRN
    5120300: 11-11/11-13). URL keys are stable across title variations.
    """
    url = url or ""
    # 1. Stable URL keys first
    m = re.search(r'abstract_?id=(\d+)', url)
    if m:
        return f"ssrn_{m.group(1)}"
    # (2026-11-24) 'html' added: arXiv serves the same paper under /abs/,
    # /pdf/ and /html/<id>vN paths; html-only hits fell through to title-hash
    # IDs and re-reported as new (arXiv 2510.00205: 11-11 hash vs 11-24 pdf).
    m = re.search(r'arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})(?:v\d+)?', url)
    if m:
        return f"arxiv_{m.group(1)}"
    # 2. Normalized-title fallback (strip noise prefixes/suffixes, unify case)
    t = (title or "").strip()
    t = re.sub(r'^\s*\[PDF\]\s*', '', t, flags=re.IGNORECASE)
    t = re.sub(r'\s*[-\u2013\u2014]\s*(SSRN(?:\s+eLibrary)?|arXiv(?:\s+eLibrary)?)\s*$', '', t, flags=re.IGNORECASE)
    t = re.sub(r'\s+', ' ', t).lower()
    raw = f"{t}|{authors}|{year}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def normalize_title(title):
    """Normalize a title for same-paper comparison (2026-12-16).

    Strips [PDF] prefixes, trailing footnote digits (search results carry
    artifacts like 'Predictive Power of Inferred Fed Surprises1'), and
    collapses whitespace/case.
    """
    t = (title or "").strip()
    t = re.sub(r'^\s*\[PDF\]\s*', '', t, flags=re.IGNORECASE)
    t = re.sub(r'\s*[-\u2013\u2014]\s*(SSRN(?:\s+eLibrary)?|arXiv(?:\s+eLibrary)?)\s*$', '', t, flags=re.IGNORECASE)
    t = re.sub(r'[\d]+$', '', t)  # trailing footnote digits ('...Surprises1')
    t = re.sub(r'[^\w\u00C0-\u024F]+$', '', t)  # trailing punctuation left behind
    return re.sub(r'\s+', ' ', t).lower().strip()


def _byline_key(snippet):
    """Extract surname+year byline ('by E Nelson · 2021') from a search
    snippet, if present. Returns (surname, year) or None."""
    s = snippet or ""
    m = re.search(r'by\s+([A-Z])\s+([A-Za-z\u00C0-\u024F-]+)\s*[\u00b7\u2022\u2013-]\s*((?:19|20)\d{2})', s)
    if m:
        return (m.group(2).lower(), m.group(3))
    return None


def _word_prefix_count(ta, tb):
    """Word-level prefix test between two normalized titles (2026-12-18).

    Search engines truncate trailing words from result titles (SSRN 5681210
    came back as 'MONETARY POLICY SHOCKS: A NEW HOPE LARGE LANGUAGE', losing
    'MODELS' vs the DB's full title), so normalize_title equality can miss
    the same paper. Splitting on non-alphanumerics makes ': a new hope —'
    vs ' a new hope' comparable; returns the shared prefix word count if one
    title is a word-level prefix of the other, else 0.
    """
    wa = [w for w in re.split(r'[^a-z0-9\u00C0-\u024F]+', ta) if w]
    wb = [w for w in re.split(r'[^a-z0-9\u00C0-\u024F]+', tb) if w]
    if len(wa) > len(wb):
        wa, wb = wb, wa
    if len(wa) < 6:
        return 0
    return len(wa) if wa == wb[:len(wa)] else 0


def same_paper(p_a, p_b):
    """Evidence-based same-paper test for entries whose IDs differ
    (2026-12-16, dedup miss #7: SSRN hosts the same paper under multiple
    abstract IDs -- Aksit & Zhang 7436040/7436080, Nelson 3784642/3865422
    -- so URL keys alone cannot dedup).

    Title match is necessary but NOT sufficient: genuinely different
    papers can share a title (verified: 'Central Bank Communication
    Channel' = two different papers, FinBERT-CBS vs FSRs, in the DB).
    Suppress as duplicate only when title matches AND one of:
      (a) normalized snippet prefixes (first 100 chars) match;
      (b) both snippets carry the same byline surname+year;
      (c) either snippet is empty (insufficient evidence to distinguish,
          title identity of a substantive title is strong enough).
    Titles shorter than 20 chars are too collision-prone to trust.

    2026-12-18 (dedup miss #8, Fernández-Fuertes 5669212/5681210):
    search-result truncation breaks title equality, so a word-level
    prefix match (>= 8 words: strong enough evidence alone -- random
    collision across distinct papers is negligible at that length;
    6-7 words still require (a)/(b)/(c) evidence) now also qualifies
    as a title match. Both titles must still be >= 20 chars.
    """
    ta, tb = normalize_title(p_a.get("title", "")), normalize_title(p_b.get("title", ""))
    if not ta or len(ta) < 20 or not tb or len(tb) < 20:
        return False
    prefix_n = _word_prefix_count(ta, tb)
    exact_title = ta == tb
    if not exact_title and prefix_n == 0:
        return False
    sa = (p_a.get("snippet") or "").strip()
    sb = (p_b.get("snippet") or "").strip()
    # Long word-prefix truncation (>= 8 words) is decisive on its own:
    # both snippets are non-empty and the titles are distinct papers, so
    # the truncated form cannot reproduce 8+ leading words by chance.
    if not exact_title and prefix_n >= 8:
        return True
    if not sa or not sb:
        return True  # (c)
    # (a) snippet prefix comparison, ignoring whitespace/case
    na = re.sub(r'\s+', ' ', sa).lower()[:100]
    nb = re.sub(r'\s+', ' ', sb).lower()[:100]
    if na and na == nb:
        return True
    # (b) shared byline
    ba, bb = _byline_key(sa), _byline_key(sb)
    if ba and ba == bb:
        return True
    return False


def score_relevance(title, abstract, source_type="working_paper"):
    """
    Score paper relevance to our research (0-1).
    
    Uses weighted keyword matching with partial credit.
    Core keywords are weighted 3x, method 2x, data 1.5x.
    """
    text = f"{title} {abstract}".lower()
    
    # Flatten all keywords with weights
    weighted_terms = []
    for term in KEYWORDS["core"]:
        weighted_terms.append((term, 3.0))
    for term in KEYWORDS["method"]:
        weighted_terms.append((term, 2.0))
    for term in KEYWORDS["data"]:
        weighted_terms.append((term, 1.5))
    for term in KEYWORDS["extension"]:
        weighted_terms.append((term, 1.0))
    
    # Score: sum of weights for matched terms, normalized
    total_weight = sum(w for _, w in weighted_terms)
    matched_weight = 0
    matched_keywords = []
    
    for term, weight in weighted_terms:
        # Match term or its stem (simple: allow plural/verb forms)
        term_lower = term.lower()
        # Check exact match first
        if term_lower in text:
            matched_weight += weight
            matched_keywords.append(term)
        # Check with common suffixes
        elif term_lower.rstrip('e') + 'ion' in text:  # e.g., communicate -> communication
            matched_weight += weight * 0.8
            matched_keywords.append(f"{term}~")
        elif term_lower + 's' in text:
            matched_weight += weight * 0.9
            matched_keywords.append(f"{term}~")
        elif term_lower + 'ed' in text:
            matched_weight += weight * 0.8
            matched_keywords.append(f"{term}~")
        elif term_lower + 'ing' in text:
            matched_weight += weight * 0.8
            matched_keywords.append(f"{term}~")
    
    # Normalize to 0-1, with diminishing returns (sqrt)
    raw_score = matched_weight / total_weight
    relevance = min(raw_score ** 0.5, 1.0)
    
    # Bonus for working papers (more recent/cutting edge)
    if source_type == "working_paper":
        relevance = min(relevance * 1.15, 1.0)
    
    # Determine impact type
    impact_type = "tangential"
    if any(t in text for t in ["FOMC", "federal reserve", "central bank communication"]):
        if any(t in text for t in ["sentiment", "NLP", "LLM", "text analysis", "language model"]):
            impact_type = "methodology_upgrade"
        elif any(t in text for t in ["surprise", "shock", "high-frequency"]):
            impact_type = "identification_strategy"
        else:
            impact_type = "directly_related"
    elif any(t in text for t in ["sentiment", "NLP", "LLM", "text analysis"]):
        impact_type = "methodology_related"
    
    return round(relevance, 3), impact_type, matched_keywords


def classify_impact(paper, relevance_score):
    """
    Classify how a paper impacts our research.
    Returns: (impact_type, description)
    """
    text = f"{paper.get('title', '')} {paper.get('abstract', '')}".lower()
    
    # Check for direct challenges
    if any(t in text for t in ["narrative surprise", "text-based surprise", "replaces high-frequency"]):
        return ("paradigm_threat", 
                "Challenges our reliance on high-frequency surprise data — text-derived surprises may substitute")
    
    if any(t in text for t in ["risk premium channel", "term premium", "two channels"]):
        return ("methodological_challenge",
                "Suggests our single-equation model misses a risk premium channel")
    
    if any(t in text for t in ["topic decomposition", "topic-specific", "four topics", "dimension"]):
        return ("measurement_improvement",
                "Topic-decomposed sentiment could improve our R² by reducing signal dilution")
    
    if any(t in text for t in ["CB-LM", "central bank language model", "domain-specific model"]):
        return ("upgrade_path",
                "Domain-specific LM offers reproducible upgrade from dictionary approach")
    
    if any(t in text for t in ["uncertainty", "confidence", "calibration"]):
        return ("methodological_improvement",
                "Uncertainty quantification could improve signal-to-noise ratio")
    
    if any(t in text for t in ["cross-country", "ECB", "Bank of Japan", "Bundesbank"]):
        return ("extension_opportunity",
                "Cross-country comparison could test generalizability of our findings")
    
    if any(t in text for t in ["forward guidance", "FG", "zero lower bound", "ZLB"]):
        return ("h4_context",
                "Provides context for our null forward guidance interaction result")
    
    if any(t in text for t in ["GPT-4", "GPT-5", "Claude", "Gemini", "generative AI"]):
        return ("technology_update",
                "New LLM capabilities may improve sentiment measurement")
    
    if relevance_score >= 0.5:
        return ("relevant", "Relevant to our research but no direct methodological challenge")
    
    return ("tangential", "Tangentially related — may be useful for literature review")


def search_ssrn():
    """Search SSRN for new FOMC/monetary policy papers."""
    papers = []
    queries = [
        "FOMC monetary policy sentiment NLP LLM",
        "central bank communication text analysis 2024 2025",
        "monetary policy surprise forward guidance NLP",
        "hawkish dovish sentiment dictionary central bank",
    ]
    
    for query in queries:
        try:
            import subprocess
            result = subprocess.run(
                ["z-ai", "function", "-n", "web_search",
                 "-a", json.dumps({"query": f"site:ssrn.com {query}", "num": 8}),
                 "-o", "/tmp/ssrn_search.json"],
                capture_output=True, text=True, timeout=30
            )
            with open("/tmp/ssrn_search.json") as f:
                data = json.load(f)
            results = data if isinstance(data, list) else data.get("results", [])
            for r in results:
                if isinstance(r, dict):
                    url = r.get("url", "")
                    if "ssrn.com" in url:
                        papers.append({
                            "title": r.get("name", r.get("title", "")),
                            "url": url,
                            "snippet": r.get("snippet", ""),
                            "source": "SSRN",
                            "source_type": "working_paper",
                        })
        except Exception as e:
            print(f"  SSRN search error: {e}")
        time.sleep(0.5)
    
    return papers


def search_arxiv():
    """Search arXiv q-fin for new papers."""
    papers = []
    queries = [
        "FOMC monetary policy NLP sentiment",
        "central bank communication LLM text analysis",
        "monetary policy surprise identification",
    ]
    
    for query in queries:
        try:
            import subprocess
            result = subprocess.run(
                ["z-ai", "function", "-n", "web_search",
                 "-a", json.dumps({"query": f"site:arxiv.org q-fin {query}", "num": 5}),
                 "-o", "/tmp/arxiv_search.json"],
                capture_output=True, text=True, timeout=30
            )
            with open("/tmp/arxiv_search.json") as f:
                data = json.load(f)
            results = data if isinstance(data, list) else data.get("results", [])
            for r in results:
                if isinstance(r, dict):
                    url = r.get("url", "")
                    if "arxiv.org" in url:
                        papers.append({
                            "title": r.get("name", r.get("title", "")),
                            "url": url,
                            "snippet": r.get("snippet", ""),
                            "source": "arXiv",
                            "source_type": "working_paper",
                        })
        except Exception as e:
            print(f"  arXiv search error: {e}")
        time.sleep(0.5)
    
    return papers


def search_central_banks():
    """Search BIS, IMF, Fed for new working papers."""
    papers = []
    queries = [
        "BIS working paper monetary policy NLP language model 2024 2025",
        "IMF working paper central bank communication LLM 2025",
        "Federal Reserve FEDS notes FOMC generative AI 2024 2025",
        "Bundesbank monetary policy communication artificial intelligence 2025",
    ]
    
    for query in queries:
        try:
            import subprocess
            result = subprocess.run(
                ["z-ai", "function", "-n", "web_search",
                 "-a", json.dumps({"query": query, "num": 5}),
                 "-o", "/tmp/cb_search.json"],
                capture_output=True, text=True, timeout=30
            )
            with open("/tmp/cb_search.json") as f:
                data = json.load(f)
            results = data if isinstance(data, list) else data.get("results", [])
            for r in results:
                if isinstance(r, dict):
                    url = r.get("url", "")
                    # Classify source
                    if "bis.org" in url:
                        source = "BIS"
                        stype = "central_bank"
                    elif "imf.org" in url:
                        source = "IMF"
                        stype = "central_bank"
                    elif "federalreserve.gov" in url:
                        source = "Fed"
                        stype = "central_bank"
                    elif "bundesbank.de" in url:
                        source = "Bundesbank"
                        stype = "central_bank"
                    else:
                        source = "Web"
                        stype = "working_paper"
                    papers.append({
                        "title": r.get("title", ""),
                        "url": url,
                        "snippet": r.get("snippet", ""),
                        "source": source,
                        "source_type": stype,
                    })
        except Exception as e:
            print(f"  Central bank search error: {e}")
        time.sleep(0.5)
    
    return papers


def search_journals():
    """Search for newly published journal articles."""
    papers = []
    queries = [
        "Journal of Monetary Economics FOMC sentiment NLP 2024 2025",
        "Journal of Finance central bank communication text 2024 2025",
        "Journal of Financial Economics monetary policy surprise 2024 2025",
        "American Economic Review monetary policy communication 2024 2025",
    ]
    
    for query in queries:
        try:
            import subprocess
            result = subprocess.run(
                ["z-ai", "function", "-n", "web_search",
                 "-a", json.dumps({"query": query, "num": 5}),
                 "-o", "/tmp/journal_search.json"],
                capture_output=True, text=True, timeout=30
            )
            with open("/tmp/journal_search.json") as f:
                data = json.load(f)
            results = data if isinstance(data, list) else data.get("results", [])
            for r in results:
                if isinstance(r, dict):
                    papers.append({
                        "title": r.get("title", ""),
                        "url": r.get("url", ""),
                        "snippet": r.get("snippet", ""),
                        "source": "Journal",
                        "source_type": "top_journal",
                    })
        except Exception as e:
            print(f"  Journal search error: {e}")
        time.sleep(0.5)
    
    return papers


def deduplicate(papers):
    """Remove duplicate papers based on URL and very similar titles."""
    seen_urls = set()
    unique = []
    
    for p in papers:
        # URL dedup
        url = p.get("url", "")
        if url and url in seen_urls:
            continue
        if url:
            seen_urls.add(url)
        
        # Skip empty titles
        title = p.get("title", "").strip()
        if not title or len(title) < 10:
            continue
        
        # ID dedup
        pid = paper_id(title, url=url, authors=p.get("source", ""))
        p["id"] = pid
        
        # Check if we already have this ID
        existing = [u for u in unique if u["id"] == pid]
        if existing:
            continue
        
        # Same-paper evidence dedup (2026-12-16): same paper can arrive in
        # one scan under different URL keys (SSRN duplicate abstract IDs,
        # cross-source mirrors). see same_paper() docstring.
        dup = [u for u in unique if same_paper(p, u)]
        if dup:
            continue
        
        unique.append(p)
    
    return unique


def migrate_db_ids(db):
    """One-time migration: recompute all historical paper IDs with the new
    URL-key-first scheme so old entries dedup against future scans.
    Merges duplicate entries that collapse to the same new ID (keep the
    one with the highest relevance_score, most recent discovered_date)."""
    seen = {}
    for p in db["papers"]:
        p["id"] = paper_id(p.get("title", ""), url=p.get("url", ""),
                           authors=p.get("source", ""))
        seen.setdefault(p["id"], []).append(p)
    deduped = []
    merged = 0
    for group in seen.values():
        group.sort(key=lambda x: (x.get("relevance_score", 0),
                                  x.get("discovered_date", "")), reverse=True)
        deduped.append(group[0])
        merged += len(group) - 1
    if merged:
        print(f"   [id-migrate] merged {merged} duplicate historical entr{'y' if merged == 1 else 'ies'}")
    db["papers"] = deduped


def merge_title_duplicates(db):
    """2026-12-16 migration: merge DB entries that are the same paper under
    different URL keys (SSRN duplicate abstract IDs). Uses same_paper()
    evidence rule -- title match + snippet/byline evidence, so genuinely
    different papers sharing a title are NOT merged.

    2026-12-18: pairing is now global (not grouped by exact normalize_title
    equality) because truncated result titles (Fernández-Fuertes 5681210
    vs 5669212) land in different title groups and were never compared.

    Merge policy (same as 2026-11-24 id-migration): keep earliest
    discovered_date (preserves the original discovery/adjudication record),
    take max relevance_score, sticky already_cited, accumulate url_variants.
    """
    # earliest discovered_date first so 'keep' preserves the original
    # discovery/adjudication record
    ordered = sorted(db["papers"], key=lambda x: x.get("discovered_date", ""))
    keep, merged = [], 0
    for p in ordered:
        match = next((k for k in keep if same_paper(p, k)), None)
        if match is not None:
            merged += 1
            variant = p.get("url", "")
            if variant and variant != match.get("url", ""):
                variants = set(match.get("url_variants", []))
                variants.add(variant)
                match["url_variants"] = sorted(variants)
            match["relevance_score"] = max(match.get("relevance_score", 0),
                                           p.get("relevance_score", 0))
            if p.get("already_cited"):
                match["already_cited"] = True
        else:
            keep.append(p)
    if merged:
        print(f"   [title-migrate] merged {merged} same-paper entr{'y' if merged == 1 else 'ies'} under different URL keys")
    db["papers"] = keep


def is_already_cited(title, snippet=""):
    """Check if paper is already in our references.

    2026-12-10 fix: match title + snippet (was title-only, missed SSRN entries
    whose author names only appear in the 'by M Bauer · 2022' snippet line —
    led to Bauer-Swanson 2023 being reported as a new paper).

    2026-12-11 fix (sixth miss): refs now parsed structurally from the paper's
    actual bibliography (CITED_REFS) instead of the drifted hardcoded list,
    with accent folding on both sides. Matching rules, each with a ±2-year
    proximity guard when both years are known (suppresses same-team new-paper
    false negatives only inside a bounded window):
    (a) ALL (>=2) ref surnames present as whole words + year close;
    (b) author-line: first surname preceded by 'by' with 0-2 given-name/
        initial tokens in between + year close (catches 'by M Jarocinski ·
        2026' against Jarociński-Karadi 2025 despite ASCII/accent mismatch);
    (c) >=3 distinctive title tokens of the ref all present in the entry
        (catches exact-title matches even when no byline survives).
    Known limitation: a genuinely new paper by the same author within ±2
    years of a cited one is suppressed by rule (b); title overlap (rule c)
    or later re-appearance outside the window recovers it. Falls back to
    the folded LEGACY_REFERENCES list only when the tex parse failed.
    """
    text = _fold_accents(f"{title} {snippet}").lower()
    years_in_text = [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", text)]

    def year_close(ref_year):
        if ref_year is None or not years_in_text:
            return True  # no metadata to discriminate — don't over-block
        return any(abs(y - ref_year) <= 2 for y in years_in_text)

    if CITED_REFS:
        for ref in CITED_REFS:
            surnames = ref["surnames"]
            # (a) all surnames as whole words
            if len(surnames) >= 2 and year_close(ref["year"]) and all(
                    re.search(rf"\b{re.escape(s)}\b", text)
                    for s in surnames):
                return True
            # (b) author-line on first surname
            if surnames and year_close(ref["year"]) and re.search(
                    rf"by\s+(?:[a-z.]+\s+){{0,2}}{re.escape(surnames[0])}\b",
                    text):
                return True
            # (c) distinctive title tokens
            dt = ref["distinctive_tokens"]
            if len(dt) >= 3 and all(t in text for t in dt):
                return True
        return False

    # Fallback: legacy string refs (tex unavailable) — folded, with the
    # all-generic guard so 'Federal Reserve Board' style refs never FP.
    for ref in _LEGACY_FOLDED:
        parts = [p for p in ref.split()
                 if len(p) > 3 and not p.isdigit()
                 and p not in _GENERIC_SURNAMES]
        if not parts or all(p in _GENERIC_SURNAMES for p in parts):
            continue
        if len(parts) > 1 and all(p in text for p in parts):
            return True
        if re.search(rf"by\s+(?:[a-z.]+\s+){{0,2}}{re.escape(parts[0])}\b",
                     text):
            return True
    return False


def run_scan():
    """Run a full literature radar scan."""
    print("=" * 70)
    print("LITERATURE RADAR — Monetary Policy Lab")
    print(f"Scan started: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 70)
    
    db = load_db()
    migrate_db_ids(db)  # 2026-11-13: unify historical IDs to URL-key scheme
    merge_title_duplicates(db)  # 2026-12-16: merge same-paper entries under different URL keys
    existing_ids = {p["id"] for p in db["papers"]}
    # 2026-12-16: title index for same-paper detection against the DB
    # (SSRN duplicate abstract IDs & cross-source mirrors bypass URL keys)
    db_by_title = {}
    for p in db["papers"]:
        db_by_title.setdefault(normalize_title(p.get("title", "")), []).append(p)
    
    # Search all sources
    print("\n📡 Searching SSRN...")
    ssrn_papers = search_ssrn()
    print(f"   Found {len(ssrn_papers)} results")
    
    print("📡 Searching arXiv...")
    arxiv_papers = search_arxiv()
    print(f"   Found {len(arxiv_papers)} results")
    
    print("📡 Searching central banks (BIS/IMF/Fed)...")
    cb_papers = search_central_banks()
    print(f"   Found {len(cb_papers)} results")
    
    print("📡 Searching journals...")
    journal_papers = search_journals()
    print(f"   Found {len(journal_papers)} results")
    
    # Combine and deduplicate
    all_papers = ssrn_papers + arxiv_papers + cb_papers + journal_papers
    all_papers = deduplicate(all_papers)
    print(f"\n📊 After dedup: {len(all_papers)} unique papers")
    
    # Score and classify
    new_papers = []
    for p in all_papers:
        if p["id"] in existing_ids:
            continue
        
        # Same-paper check against DB (2026-12-16): URL keys missed SSRN
        # duplicate abstract IDs; same_paper() requires title + snippet/
        # byline evidence so different papers sharing a title still pass.
        # 2026-12-18: exact-title group lookup misses truncated result
        # titles (Fernández-Fuertes 5681210 lost 'MODELS' vs DB 5669212),
        # so fall back to a full-DB same_paper scan (~190 entries, µs each).
        db_matches = [d for d in db_by_title.get(normalize_title(p.get("title", "")), [])
                      if same_paper(p, d)]
        if not db_matches:
            db_matches = [d for d in db["papers"] if same_paper(p, d)][:1]
        if db_matches:
            existing = db_matches[0]
            variant = p.get("url", "")
            if variant and variant != existing.get("url", ""):
                variants = set(existing.get("url_variants", []))
                variants.add(variant)
                existing["url_variants"] = sorted(variants)
            continue
        
        # Score relevance
        relevance_score, impact_type, matched_kw = score_relevance(
            p.get("title", ""), p.get("snippet", ""), p.get("source_type", "")
        )
        p["relevance_score"] = relevance_score
        p["matched_keywords"] = matched_kw
        
        # Classify impact (use impact_type from score_relevance as primary)
        _, impact_desc = classify_impact(p, p["relevance_score"])
        p["impact_type"] = impact_type
        p["impact_description"] = impact_desc
        
        # Check if already cited
        p["already_cited"] = is_already_cited(p.get("title", ""), p.get("snippet", ""))
        
        # Add metadata
        p["discovered_date"] = datetime.now().strftime("%Y-%m-%d")
        p["scan_id"] = datetime.now().strftime("%Y%m%d_%H%M")
        
        new_papers.append(p)
    
    # Sort by relevance
    new_papers.sort(key=lambda x: x["relevance_score"], reverse=True)
    
    # Add to database
    db["papers"].extend(new_papers)
    db["last_scan"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    db["scan_history"].append({
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "new_papers": len(new_papers),
        "high_relevance": len([p for p in new_papers if p["relevance_score"] >= 0.5]),
        "medium_relevance": len([p for p in new_papers if 0.3 <= p["relevance_score"] < 0.5]),
        "low_relevance": len([p for p in new_papers if p["relevance_score"] < 0.3]),
    })
    
    # Keep only last 500 papers
    if len(db["papers"]) > 500:
        db["papers"] = sorted(db["papers"], key=lambda x: x["relevance_score"], reverse=True)[:500]
    
    save_db(db)
    
    # Generate digest
    generate_digest(new_papers)
    
    # Print summary
    print(f"\n{'=' * 70}")
    print(f"SCAN COMPLETE")
    print(f"{'=' * 70}")
    print(f"New papers found: {len(new_papers)}")
    
    high = [p for p in new_papers if p["relevance_score"] >= 0.5]
    medium = [p for p in new_papers if 0.3 <= p["relevance_score"] < 0.5]
    
    if high:
        print(f"\n🔴 HIGH RELEVANCE ({len(high)}):")
        for p in high[:10]:
            print(f"   [{p['relevance_score']:.2f}] {p['impact_type']}")
            print(f"   {p['title'][:80]}")
            print(f"   {p['impact_description']}")
            print(f"   {p['url'][:80]}")
            print()
    
    if medium:
        print(f"\n🟡 MEDIUM RELEVANCE ({len(medium)}):")
        for p in medium[:5]:
            print(f"   [{p['relevance_score']:.2f}] {p['title'][:80]}")
            print()
    
    # Alert-worthy papers
    alerts = [p for p in new_papers if p["impact_type"] in 
              ("paradigm_threat", "methodological_challenge", "measurement_improvement")]
    if alerts:
        print(f"\n⚠️  ALERTS ({len(alerts)}):")
        for p in alerts:
            print(f"   {p['impact_type'].upper()}: {p['impact_description']}")
    
    return db


def generate_digest(new_papers):
    """Generate a markdown digest of new papers."""
    DIGEST_DIR.mkdir(parents=True, exist_ok=True)
    
    date_str = datetime.now().strftime("%Y-%m-%d")
    digest_path = DIGEST_DIR / f"digest_{date_str}.md"
    
    lines = [
        f"# Literature Radar Digest — {date_str}",
        "",
        f"New papers found: {len(new_papers)}",
        "",
    ]
    
    # Group by impact type
    impact_groups = {}
    for p in new_papers:
        it = p.get("impact_type", "tangential")
        if it not in impact_groups:
            impact_groups[it] = []
        impact_groups[it].append(p)
    
    # Priority order
    priority = [
        ("paradigm_threat", "🔴 Paradigm Threats"),
        ("methodological_challenge", "🟠 Methodological Challenges"),
        ("measurement_improvement", "🔵 Measurement Improvements"),
        ("upgrade_path", "🟢 Upgrade Paths"),
        ("methodological_improvement", "🟣 Methodological Improvements"),
        ("h4_context", "⚪ H4 Context"),
        ("extension_opportunity", "🔶 Extension Opportunities"),
        ("technology_update", "💻 Technology Updates"),
        ("relevant", "📄 Relevant"),
        ("tangential", "📎 Tangential"),
    ]
    
    for impact_key, label in priority:
        papers = impact_groups.get(impact_key, [])
        if not papers:
            continue
        lines.append(f"## {label} ({len(papers)})")
        lines.append("")
        for p in sorted(papers, key=lambda x: x["relevance_score"], reverse=True):
            cited = " [ALREADY CITED]" if p.get("already_cited") else ""
            lines.append(f"### {p['title']}{cited}")
            lines.append(f"- **Relevance**: {p['relevance_score']:.2f}")
            lines.append(f"- **Source**: {p['source']}")
            lines.append(f"- **Impact**: {p['impact_description']}")
            lines.append(f"- **URL**: {p['url']}")
            if p.get("snippet"):
                lines.append(f"- **Abstract**: {p['snippet'][:300]}...")
            lines.append("")
    
    with open(digest_path, 'w') as f:
        f.write("\n".join(lines))
    
    print(f"  Digest saved: {digest_path}")


def get_stats():
    """Get literature radar statistics."""
    db = load_db()
    papers = db.get("papers", [])
    
    stats = {
        "total_papers": len(papers),
        "last_scan": db.get("last_scan"),
        "high_relevance": len([p for p in papers if p.get("relevance_score", 0) >= 0.5]),
        "medium_relevance": len([p for p in papers if 0.3 <= p.get("relevance_score", 0) < 0.5]),
        "by_impact_type": {},
        "by_source": {},
    }
    
    for p in papers:
        it = p.get("impact_type", "unknown")
        stats["by_impact_type"][it] = stats["by_impact_type"].get(it, 0) + 1
        src = p.get("source", "unknown")
        stats["by_source"][src] = stats["by_source"].get(src, 0) + 1
    
    return stats


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "stats":
        stats = get_stats()
        print(json.dumps(stats, indent=2))
    else:
        run_scan()
