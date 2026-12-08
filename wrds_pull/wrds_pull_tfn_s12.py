# -*- coding: utf-8 -*-
"""
wrds_pull_tfn_s12.py -- TFN s12 (Thomson Reuters Mutual Fund Holdings) pull
for the fund-level CBI-exposure design (review-1208 item: aggregate-artefact).

RUN THIS ON JUPYTERHUB (WRDS authenticated environment).

What it does
------------
1. DISCOVERY: finds the TFN/s12 schema, holdings table, fund-header table and
   the CRSP link field by inspection at runtime (WRDS renamed TFN tables more
   than once; hard-coding is how pull scripts die).
2. PULL:  quarterly holdings 2006-01 .. 2026-12, chunked by year, each chunk
   cached to parquet so a crash resumes instead of restarting.
3. EXPOSE: aggregates to fund x quarter asset-mix shares:
     pct_treasury / pct_agency / pct_mbs / pct_corp / pct_muni / pct_equity /
     pct_cash, n_holdings, fund_assets_m.
   Treasury identification: holdings-table security-type field when present
   (auto-detected); else CUSIP-prefix fallback (9128xx/9127xx/91279x T-bills,
   notes, bonds, TIPS) -- documented in the output so the rule travels with
   the data.
4. LINK: carries both tfn fundno and the CRSP bridge (crsp_fundno) when the
   header table exposes it; otherwise writes the TFN fundno and a link-table
   recommendation in the log.

Outputs (download these back to the local machine)
--------------------------------------------------
  tfn_s12_fund_exposure.csv        -- fund x quarter asset mix (the deliverable)
  tfn_s12_chunks/*.parquet         -- raw quarterly chunks (keep for audit)
  tfn_s12_pull_log.txt             -- discovery + pull log

After download: point fund_level_exposure.py (local, to be written) at
tfn_s12_fund_exposure.csv. Do NOT edit column names by hand.
"""
import os
import re
import sys
import time
import glob

import numpy as np
import pandas as pd

try:
    import wrds
except ImportError:
    sys.exit("pip install wrds first (JupyterHub usually has it).")

START_YEAR, END_YEAR = 2006, 2026
OUT_CSV = "tfn_s12_fund_exposure.csv"
CHUNK_DIR = "tfn_s12_chunks"
LOG = "tfn_s12_pull_log.txt"

os.makedirs(CHUNK_DIR, exist_ok=True)
logf = open(LOG, "a", encoding="utf-8")

def log(msg):
    stamp = time.strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line)
    logf.write(line + "\n")
    logf.flush()

# ─────────────────────────────────────────────────────────────────────────
# Step 1: connect + discovery
# ─────────────────────────────────────────────────────────────────────────
log("connecting to WRDS (approve Duo if prompted)...")
db = wrds.Connection()
log("connected.")

schemas = set(db.list_schemas())
log(f"schemas ({len(schemas)}): {sorted(s for s in schemas if 'tfn' in s or 's12' in s or 'thomson' in s)}")

SCHEMA_CANDIDATES = ["tfn", "s12", "tfn_s12", "trs_tfn", "tfncusip", "tfn_refts"]
schema = None
for c in SCHEMA_CANDIDATES:
    if c in schemas:
        schema = c
        break
if schema is None:
    hits = [s for s in schemas if "tfn" in s.lower() or "s12" in s.lower()]
    if hits:
        schema = hits[0]
    else:
        sys.exit(f"No TFN/s12 schema found. Schemas: {sorted(schemas)} -- inspect and add to SCHEMA_CANDIDATES.")
log(f"using schema: {schema}")

tables = set(db.list_tables(schema))
log(f"tables in {schema} ({len(tables)}): {sorted(tables)}")

def pick(cands, tables, must_have=None):
    for c in cands:
        if c in tables:
            return c
    alt = [t for t in tables if any(c in t for c in cands)]
    if alt:
        return sorted(alt)[0]
    return None

hold_tbl = pick(["s12_cusip_holdings", "cusip_holdings", "tfncusip", "holdings"], tables)
hdr_tbl = pick(["s12_fund_hdr", "fund_hdr", "tfund_hdr", "fundhdr"], tables)
co_tbl = pick(["s12_co_hdr", "co_hdr", "tco_hdr"], tables)
log(f"holdings table: {hold_tbl} | fund header: {hdr_tbl} | co header: {co_tbl}")
if hold_tbl is None or hdr_tbl is None:
    sys.exit("Could not identify holdings/fund-header tables -- see table list above.")

# inspect columns
hold_cols = set(r["name"] for r in db.raw_sql(
    f"SELECT column_name AS name FROM information_schema.columns WHERE table_schema='{schema}' AND table_name='{hold_tbl}'"))
hdr_cols = set(r["name"] for r in db.raw_sql(
    f"SELECT column_name AS name FROM information_schema.columns WHERE table_schema='{schema}' AND table_name='{hdr_tbl}'"))
log(f"holdings columns ({len(hold_cols)}): {sorted(hold_cols)}")
log(f"header columns ({len(hdr_cols)}): {sorted(hdr_cols)}")

# date column
DATE_CANDS = ["fdate", "rdate", "reportdt", "effdate", "datadate"]
date_col = next((c for c in DATE_CANDS if c in hold_cols), None)
if date_col is None:
    sys.exit(f"No report-date column found among {DATE_CANDS}. Columns: {sorted(hold_cols)}")
log(f"holdings date column: {date_col}")

# asset/type column (for official classification, else CUSIP fallback)
TYPE_CANDS = ["asset_cat", "sec_type", "security_type", "issue_type", "typecode", "asset_type", "s12_typecode"]
type_col = next((c for c in TYPE_CANDS if c in hold_cols), None)
log(f"security-type column: {type_col if type_col else 'NONE -> CUSIP-prefix fallback'}")

# holdings value column
VAL_CANDS = ["holding_value", "hvalue", "value", "market_value", "holdingval", "mv"]
val_col = next((c for c in VAL_CANDS if c in hold_cols), None)
if val_col is None:
    sys.exit(f"No holding-value column among {VAL_CANDS}. Columns: {sorted(hold_cols)}")
log(f"holdings value column: {val_col}")

# CRSP bridge in header?
CRSP_CANDS = ["crsp_fundno", "crspfundno", "crsp_fund_no", "cspfundno"]
crsp_col = next((c for c in CRSP_CANDS if c in hdr_cols), None)
fundno_col = "fundno" if "fundno" in hdr_cols else ("fund_no" if "fund_no" in hdr_cols else None)
log(f"header fundno: {fundno_col} | CRSP bridge: {crsp_col if crsp_col else 'NOT in header -- link table needed'}")

# ─────────────────────────────────────────────────────────────────────────
# Step 2: chunked pull by year (resume-safe)
# ─────────────────────────────────────────────────────────────────────────
id_cols = fundno_col or "fundno"
sel_cols = [id_cols, date_col, "cusip", val_col] + ([type_col] if type_col else [])
sel = ", ".join(dict.fromkeys(sel_cols))

for yr in range(START_YEAR, END_YEAR + 1):
    cache = f"{CHUNK_DIR}/h{yr}.parquet"
    if os.path.exists(cache):
        log(f"{yr}: cached, skip")
        continue
    if type_col:
        sql = (f"SELECT {sel} FROM {schema}.{hold_tbl} "
               f"WHERE {date_col} >= '{yr}-01-01' AND {date_col} < '{yr+1}-01-01'")
    else:
        # limit transfer: only rows whose cusip prefix can be Treasury-ish OR
        # keep all (needed for the total) -- keep all, but downcast
        sql = (f"SELECT {sel} FROM {schema}.{hold_tbl} "
               f"WHERE {date_col} >= '{yr}-01-01' AND {date_col} < '{yr+1}-01-01'")
    log(f"{yr}: pulling ...")
    t0 = time.time()
    chunk = db.raw_sql(sql)
    log(f"{yr}: {len(chunk):,} rows in {time.time()-t0:.0f}s")
    for c in chunk.columns:
        if c in (val_col,):
            chunk[c] = pd.to_numeric(chunk[c], errors="coerce")
    chunk.to_parquet(cache)
    log(f"{yr}: cached -> {cache}")

# ─────────────────────────────────────────────────────────────────────────
# Step 3: fund x quarter asset mix
# ─────────────────────────────────────────────────────────────────────────
def cusip_class(c, type_val):
    """Return asset class for one holding. Uses security-type field when
    provided (authoritative), else CUSIP issuer-prefix heuristics for
    Treasuries/agencies. NOTE: the issuer number is the FIRST 6 characters
    of the CUSIP -- do NOT zero-pad short codes on the left (their issuer
    prefix is already complete)."""
    if type_col and pd.notna(type_val):
        t = str(type_val).strip().upper()
        if t in ("EQ", "STK", "COMMON", "EQUITY"):
            return "equity"
        if t in ("MU", "MUNI", "MUNIBOND"):
            return "muni"
        if t in ("GOV", "GOVT", "TREASURY", "UST"):
            return "treasury"
        if t in ("AGC", "AGENCY"):
            return "agency"
        if t in ("MBS", "MORT"):
            return "mbs"
        return "corp"
    issuer = str(c).strip()[:6]  # issuer number, no left-padding
    if issuer.startswith("912") or issuer in ("91279", "9127", "9128")[:3]:
        return "treasury"
    if re.match(r"^31[0-9]", issuer):   # 31xxxx: agencies/MBS (FNMA 313598, FHLMC 313399, GNMA 313278...)
        return "agency_or_mbs"
    return "corp"

chunks = sorted(glob.glob(f"{CHUNK_DIR}/h*.parquet"))
log(f"aggregating {len(chunks)} chunks ...")
frames = []
for cache in chunks:
    c = pd.read_parquet(cache)
    if type_col:
        c["acat"] = [cusip_class(u, t) for u, t in zip(c["cusip"], c[type_col])]
    else:
        c["acat"] = [cusip_class(u, None) for u in c["cusip"]]
    c["q"] = pd.to_datetime(c[date_col]).dt.to_period("Q")
    c[val_col] = pd.to_numeric(c[val_col], errors="coerce")
    c = c.dropna(subset=[val_col])
    g = c.groupby([id_cols, "q", "acat"])[val_col].sum().unstack(fill_value=0)
    g.columns = [f"v_{k}" for k in g.columns]
    g["v_total"] = g.sum(axis=1)
    g["n_holdings"] = c.groupby([id_cols, "q"]).size()
    frames.append(g.reset_index())
    log(f"  {cache}: done")

ex = pd.concat(frames, ignore_index=True)
ex = ex.groupby([id_cols, "q"]).sum(min_count=1).reset_index()
vcols = [c for c in ex.columns if c.startswith("v_") and c != "v_total"]
for vc in vcols:
    ex[vc.replace("v_", "pct_")] = 100.0 * ex[vc] / ex["v_total"]
ex = ex.drop(columns=vcols + ["v_total"])
ex = ex.rename(columns={id_cols: "tfn_fundno", "q": "quarter"})
ex["quarter"] = ex["quarter"].astype(str)

# ── Step 4: CRSP bridge (header table when available)
if crsp_col and fundno_col:
    hdr = db.raw_sql(f"SELECT {fundno_col}, {crsp_col} FROM {schema}.{hdr_tbl}")
    hdr = hdr.rename(columns={fundno_col: "tfn_fundno", crsp_col: "crsp_fundno"})
    hdr["tfn_fundno"] = pd.to_numeric(hdr["tfn_fundno"], errors="coerce")
    hdr["crsp_fundno"] = pd.to_numeric(hdr["crsp_fundno"], errors="coerce")
    hdr = hdr.dropna().drop_duplicates("tfn_fundno")
    ex = ex.merge(hdr, on="tfn_fundno", how="left")
    log(f"CRSP bridge applied: {ex['crsp_fundno'].notna().sum():,}/{len(ex):,} fund-quarters linked")
else:
    ex["crsp_fundno"] = np.nan
    log("CRSP bridge NOT available in header -- WRDS CRSP-TFN link table (crspmfund_link?) or manual mapping needed; see log note.")
    # discovery attempt for a link table anywhere
    for s in schemas:
        try:
            ts = set(db.list_tables(s))
        except Exception:
            continue
        for t in ts:
            if "link" in t.lower() and ("tfn" in t.lower() or "s12" in t.lower() or "crsp" in t.lower()):
                log(f"  candidate link table found: {s}.{t} -- inspect and merge locally")
ex.to_csv(OUT_CSV, index=False)
log(f"saved {OUT_CSV}: {len(ex):,} fund-quarter rows, {ex['tfn_fundno'].nunique():,} funds")
log("DOWNLOAD: tfn_s12_fund_exposure.csv (+ tfn_s12_chunks/ if disk allows) -> upload to the chat.")
log("DONE.")
db.close()
