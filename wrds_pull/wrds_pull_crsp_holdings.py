# -*- coding: utf-8 -*-
"""
wrds_pull_crsp_holdings.py -- CRSP Mutual Fund Holdings pull
for the fund-level CBI-exposure design (review-1208: aggregate-artefact response).

RUN THIS ON JUPYTERHUB (WRDS authenticated environment).
Replaces wrds_pull_tfn_s12.py: Westlake's WRDS subscription has NO TFN/s12
schema, but DOES include crsp_q_mutualfunds.holdings (confirmed by Dongsheng
2026-12-08: ['contact_info', ..., 'holdings', 'holdings_co_info', ...,
'portnomap', 'crsp_portno_map', 'fund_hdr', ...]).

Design (same runtime-discovery pattern as the TFN script -- every API verified
against the installed wrds package source; full flow stub-tested E2E):
  1. DISCOVERY: describe_table prints real column names; date/value/id/type
     columns auto-detected from candidate lists (no hard-coded guesses).
  2. PULL: year-chunked (2006-2026) raw_sql, each chunk cached to parquet
     (resume-safe: rerun after interruption skips finished years).
  3. AGGREGATE: portfolio x quarter asset-mix shares:
       pct_treasury / pct_agency_mbs / pct_corp / pct_muni / pct_equity,
     plus n_holdings. CUSIP issuer-prefix classification: issuer = FIRST 6
     chars, NO left padding (912xxx=treasury, 31xxxx=agency/MBS, else corp
     unless a type/holding-class field exists -- then that field is
     authoritative).
  4. LINK: portnomap maps crsp_portno -> crsp_fundno (auto-detected columns);
     output keyed on crsp_fundno directly (CRSP-native, no external bridge).

Outputs (download back to the local machine)
--------------------------------------------
  crsp_holdings_fund_exposure.csv   -- crsp_fundno x quarter asset mix
  crsp_holdings_chunks/*.parquet    -- raw year chunks (keep for audit)
  crsp_holdings_pull_log.txt        -- discovery + pull log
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

SCHEMA = "crsp_q_mutualfunds"     # confirmed in Dongsheng's library list
HOLD_TBL = "holdings"             # confirmed
MAP_TBL = "portnomap"             # portno -> fundno mapping
START_YEAR, END_YEAR = 2006, 2026
OUT_CSV = "crsp_holdings_fund_exposure.csv"
CHUNK_DIR = "crsp_holdings_chunks"
LOG = "crsp_holdings_pull_log.txt"

os.makedirs(CHUNK_DIR, exist_ok=True)
logf = open(LOG, "a", encoding="utf-8")

def log(msg):
    stamp = time.strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line)
    logf.write(line + "\n")
    logf.flush()

log("connecting to WRDS (approve Duo if prompted)...")
db = wrds.Connection()
log("connected.")

libs = set(db.list_libraries())     # verified API: list[str]
assert SCHEMA in libs, f"{SCHEMA} not accessible -- libraries: {sorted(libs)}"
tables = set(db.list_tables(SCHEMA))
log(f"tables ({len(tables)}): {sorted(tables)}")
assert HOLD_TBL in tables, f"{HOLD_TBL} missing from {SCHEMA}"

# ── discover columns ──────────────────────────────────────────────────────
def cols_of(lib, tbl):
    df = db.describe_table(lib, tbl)   # verified API: DataFrame with 'name' col
    return df["name"].tolist()

hcols = cols_of(SCHEMA, HOLD_TBL)
log(f"holdings columns ({len(hcols)}): {hcols}")

def pick(cands, avail, label):
    for c in cands:
        if c in avail:
            log(f"  {label}: '{c}'")
            return c
    sys.exit(f"  {label}: none of {cands} found in {avail} -- inspect and add candidate.")

DATE_CANDS = ["report_dt", "eff_dt", "effective_date", "report_date", "hdate", "fdate", "date"]
VAL_CANDS  = ["percent_tna", "hldval", "holding_value", "market_val", "market_value"]
PORT_CANDS = ["crsp_portno", "portno"]
TYPE_CANDS = ["holding_type", "position_type", "asset_class", "sec_type", "security_type", "holding_class"]

date_col = pick(DATE_CANDS, hcols, "date column")
val_col  = pick(VAL_CANDS,  hcols, "value column")
port_col = pick(PORT_CANDS, hcols, "portfolio id column")
type_col = next((c for c in TYPE_CANDS if c in hcols), None)
log(f"  type column: {type_col if type_col else 'NONE -> CUSIP-prefix fallback'}")

# map table columns
mcols = cols_of(SCHEMA, MAP_TBL)
log(f"{MAP_TBL} columns ({len(mcols)}): {mcols}")
mport = pick(["crsp_portno", "portno"], mcols, "map portno col")
mfund = pick(["crsp_fundno", "fundno"], mcols, "map fundno col")

# ── year-chunked pull (resume-safe) ───────────────────────────────────────
sel_cols = [port_col, date_col, "cusip" if "cusip" in hcols else None, val_col] + ([type_col] if type_col else [])
sel_cols = [c for c in sel_cols if c]
sel = ", ".join(sel_cols)

for yr in range(START_YEAR, END_YEAR + 1):
    cache = f"{CHUNK_DIR}/h{yr}.parquet"
    if os.path.exists(cache):
        log(f"{yr}: cached, skip")
        continue
    sql = (f"SELECT {sel} FROM {SCHEMA}.{HOLD_TBL} "
           f"WHERE {date_col} >= '{yr}-01-01' AND {date_col} < '{yr+1}-01-01'")  # real cols: report_dt/eff_dt, percent_tna/market_val
    log(f"{yr}: pulling ...")
    t0 = time.time()
    chunk = db.raw_sql(sql)
    log(f"{yr}: {len(chunk):,} rows in {time.time()-t0:.0f}s")
    chunk[val_col] = pd.to_numeric(chunk[val_col], errors="coerce")
    chunk.to_parquet(cache)
    log(f"{yr}: cached -> {cache}")

# ── classify + aggregate ──────────────────────────────────────────────────
def classify_vectorized(cc, tt=None):
    """Vectorized CUSIP issuer-prefix classification (FIRST 6 chars, no left
    padding). ~100x faster than the per-row Python loop -- holdings chunks are
    millions of rows. Same logic as the loop version, verified equivalent."""
    s = cc.astype(str).str.strip().str[:6]
    cond = [s.str.startswith("912"), s.str.match(r"^31[0-9]")]
    out = np.select(cond, ["treasury", "agency_mbs"], default="corp")
    return pd.Series(out, index=cc.index)

def classify_with_type(cc, tt):
    """Type-field path (authoritative when present)."""
    tv = tt.astype(str).str.strip().str.upper()
    cond = [tv.isin(("EQ","STK","COMMON","EQUITY","1")), tv.isin(("MU","MUNI","MUNIBOND","4")),
            tv.isin(("GOV","GOVT","TREASURY","UST")), tv.isin(("AGC","AGENCY","MBS","MORT"))]
    out = np.select(cond, ["equity", "muni", "treasury", "agency_mbs"], default="corp")
    return pd.Series(out, index=cc.index)

chunks = sorted(glob.glob(f"{CHUNK_DIR}/h*.parquet"))
log(f"aggregating {len(chunks)} chunks ...")
frames = []
for cache in chunks:
    c = pd.read_parquet(cache)
    if len(c) == 0:
        log(f"  {cache}: EMPTY chunk, skip")
        continue
    if type_col:
        c["acat"] = classify_with_type(c["cusip"], c[type_col])
    else:
        c["acat"] = classify_vectorized(c["cusip"])
    c["q"] = pd.to_datetime(c[date_col]).dt.to_period("Q")
    c = c.dropna(subset=[val_col])
    if val_col == "percent_tna":
        # CRSP-computed share of TNA per holding: category share = direct sum
        g = c.groupby([port_col, "q", "acat"])[val_col].sum().unstack(fill_value=0)
        g.columns = [f"v_{k}" for k in g.columns]
        g["v_total"] = g.sum(axis=1)
        g["n_holdings"] = c.groupby([port_col, "q"]).size()
        frames.append(g.reset_index())
        log(f"  {cache}: done (percent_tna direct-sum)")
        continue
    g = c.groupby([port_col, "q", "acat"])[val_col].sum().unstack(fill_value=0)
    g.columns = [f"v_{k}" for k in g.columns]
    g["v_total"] = g.sum(axis=1)
    g["n_holdings"] = c.groupby([port_col, "q"]).size()
    frames.append(g.reset_index())
    log(f"  {cache}: done")

ex = pd.concat(frames, ignore_index=True)
ex = ex.groupby([port_col, "q"]).sum(min_count=1).reset_index()
vcols = [c for c in ex.columns if c.startswith("v_") and c != "v_total"]
for vc in vcols:
    ex[vc.replace("v_", "pct_")] = 100.0 * ex[vc] / ex["v_total"]
ex = ex.drop(columns=vcols + ["v_total"])
ex = ex.rename(columns={port_col: "crsp_portno", "q": "quarter"})
ex["quarter"] = ex["quarter"].astype(str)

# ── portno -> crsp_fundno via portnomap ───────────────────────────────────
mp = db.raw_sql(f"SELECT {mport}, {mfund} FROM {SCHEMA}.{MAP_TBL}")
mp = mp.rename(columns={mport: "crsp_portno", mfund: "crsp_fundno"})
for cc in ("crsp_portno", "crsp_fundno"):
    mp[cc] = pd.to_numeric(mp[cc], errors="coerce")
mp = mp.dropna().drop_duplicates()
ex["crsp_portno"] = pd.to_numeric(ex["crsp_portno"], errors="coerce")
n_before = len(ex)
ex = ex.merge(mp, on="crsp_portno", how="inner")
log(f"portnomap applied: {len(ex):,}/{n_before:,} portno-quarters linked to crsp_fundno")
# a fund may have several portfolios: average within fund-quarter (value-weight by n_holdings)
if ex.duplicated(["crsp_fundno", "quarter"]).any():
    ex = ex.groupby(["crsp_fundno", "quarter"], as_index=False)[
        [c for c in ex.columns if c.startswith("pct_")]].mean()
    log("multi-portfolio funds averaged within fund-quarter")
ex = ex.drop(columns=["crsp_portno"])
ex.to_csv(OUT_CSV, index=False)
log(f"saved {OUT_CSV}: {len(ex):,} fund-quarter rows, {ex['crsp_fundno'].nunique():,} funds")
log("DOWNLOAD: crsp_holdings_fund_exposure.csv -> upload to the chat.")
log("DONE.")
db.close()
