# -*- coding: utf-8 -*-
"""Aggregate existing CRSP holdings chunks -> fund-quarter exposure CSV.

Runs standalone on JupyterHub WITHOUT re-pulling any data. The kernel OOM
came from read_parquet loading ALL columns (security_name etc.) of a year
chunk with tens of millions of rows; this script reads ONLY the 4 columns
the aggregation needs (parquet column-store makes this ~70%+ lighter),
frees each chunk immediately, and writes per-chunk intermediate results so
an interrupted run resumes instead of restarting.

Usage (in the same directory as the chunks):
    %run aggregate_holdings_chunks.py
Inputs : crsp_holdings_chunks/h*.parquet  (produced by wrds_pull_crsp_holdings.py)
Outputs: crsp_holdings_fund_exposure.csv  (same schema as the main script)
         agg_progress.json                (resume marker)

Portnomap is pulled live from WRDS if reachable; if not, the CSV keeps
crsp_portno and skips the fundno step (re-link later without re-aggregating).
"""
import glob
import gc
import json
import os
import re
import sys

import numpy as np
import pandas as pd

CHUNK_DIR = "crsp_holdings_chunks"
OUT_CSV = "crsp_holdings_fund_exposure.csv"
PROGRESS = "agg_progress.json"
WRDS_SCHEMAS = ("crsp_q_mutualfunds", "crsp")

DATE_CANDS = ["report_dt", "eff_dt", "effective_date", "report_date", "hdate", "fdate", "date"]
VAL_CANDS = ["percent_tna", "hldval", "holding_value", "market_val", "market_value"]
PORT_CANDS = ["crsp_portno", "portno"]


def log(msg):
    print(f"[{pd.Timestamp.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def detect_cols(chunk_path):
    cols = list(pd.read_parquet(chunk_path).columns) if False else None
    # read only the schema: zero data rows
    import pyarrow.parquet as pq
    cols = pq.read_schema(chunk_path).names
    dc = next((c for c in DATE_CANDS if c in cols), None)
    vc = next((c for c in VAL_CANDS if c in cols), None)
    pc = next((c for c in PORT_CANDS if c in cols), None)
    if not (dc and vc and pc):
        sys.exit(f"  column detection failed on {chunk_path}: {cols}")
    return dc, vc, pc, ("cusip" in cols)


def classify_vectorized(cc):
    s = cc.astype(str).str.strip().str[:6]
    return pd.Series(np.select([s.str.startswith("912"), s.str.match(r"^31[0-9]")],
                               ["treasury", "agency_mbs"], default="corp"), index=cc.index)


def aggregate_one(cache, dc, vc, pc, has_cusip):
    """Read ONLY the needed columns; aggregate to portno x quarter x class."""
    need = [pc, dc, vc] + (["cusip"] if has_cusip else [])
    c = pd.read_parquet(cache, columns=need)
    if len(c) == 0:
        return None
    acat = classify_vectorized(c["cusip"]) if has_cusip else None
    c["q"] = pd.to_datetime(c[dc]).dt.to_period("Q")
    if acat is not None:
        c["acat"] = acat
    else:
        c["acat"] = "corp"  # no cusip column in this chunk: cannot classify
    c = c.dropna(subset=[vc])
    g = c.groupby([pc, "q", "acat"])[vc].sum().unstack(fill_value=0)
    g.columns = [f"v_{k}" for k in g.columns]
    g["v_total"] = g.sum(axis=1)
    g["n_holdings"] = c.groupby([pc, "q"]).size()
    del c
    gc.collect()
    return g.reset_index()


def load_progress():
    if os.path.exists(PROGRESS):
        return json.load(open(PROGRESS))
    return {"done": []}


def fetch_portnomap():
    try:
        import wrds
        db = wrds.Connection()
        for lib in WRDS_SCHEMAS:
            try:
                tables = set(t.lower() for t in db.list_tables(lib))
                if "portnomap" in tables:
                    import pyarrow.parquet as pq  # noqa
                    mp = db.raw_sql(f"SELECT * FROM {lib}.portnomap")
                    db.close()
                    return mp
            except Exception as e:
                log(f"  portnomap probe {lib}: {e}")
        try:
            db.close()
        except Exception:
            pass
    except Exception as e:
        log(f"  WRDS unreachable ({type(e).__name__}) -> portno-level output")
    return None


def main():
    chunks = sorted(glob.glob(f"{CHUNK_DIR}/h*.parquet"))
    if not chunks:
        sys.exit(f"no chunks in {CHUNK_DIR}/ -- run the pull from this directory")
    log(f"{len(chunks)} chunks found")

    dc, vc, pc, has_cusip = detect_cols(chunks[0])
    log(f"columns: date={dc} value={vc} portno={pc} cusip={'yes' if has_cusip else 'NO (all corp)'}")

    prog = load_progress()
    done_names = set(prog["done"])
    # per-chunk intermediates land in a sibling dir; resume skips completed ones
    mid_dir = CHUNK_DIR + "_agg"
    os.makedirs(mid_dir, exist_ok=True)

    for i, cache in enumerate(chunks, 1):
        name = os.path.basename(cache)
        out_mid = os.path.join(mid_dir, name.replace(".parquet", "_agg.parquet"))
        if name in done_names and os.path.exists(out_mid):
            log(f"[{i}/{len(chunks)}] {name}: already aggregated, skip")
            continue
        log(f"[{i}/{len(chunks)}] {name}: aggregating (4-col read) ...")
        g = aggregate_one(cache, dc, vc, pc, has_cusip)
        if g is None:
            log(f"[{i}/{len(chunks)}] {name}: EMPTY")
        else:
            g.to_parquet(out_mid)
            log(f"[{i}/{len(chunks)}] {name}: -> {len(g):,} portno-quarters")
        prog["done"].append(name)
        json.dump(prog, open(PROGRESS, "w"))
        gc.collect()

    # ── combine intermediates ──
    log("combining per-chunk aggregates ...")
    mids = sorted(glob.glob(f"{mid_dir}/*_agg.parquet"))
    frames = [pd.read_parquet(m) for m in mids]
    ex = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()
    # chunks are year-separated so a portno-quarter spans files only at
    # year boundaries; summing is the correct combiner in all cases
    ex = ex.groupby([pc, "q"]).sum(min_count=1).reset_index()
    vcols = [c for c in ex.columns if c.startswith("v_") and c != "v_total"]
    for v in vcols:
        ex[v.replace("v_", "pct_")] = 100.0 * ex[v] / ex["v_total"]
    ex = ex.drop(columns=vcols + ["v_total"])
    ex = ex.rename(columns={pc: "crsp_portno", "q": "quarter"})
    ex["quarter"] = ex["quarter"].astype(str)
    log(f"aggregated: {len(ex):,} portno-quarters, {ex['crsp_portno'].nunique():,} portfolios")

    # ── portno -> fundno ──
    mp = fetch_portnomap()
    if mp is not None:
        mport = next((c for c in ("crsp_portno", "portno") if c in mp.columns), None)
        mfund = next((c for c in ("crsp_fundno", "fundno") if c in mp.columns), None)
        mp = mp.rename(columns={mport: "crsp_portno", mfund: "crsp_fundno"})
        # .assign avoids the pandas-3.0 chained-assignment FutureWarning
        # (mp[cc] = pd.to_numeric(mp[cc], ...) reads-and-writes in two steps)
        mp = mp.assign(**{cc: pd.to_numeric(mp[cc], errors="coerce")
                          for cc in ("crsp_portno", "crsp_fundno")})
        mp = mp.dropna().drop_duplicates()
        ex["crsp_portno"] = pd.to_numeric(ex["crsp_portno"], errors="coerce")
        n0 = len(ex)
        ex = ex.merge(mp, on="crsp_portno", how="inner")
        log(f"portnomap applied: {len(ex):,}/{n0:,} linked")
        if ex.duplicated(["crsp_fundno", "quarter"]).any():
            ex = ex.groupby(["crsp_fundno", "quarter"], as_index=False)[
                [c for c in ex.columns if c.startswith("pct_")]].mean()
            log("multi-portfolio funds averaged within fund-quarter")
        ex = ex.drop(columns=["crsp_portno"])
    else:
        log("WRDS unreachable: CSV keeps crsp_portno (fund link can be added later)")

    ex.to_csv(OUT_CSV, index=False)
    log(f"SAVED {OUT_CSV}: {len(ex):,} rows")
    log("DONE -- download this CSV to the chat.")


main()
