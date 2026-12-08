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
OUT_CSV = "crsp_holdings_fund_exposure.csv.gz"  # gzip: the plain CSV died
# on JupyterHub's home quota (Errno 122); gz is ~10x smaller
PROGRESS = "agg_progress.json"
DATE_CANDS = ["report_dt", "eff_dt", "effective_date", "report_date", "hdate", "fdate", "date"]
VAL_CANDS = ["percent_tna", "hldval", "holding_value", "market_val", "market_value"]
PORT_CANDS = ["crsp_portno", "portno"]


def log(msg):
    print(f"[{pd.Timestamp.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def detect_cols(chunk_path):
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
    """Fetch the portno->fundno map. Verified structure (Dongsheng's probe,
    2026-12-08): crsp.crsp_portno_map has (crsp_fundno, crsp_portno, begdt,
    enddt) and is a DATE-INTERVAL many-to-many map -- one portfolio serves
    several share-class funds simultaneously (portno 1000001 -> fundnos
    4273/4274/4275 with identical intervals), and intervals change over
    time. A naive portno->fundno merge is therefore WRONG twice over; the
    link must match each portno-quarter to map rows whose interval contains
    the quarter-end date. crsp.portnomap (26 cols incl. fund_name,
    retail_fund, inst_fund) is the fallback with the same interval logic."""
    try:
        import wrds
        db = wrds.Connection()
    except Exception as e:
        log(f"  WRDS unreachable ({type(e).__name__}) -> portno-level output")
        return None
    try:
        for lib, tbl, cols in (("crsp", "crsp_portno_map",
                                "crsp_fundno, crsp_portno, begdt, enddt"),
                               ("crsp", "portnomap",
                                "crsp_fundno, crsp_portno, begdt, enddt")):
            try:
                probe = db.raw_sql(f"SELECT {cols} FROM {lib}.{tbl} LIMIT 3")
                missing = [c for c in ("crsp_fundno", "crsp_portno", "begdt", "enddt")
                           if c not in probe.columns]
                if missing:
                    log(f"  {lib}.{tbl}: missing {missing}, next candidate")
                    continue
                mp = db.raw_sql(f"SELECT {cols} FROM {lib}.{tbl}")
                log(f"  using {lib}.{tbl}: {len(mp):,} interval rows")
                db.close()
                return mp
            except Exception as e:
                log(f"  {lib}.{tbl} probe failed: {e}")
        log("  no map table with usable columns -- portno-level output")
        db.close()
    except Exception as e:
        log(f"  WRDS error ({type(e).__name__}) -> portno-level output")
        try:
            db.close()
        except Exception:
            pass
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

    # ── portno -> fundno via DATE-INTERVAL map (crsp_portno_map) ──────────
    # Verified structure: a portfolio serves several share-class funds over
    # dated intervals, so each portno-quarter links to every map row whose
    # [begdt, enddt] contains the quarter-END date. Class-level funds then
    # inherit their portfolio's exposure (same securities by construction).
    mp = fetch_portnomap()
    if mp is not None:
        for cc in ("crsp_portno", "crsp_fundno"):
            mp[cc] = pd.to_numeric(mp[cc], errors="coerce")
        for dc in ("begdt", "enddt"):
            mp[dc] = pd.to_datetime(mp[dc], errors="coerce")
        mp = mp.dropna().drop_duplicates()
        # quarter string '2011Q1' -> quarter-end timestamp for interval test
        ex["q_end"] = pd.PeriodIndex(ex["quarter"], freq="Q").end_time
        ex["crsp_portno"] = pd.to_numeric(ex["crsp_portno"], errors="coerce")
        n0 = len(ex)
        ex = ex.merge(mp, on="crsp_portno", how="inner")
        log(f"portno merge: {n0:,} portno-quarters expanded to {len(ex):,} rows "
            f"(each x map rows for that portno)")
        ex = ex[(ex["q_end"] >= ex["begdt"]) & (ex["q_end"] <= ex["enddt"])]
        log(f"date-interval filter: {len(ex):,} rows with q_end in [begdt, enddt]")
        # interval columns served their purpose; keep the CSV schema identical
        # on both paths (weighted and unweighted) -- audit fix: the merge
        # otherwise leaks begdt/enddt into the unweighted output
        ex = ex.drop(columns=["q_end", "begdt", "enddt"])
        if n0 > 0 and len(ex) == 0:
            # fuse: never write a silent 0-row CSV. Dump both sides' columns
            # and a sample so the mismatch is diagnosable from the log alone.
            log("FATAL: interval filter matched 0 rows. map sample:")
            log(mp.head(5).to_string())
            log("ex sample:")
            log(ex.head(5).to_string())
            sys.exit("interval link matched nothing -- fix the map table, chunks are safe")
        if len(ex) == 0:
            sys.exit("no aggregated rows at all -- check chunk contents")
        if ex.duplicated(["crsp_fundno", "quarter"]).any():
            # one fund with several portfolios: value-weight by n_holdings.
            # NaN guard: a NaN pct (chunk gap on a class column) would be
            # skipped in the weighted numerator while its weight stays in
            # the denominator -- biased average. Exclude such rows from the
            # weighted pool entirely and log how many were dropped.
            pct_cols = [c for c in ex.columns if c.startswith("pct_")]
            n_bad = int(ex[pct_cols].isna().any(axis=1).sum())
            if n_bad:
                log(f"weighted average: dropping {n_bad} rows with NaN pct "
                    "(incomplete chunk coverage for that portno-quarter)")
                ex = ex.dropna(subset=pct_cols)
            w = ex["n_holdings"].clip(lower=1)
            for c_ in pct_cols:
                ex[c_] = ex[c_] * w
            agg = ex.groupby(["crsp_fundno", "quarter"], as_index=False).agg(
                {**{c_: "sum" for c_ in pct_cols}, "n_holdings": "sum"})
            for c_ in [x for x in agg.columns if x.startswith("pct_")]:
                agg[c_] = agg[c_] / agg["n_holdings"]  # weighted average; pct cols still sum to 100 per fund-quarter
            ex = agg
            log("multi-portfolio funds: n_holdings-weighted average within fund-quarter")
        # crsp_portno is gone on the weighted path (groupby consumed it);
        # drop with errors="ignore" so both paths land on the same schema
        ex = ex.drop(columns=["crsp_portno"], errors="ignore")
    else:
        log("WRDS unreachable: CSV keeps crsp_portno (fund link can be added later)")

    # disk-space preflight: the quota death happened exactly here
    try:
        st = os.statvfs(".")
        free_mb = st.f_bavail * st.f_frsize / 1e6
        log(f"disk free: {free_mb:,.0f} MB")
        if free_mb < 200:
            log("cleaning per-chunk intermediates to free space "
                "(safe: they are only needed to resume)")
            for f_ in glob.glob(f"{mid_dir}/*_agg.parquet"):
                os.remove(f_)
            st = os.statvfs(".")
            free_mb = st.f_bavail * st.f_frsize / 1e6
            log(f"disk free after cleanup: {free_mb:,.0f} MB")
            if free_mb < 200:
                log("WARNING: still tight -- delete old pull caches if any "
                    "(e.g. tfn s12 chunks) or write output to /tmp")
    except OSError:
        pass

    ex.to_csv(OUT_CSV, index=False, compression="gzip")
    log(f"SAVED {OUT_CSV}: {len(ex):,} rows")
    log("DONE -- download this CSV to the chat.")


main()
