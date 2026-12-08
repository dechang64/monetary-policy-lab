"""Fund-level regression: holdings-based treasury exposure x CBI shock -> fund flows.

Design (fixed on 2026-12-08, after the fund-layer re-run):
  flow_{f,m} = a_f + d_m + b * CBI_meetingmonth(m) * treShare_{f,q(m)-1} + e
  - exposure LAGGED one quarter (q-1) to avoid simultaneity
  - CBI = official Jarocinski sequence (the 12-08 decision: official is the
    main spec; sign-rule CBI is the second information component, corr=.038)
  - two-way FE (fund, month), double-clustered SE (fund, month)
  - flows from CRSP MF monthly TNA: flow_{f,m} = TNA_m*(1+r_m) - TNA_{m-1},
    scaled by TNA_{m-1}  (standard TNA-implied flow)
  - bond-fund subsample: treShare or agency share or (1 - corp) above cutoff
  - the fund layer was a true zero under the TFN s12 exposure (-0.203 p=.84);
    this script tests whether the holdings-based exposure says the same.
    A zero here STRENGTHENS the paper: identification lives at the
    share-class distribution layer (two-speed), not the fund layer.

Inputs (all in ~/wrds_out/):
  crsp_holdings_fund_exposure.csv.gz   -- from aggregate_holdings_chunks.py v6
  (monthly TNA/returns pulled live from WRDS if missing)

Output:
  fund_exposure_reg_results.json
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

# hub runs pandas 3.x: silence FutureWarning (CoW) noise -- it buried the
# real log output for Dongsheng. Substantive warnings stay visible.
warnings.filterwarnings("ignore", category=FutureWarning)

# Path resolution: JupyterHub's %run keeps the notebook's cwd (usually home),
# so relative names land wherever the notebook lives, not next to this file
# (Dongsheng hit exactly this: the v6 output gz ended up one level above
# ~/wrds_out). Search cwd, this script's dir, its parent, and home; write
# outputs next to the script and log absolute paths.
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()


def find_file(name):
    # ~/wrds_out added explicitly: the earlier pull scripts (step3_tiers,
    # p5_p19) write there, and Dongsheng may run this script from ~ itself
    # (his last run had the script in home, dump in ~/wrds_out)
    home = os.path.expanduser("~")
    for d in (os.getcwd(), HERE, os.path.dirname(HERE), home,
              os.path.join(home, "wrds_out"), os.path.join(HERE, "wrds_out"),
              os.path.join(os.path.dirname(HERE), "wrds_out")):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None


EXPOSURE_NAME = "crsp_holdings_fund_exposure.csv.gz"
FLOWS_CACHE_NAME = "crsp_mf_monthly_tna_ret.csv"
OUT = os.path.join(HERE, "fund_exposure_reg_results.json")
FLOWS_CACHE = os.path.join(HERE, FLOWS_CACHE_NAME)


def log(m):
    print(f"[{pd.Timestamp.now().strftime('%H:%M:%S')}] {m}", flush=True)


def fetch_monthly_tna_ret():
    """CRSP MF monthly TNA + returns per fundno. Cache-first: (a) this
    script's own cache, (b) the dump wrds_pull_step3_tiers.py already pulled
    (monthly_tna_ret_nav_dump.csv, verified table on the hub). Live query is
    last resort and uses the VERIFIED table name monthly_tna_ret_nav
    (columns caldt/mret/mtna) from wrds_pull_p5_p19.py -- the earlier draft's
    monthly_tna_ret/date were guesses and would have failed on the hub.
    Returns (df, None) on success or (None, diagnostic) on total failure."""
    tried = []
    for cand_name in (FLOWS_CACHE_NAME, "monthly_tna_ret_nav_dump.csv"):
        cached = find_file(cand_name)
        tried.append(cached or f"NOT FOUND: {cand_name}")
        if cached:
            log(f"using cached {cached}")
            df = read_csv_progress(cached)
            # column names differ between this script's cache and the step3
            # dump -- normalize to (crsp_fundno, date, mtna, mret)
            dcol = next((c for c in ("date", "caldt") if c in df.columns), None)
            if dcol is None:
                log(f"  {cached}: no date column ({list(df.columns)}) -- skipped")
                continue
            df = df.rename(columns={dcol: "date"})
            df["date"] = pd.to_datetime(df["date"])
            return df, None
    try:
        import wrds
        db = wrds.Connection()
    except Exception as e:
        return None, (f"WRDS unreachable ({type(e).__name__}: {e}); "
                      f"cache search results: {tried}")
    try:
        q = """
        SELECT crsp_fundno, caldt AS date, mtna, mret
        FROM crsp_q_mutualfunds.monthly_tna_ret_nav
        WHERE caldt >= '2006-01-01'
        """
        df = db.raw_sql(q)
        db.close()
        log(f"monthly_tna_ret_nav: {len(df):,} fund-months")
        df.to_csv(FLOWS_CACHE, index=False)
        return df, None
    except Exception as e:
        qerr = f"monthly_tna_ret_nav query failed: {e}"
        log(qerr)
        # fallback: report available tables so the fix is one edit away
        tbl_info = ""
        try:
            import wrds
            db = wrds.Connection()
            for lib in ("crsp_q_mutualfunds", "crsp"):
                try:
                    ts = [t for t in db.list_tables(lib) if "tna" in t.lower()
                          or "ret" in t.lower()]
                    tbl_info += f" | {lib} tna/ret tables: {ts}"
                except Exception:
                    pass
            db.close()
        except Exception:
            pass
        return None, (f"cache search: {tried}; {qerr}{tbl_info}")


def load_shocks():
    """Official Jarocinski CBI, meeting month indexed. Primary candidate is
    the project's own meeting-matched file (data/jk_shocks_meeting.csv,
    columns date/mp_jk/cbi_jk, 329 meetings 1990-2026, 161/161 match with
    our 2006-2026 sample -- pre-2006 meetings drop out automatically in the
    flows merge). Falls back to generic names."""
    names = ["jk_shocks_meeting.csv", "jk_shocks_official.csv",
             "jk_shocks.csv", "jarocinski_shocks.csv"]
    for name in names:
        p = find_file(name)
        if p:
            s = pd.read_csv(p)
            log(f"shocks: {p} ({len(s)} rows, cols {list(s.columns)})")
            return s
    log("no shocks CSV found -- searched: " + ", ".join(names)
        + " in cwd / script dir / parent / home / wrds_out")
    log("upload data/jk_shocks_meeting.csv (columns: date, mp_jk, cbi_jk) "
        "to the hub next to this script")
    return None


def read_csv_progress(path, usecols=None, chunk=2_000_000):
    """Chunked CSV read with a heartbeat line per chunk -- the silent phase
    Dongsheng hit: hub disks make multi-GB reads take minutes with zero
    output, which looks exactly like a hang."""
    import time
    t0 = time.time()
    parts, total = [], 0
    for i, chunk_df in enumerate(pd.read_csv(path, usecols=usecols,
                                             chunksize=chunk), start=1):
        parts.append(chunk_df)
        total += len(chunk_df)
        print(f"    ... reading {os.path.basename(path)}: {total:,} rows "
              f"({time.time()-t0:.0f}s)", flush=True)
    df = pd.concat(parts, ignore_index=True)
    del parts
    print(f"    done: {total:,} rows in {time.time()-t0:.0f}s", flush=True)
    return df


def main():
    ex_path = find_file(EXPOSURE_NAME)
    if ex_path is None:
        sys.exit(f"missing {EXPOSURE_NAME} -- searched cwd, {HERE}, its parent, "
                 f"and home; run aggregate_holdings_chunks.py v6 first")
    log(f"exposure file: {ex_path}")
    log("reading exposure gz (2.2M rows, ~1 min on hub disks)...")
    ex = read_csv_progress(ex_path)
    log(f"exposure: {len(ex):,} fund-quarters, {ex['crsp_fundno'].nunique():,} funds")
    # drop the 1,421 all-NaN rows found in the sanity check
    ex = ex.dropna(subset=["pct_treasury", "pct_agency_mbs", "pct_corp"])
    # bond-fund definition for the main sample: non-corp share >= 5%
    ex["noncorp"] = 100 - ex["pct_corp"]
    ex["is_bond_fund"] = (ex["noncorp"] >= 5).astype(int)
    ex["q"] = pd.PeriodIndex(ex["quarter"], freq="Q")
    ex["q_lag1"] = ex["q"] - 1
    # exposure used with a one-quarter lag. NOTE: renaming q_lag1->q would
    # collide with the existing q column (pandas keeps both) -- use q_match.
    lag = ex.rename(columns={"q_lag1": "q_match", "pct_treasury": "tre_lag1",
                             "pct_agency_mbs": "agency_lag1",
                             "is_bond_fund": "bond_flag_lag1"})[
        ["crsp_fundno", "q_match", "tre_lag1", "agency_lag1", "bond_flag_lag1"]]
    log(f"lagged exposure: {len(lag):,} rows")

    flows, diag = fetch_monthly_tna_ret()
    if flows is None:
        sys.exit(f"no flows data -- {diag}")
    log("processing flows (sort + shift + flow construction)...")
    flows = flows.sort_values(["crsp_fundno", "date"])
    flows["mtna"] = pd.to_numeric(flows["mtna"], errors="coerce")
    flows["mret"] = pd.to_numeric(flows["mret"], errors="coerce")
    flows = flows.dropna(subset=["mtna"])
    flows["tna_prior"] = flows.groupby("crsp_fundno")["mtna"].shift(1)
    flows["tna_grow"] = flows.groupby("crsp_fundno")["mtna"].shift(1)
    # flow = TNA_m - TNA_{m-1}*(1+r_m), normalized by TNA_{m-1}
    flows["flow"] = (flows["mtna"] - flows["tna_prior"] * (1 + flows["mret"])) / flows["tna_prior"]
    flows["q_month"] = pd.to_datetime(flows["date"]).dt.to_period("Q")
    flows = flows.dropna(subset=["flow"])
    flows = flows[flows["flow"].between(-5, 5)]  # trim TNA-implied artifacts
    log(f"flows: {len(flows):,} fund-months")

    shocks = load_shocks()
    if shocks is None:
        sys.exit("no shocks file")
    # normalize shock columns: date + CBI (project file uses cbi_jk)
    dcol = next(c for c in ("date", "month") if c in shocks.columns)
    vcol = next(c for c in ("cbi_jk", "cbi", "shock", "mp", "mp_shock")
                if c in shocks.columns)
    shocks = shocks[[dcol, vcol]].rename(columns={dcol: "date", vcol: "cbi"})
    shocks["date"] = pd.to_datetime(shocks["date"])
    shocks["m"] = shocks["date"].dt.to_period("M")
    # collapse same-month meetings: flows are monthly, so two announcements
    # in one month (e.g. 2020-03 emergency + scheduled) cannot each get the
    # same flow row. The main script (fund_level_fe_wrds.py) uses
    # groupby("month").first() -- keep the IDENTICAL convention or the two
    # pipelines are not comparable.
    shocks = shocks.groupby("m", as_index=False).first()[["m", "cbi"]].dropna()
    log(f"shocks: {len(shocks)} meeting months after same-month collapse "
        f"({shocks['m'].min()} -> {shocks['m'].max()})")

    flows["m"] = pd.to_datetime(flows["date"]).dt.to_period("M")
    # only meeting months carry CBI; all other months are excluded from the
    # event regression (that is the event-study convention of the paper)
    fm = flows.merge(shocks, on="m", how="inner")
    log(f"flows x meeting months: {len(fm):,} fund-months "
        f"({fm['m'].nunique()} meetings)")
    fm["q_match"] = fm["q_month"]
    fm = fm.merge(lag, on=["crsp_fundno", "q_match"], how="inner")
    log(f"panel with lagged exposure: {len(fm):,} rows")
    fm["trex_cbi"] = fm["tre_lag1"] * fm["cbi"]

    # subsample: bond funds only
    fb = fm[fm["bond_flag_lag1"] == 1]
    log(f"bond-fund panel: {len(fb):,} rows, {fb['crsp_fundno'].nunique():,} funds")

    def fe_reg(df, ycol="flow", xcols=("trex_cbi",)):
        """fund + month FE (iterative two-way demeaning) + OLS + two-way
        cluster SE. PURE-NUMPY KERNEL: the first version built a pandas
        DataFrame per demeaning iteration and scanned the full array once
        per cluster key in meat() -- on the 2M+ real panel that meant ~1e10
        ops and a pandas-3.x FutureWarning storm that buried the log. This
        version uses factorize + bincount group aggregation (no pandas
        objects in the loop, O(n) per iteration, silent)."""
        d = df[["crsp_fundno", "m", ycol] + list(xcols)].dropna().copy()
        fc = d["crsp_fundno"].value_counts()
        mc = d["m"].value_counts()
        keep = d["crsp_fundno"].map(fc).ge(3) & d["m"].map(mc).ge(3)
        d = d[keep]
        if len(d) < 100:
            return dict(b=None, note="panel too small", n=int(len(d)))
        yv = d[ycol].astype(float).values
        Xv = d[list(xcols)].astype(float).values
        fcode, _ = pd.factorize(d["crsp_fundno"].values)
        mcode, _ = pd.factorize(d["m"].values)
        nf = int(fcode.max()) + 1
        nm = int(mcode.max()) + 1

        def demean_twoway(v):
            out = v.copy()
            fsum = np.bincount(fcode, minlength=nf)
            msum = np.bincount(mcode, minlength=nm)
            for _ in range(200):
                prev = out.copy()
                out -= (np.bincount(fcode, weights=out, minlength=nf) / fsum)[fcode]
                out -= (np.bincount(mcode, weights=out, minlength=nm) / msum)[mcode]
                if np.max(np.abs(out - prev)) < 1e-10:
                    break
            return out

        yd = demean_twoway(yv)
        Xd = np.column_stack([demean_twoway(Xv[:, j]) for j in range(Xv.shape[1])])
        k = Xd.shape[1]
        XtX_inv = np.linalg.pinv(Xd.T @ Xd)
        b = XtX_inv @ (Xd.T @ yd)
        resid = yd - Xd @ b
        n_funds, n_months = nf, nm
        dof = len(d) - k - n_funds - n_months + 1

        # cluster meat via bincount: score_c = sum over cluster c of x~*u~
        # (k=1 by construction in this script; kept general below)
        def meat_fast(codes, nc):
            M = np.zeros((k, k))
            if k == 1:
                s = np.bincount(codes, weights=Xd[:, 0] * resid, minlength=nc)
                M[0, 0] = float(s @ s)
            else:
                S = np.zeros((nc, k))
                for j in range(k):
                    S[:, j] = np.bincount(codes, weights=Xd[:, j] * resid,
                                          minlength=nc)
                M = S.T @ S
            return M

        # Two-way CGM sum V = V_f + V_m - V_fm is numerically ill-conditioned
        # when one dimension has few clusters (V_fm, one obs per fund-month,
        # nearly cancels V_f + V_m) -- Cameron & Miller's known weakness.
        # Report fund-cluster SE always; two-way only when it stays positive
        # and within 5x of the fund-cluster value (else flag the fallback).
        scale = (len(d) - 1) / dof
        # sandwich: Var = (X'X)^-1 * meat * (X'X)^-1 -- audit fix: the first
        # version squared-rooted the bare meat and was off by (X'X) ~ 1700x
        meat_f = meat_fast(fcode, nf) * scale
        Vf = XtX_inv @ meat_f @ XtX_inv
        se_fund = float(np.sqrt(np.diag(Vf))[0])
        # fund x month interaction: each pair is its own cluster here (flows
        # have one row per fund-month), so V_fm = sum of squared per-obs
        # scores -- no string keys, no per-cluster scan
        Vfm = (Xd[:, 0] * resid) @ (Xd[:, 0] * resid) if k == 1 else float(
            np.sum((Xd * resid[:, None]) ** 2))
        meat_tw = (meat_fast(fcode, nf) + meat_fast(mcode, nm) - Vfm) * scale
        V = XtX_inv @ meat_tw @ XtX_inv
        se2 = float(np.sqrt(np.diag(V))[0]) if np.diag(V)[0] > 0 else None
        if se2 is not None and not (0.2 * se_fund <= se2 <= 5 * se_fund):
            se2 = None  # ill-conditioned sum -> do not report garbage
        se = se2 if se2 is not None else se_fund
        r2 = 1 - (resid @ resid) / ((yd - yd.mean()) @ (yd - yd.mean()))
        return dict(b=float(b[0]), se=float(se), t=float(b[0] / se),
                    se_fund_cluster=se_fund,
                    se_two_way=se2,
                    cluster_note=("two-way" if se2 is not None
                                  else "fund-cluster only (two-way sum ill-conditioned)"),
                    n=int(len(d)), r2=float(r2),
                    n_funds=int(n_funds), n_meetings=int(n_months))

    res = {}
    res["bond_funds_main"] = fe_reg(fb)
    res["all_funds"] = fe_reg(fm)
    # agency exposure as secondary spec
    fb2 = fb.copy()
    fb2["trex_cbi"] = fb2["agency_lag1"] * fb2["cbi"]
    res["bond_funds_agency"] = fe_reg(fb2, xcols=("trex_cbi",))
    log(json.dumps(res, indent=2))
    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    log(f"SAVED {OUT} (absolute path)")


if __name__ == "__main__":
    main()
