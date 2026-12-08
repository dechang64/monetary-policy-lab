# Replication Package — *What the Fed Reveals and Where Investors Put Their Money*

Format follows the Hong–Pan–Tian (2026, *JFE* 185:104378) Mendeley replication-package convention: a README mapping every table and figure to code and data, a data-availability statement, and archived result snapshots.

## 1. Data availability

| Dataset | Source | Snapshot | Access |
|---|---|---|---|
| Mutual-fund share-class monthly flows, TNA, fees, investor type | WRDS CRSP Survivorship-Free Mutual Fund DB (share-class level) | pulled 2026-12-07 (`wrds_pull_step3_tiers.py` v7, server-side aggregation `flow_server_agg.py`) | WRDS subscription; SQL archived in `direction2/` |
| High-frequency FOMC surprises (MP_pm, CBI_pm, pc1, window S&P) | github.com/marekjarocinski/jkshocks_update_fed (MP_pm / CBI_pm columns) | fetched 2026-11-26, re-verified 2026-12-08 (series through 2026-09-16) | public |
| Sign-rule daily shocks, meeting metadata | built from FOMC statements + CRSP same-day returns (`results/fomc_dataset_2006_latest.csv`, 161 meetings 2006–2026) | 2026-12-08 | public build |
| Yield curve, Baa yield, CPI | FRED (DGS10, DGS3MO, BAA, CPIAUCSL) | cached `data/fred_cache/` | public |
| SPF median forecasts (UNEMP, CPI, RGDP) | Philadelphia Fed Survey of Professional Forecasters | `data/spf/*.xlsx` | public |
| LLM hawkishness scores | five-model cross-vendor scoring of 161 statements (archive `llm_audit_results.jsonl`) | 2026-10 | prompts and scores in repo |

Meetings with no same-day CRSP return (early sample, 8 meetings) are coded MP = CBI = NaN and drop from sign-rule regressions (documented NaN-sign bug fix, 2026-11-20).

## 2. Code → table/figure map

All results are JSON-generated; no table number in the paper is hand-typed.

| Paper object | Generator | Archived results |
|---|---|---|
| Table 1 (descriptives) | `gen_tables.py` | `results/fomc_dataset_2006_latest.csv` + `flows_by_class_month_v8.csv` |
| Table 2 (official flows headline: H2 gov-bond + H1 ladder, 3 windows) | `direction2/robustness_tests.py` (test2) | `direction2/flow_rerun_output_v8/robustness_tests/results.json` |
| Table 3 (first stage, §6.1) | inline diagnostics | `results/review1208/diag1_first_stage.json`, `diag1b_hf_window.json` |
| Table 4 (permutation / SE grid) | `direction2/robustness_tests.py` | same results.json |
| Table 5 (investor split) | test4 | same results.json + `results/wrds_test4_official_investor_split.json` |
| Table 6 (direction split doves/hawks) | batch3 | `direction2/flow_rerun_output_v8/batch3_results.json` |
| Table 7 (fund-level FE battery) | `fund_level_fe_wrds.py` (fixed month-join) | `results/fund_level_fe_results_postfix_202612.json` |
| Figure 1 (three-window path) | `gen_figures.py::fig1` | professor_revisions.json |
| Figure 2 (tone split) | `gen_figures.py::fig2` | tone_measures_current.json |
| Figure 3 (score compression) | `gen_figures.py::fig3` | same |
| Appendix tables | `gen_tables.py` | robustness JSONs |
| Graphical abstract | `gen_graphical_abstract.py` | regenerates from the same JSONs |

## 3. Reproduction sequence

```
# 1. meeting-level dataset (public inputs only)
python3 build_dataset_2026.py
# 2. official-shock robustness battery (7 tests)
python3 direction2/robustness_tests.py
# 3. professor-revision specs (clustered SEs, orth, tone split)
python3 direction2/professor_revisions.py
# 4. review-1208 diagnostics (first stage, same-minus-pre, ladder concentration)
python3 direction2/p0_orthogonalization.py && python3 direction2/p2_sign_rule_diagnosis.py \
  && python3 direction2/p3_five_se.py && python3 direction2/p4_predictive.py \
  && python3 direction2/p5_three_component.py
# 5. paper tables + figures + graphical abstract
cd paper/jf_draft && python3 gen_tables.py && python3 gen_figures.py \
  && python3 gen_graphical_abstract.py && tectonic main.tex
```

## 4. Known implementation issues (all fixed, documented)

1. NaN-sign bug in `load_fomc()` — fixed 2026-11-20 (91→83 MP meetings).
2. HC0-meat leverage bug in HC1 sandwich — fixed 2026-12-07 (verified against statsmodels).
3. Month-join bug in fund-level FE (pre-2006 months in JK file) — fixed 2026-12-08 (161 meeting-month filter).
4. Unit error in the MP-equivalence conversion ("one fifth") — corrected in text 2026-12-08.

## 5. Independent verification

- Headline +5.28 reproduces to +5.277 on the December 2026 CRSP re-pull (cross-pipeline reconciliation, archived SQL).
- Fund-level battery (`t9`) confirmed clean against the FOMC meeting table (no jm-bug contamination).
- A third-party independent replication (fresh WRDS pull by a non-author) is listed in the replication roadmap; the raw WRDS scripts are server-side and included for auditor execution.
