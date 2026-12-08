"""P2 fix (reviewer Major #2): three diagnoses of the rho=.038 puzzle.
D1 window mismatch: cross-correlate sign-rule (same-day CRSP split) vs
   official JK MP_pm/CBI_pm; also build an official-series sign-split on
   the SAME day to test the window explanation directly.
D2 amplitude loss: std of sign-rule series vs official; correlation of the
   continuous target surprise with each.
D3 mapping check: in the JK system the target surprise decomposes into the
   two components, so corr(target_shock, mp_jk+cbi_jk) should be high.
Outputs: results/p2_sign_rule_diagnosis.json"""
import io, re, json
import numpy as np, pandas as pd

ROOT = "/home/z/my-project/monetary-policy-lab"
src = open(f"{ROOT}/direction2/run_flow_chapter_local.py", encoding="utf-8").read()
f = pd.read_csv(io.StringIO(re.search(r'FOMC_DATA = r"""(.*?)"""', src, re.S).group(1).strip()),
                parse_dates=["date"]).set_index("date")
f["crsp_vw"] = pd.to_numeric(f["crsp_vw"], errors="coerce")/100.0
jk = pd.read_csv(f"{ROOT}/data/jk_shocks_meeting.csv", parse_dates=["date"]).set_index("date")
f = f.join(jk, how="left")
f = f[f["cbi_jk"].notna()]
valid = f["crsp_vw"].notna()
ts = f["target_shock"]
f["sr_mp"] = np.where(valid & (np.sign(ts)!=np.sign(f["crsp_vw"])), ts, 0.0)
f["sr_cbi"] = np.where(valid & (np.sign(ts)==np.sign(f["crsp_vw"])), ts, 0.0)

def c(a, b):
    d = pd.concat([a, b], axis=1).dropna()
    if len(d) < 10: return None
    return float(np.corrcoef(d.iloc[:,0], d.iloc[:,1])[0,1])

out = {}
out["n_meetings"] = int(len(f))
# D1 correlations
out["D1"] = {
  "sr_cbi vs official_cbi": c(f["sr_cbi"], f["cbi_jk"]),
  "sr_mp vs official_mp": c(f["sr_mp"], f["mp_jk"]),
  "sr_cbi vs official_mp": c(f["sr_cbi"], f["mp_jk"]),
  "sr_mp vs official_cbi": c(f["sr_mp"], f["cbi_jk"]),
}
# D1b: official sign-split on the SAME day (window aligned): sign-rule applied
# to the official COMBINED shock (mp_jk+cbi_jk = implied target surprise)
comb = f["mp_jk"] + f["cbi_jk"]
v2 = f["crsp_vw"].notna()
f["sr2_mp"] = np.where(v2 & (np.sign(comb)!=np.sign(f["crsp_vw"])), comb, 0.0)
f["sr2_cbi"] = np.where(v2 & (np.sign(comb)==np.sign(f["crsp_vw"])), comb, 0.0)
out["D1b_window_aligned"] = {
  "official_signsplit_cbi vs official_cbi": c(f["sr2_cbi"], f["cbi_jk"]),
  "official_signsplit_mp vs official_mp": c(f["sr2_mp"], f["mp_jk"]),
  "corr(comb, target_shock)": c(comb, f["target_shock"]),
}
# D2 amplitude
out["D2_amplitude"] = {
  "std_sr_cbi": float(f["sr_cbi"].std()), "std_official_cbi": float(f["cbi_jk"].std()),
  "std_ratio": float(f["sr_cbi"].std()/f["cbi_jk"].std()),
  "std_sr_mp": float(f["sr_mp"].std()), "std_official_mp": float(f["mp_jk"].std()),
  "std_ratio_mp": float(f["sr_mp"].std()/f["mp_jk"].std()),
  "corr_continuous_target_vs_official_cbi": c(f["target_shock"], f["cbi_jk"]),
  "corr_continuous_target_vs_official_mp": c(f["target_shock"], f["mp_jk"]),
}
# D3: same-day return vs components (is CBI_pm still return-loaded?)
out["D3"] = {
  "corr_cbi_pm_vs_sameday_CRSP": c(f["cbi_jk"], f["crsp_vw"]),
  "corr_mp_pm_vs_sameday_CRSP": c(f["mp_jk"], f["crsp_vw"]),
  "corr_target_vs_sameday_CRSP": c(f["target_shock"], f["crsp_vw"]),
}
for k, v in out.items():
    if isinstance(v, dict):
        print(k); [print(f"  {a}: {b:.4f}" if isinstance(b,float) else f"  {a}: {b}") for a,b in v.items()]
json.dump(out, open(f"{ROOT}/results/p2_sign_rule_diagnosis.json","w"), indent=1)
print("written results/p2_sign_rule_diagnosis.json")
