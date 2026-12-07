import numpy as np, pandas as pd, os, json, subprocess, sys

d = '/tmp/mock_fls'
os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(0)
dates = pd.date_range('2020-01-31', periods=24, freq='ME')
foms = pd.date_range('2020-02-19', periods=12, freq='ME')

jk = pd.DataFrame({'date': foms, 'mp_jk': rng.normal(0, .05, 12), 'cbi_jk': rng.normal(0, .05, 12)})
jk.to_csv(f'{d}/jk_shocks_meeting.csv', index=False)
fomc = pd.DataFrame({'date': foms})
fomc.to_csv(f'{d}/fomc_dataset_2006_latest.csv', index=False)

rows = []
for cls in ['government_bonds', 'large_cap_equity', 'small_cap_equity']:
    for f in range(30):
        tna = rng.uniform(50, 500)
        for dt in dates:
            ret = rng.normal(0.004, 0.02)
            rows.append({'crsp_fundno': f"{cls[:2]}{f}", 'caldt': dt, 'mret': ret, 'mtna': tna * (1 + ret),
                         'mtna_lag': tna, 'begdt': dates[0], 'enddt': dates[-1], 'asset_class': cls})
fp = pd.DataFrame(rows)
# mock 直接提供 fund-level flow 列（模拟 load_fund_panel 的输出）
fp["fund_flow_pct"] = fp["mtna"] - fp["mtna_lag"] * (1 + fp["mret"].fillna(0))
fp["fund_flow_pct"] = fp["fund_flow_pct"] / fp["mtna_lag"]

src = open('/home/z/my-project/monetary-policy-lab/wrds_pull/fund_level_sensitivity.py').read()
src = src.replace("def load_fund_panel(arg):",
                  "def load_fund_panel(arg):\n    return pd.read_csv(f'{arg.local}/fund_panel_mock.csv', parse_dates=['caldt','begdt','enddt'])")
open('/tmp/fund_level_sensitivity_test.py', 'w').write(src)
fp.to_csv(f'{d}/fund_panel_mock.csv', index=False)

r = subprocess.run([sys.executable, '/tmp/fund_level_sensitivity_test.py', '--local', d],
                   capture_output=True, text=True)
print('RC:', r.returncode)
print(r.stdout[-1800:] if r.stdout else 'NO STDOUT')
if r.returncode != 0:
    print('STDERR:', r.stderr[-1500:])
