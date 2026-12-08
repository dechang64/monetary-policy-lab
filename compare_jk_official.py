#!/usr/bin/env python3
"""
对比官方 Jarocinski-Karadi shocks (GitHub jkshocks_update_fed_202401)
与论文 v10.3 自算简化版 JK 分解：
1. 样本匹配率
2. 分类一致性（我们的 sign mask vs 官方 MP_pm != 0）
3. 数值相关性（target_mp vs MP_pm, target_cbi vs CBI_pm）
4. 用官方 index 重跑 6.7 的 H1/H2 回归，对比结果
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import json

pd.set_option('display.width', 200)

# ── 加载我们数据 ──
ours = pd.read_csv('results/minutes_sentiment_corrected.csv')
ours['date'] = pd.to_datetime(ours['date']).dt.normalize()
ours['vw_ret_pct'] = ours['vwretd_day'] * 100

# 我们的自算分类（复现 jk_bs_decomposition.py 逻辑）
ours['target_sign'] = np.sign(ours['target_shock'])
ours['equity_sign'] = np.sign(ours['vw_ret_pct'])
ours['is_mp_ours'] = (ours['target_sign'] * ours['equity_sign'] < 0).astype(int)
ours['is_cbi_ours'] = (ours['target_sign'] * ours['equity_sign'] > 0).astype(int)
ours['target_mp_ours'] = ours['target_shock'] * ours['is_mp_ours']
ours['target_cbi_ours'] = ours['target_shock'] * ours['is_cbi_ours']

# ── 加载官方数据 ──
jk = pd.read_csv('data/jk_official/jkshocks_update_fed_202401-main/shocks_fed_jk_t.csv')
jk['date'] = pd.to_datetime(jk['start']).dt.normalize()
# 去重（同日两次公告极少见，保留第一次）
jk = jk.drop_duplicates(subset='date', keep='first')
print(f"Official JK shocks: {len(jk)} announcements, {jk['date'].min().date()} -> {jk['date'].max().date()}")

# ── 合并 ──
m = ours.merge(jk[['date', 'pc1', 'SP500', 'MP_pm', 'CBI_pm', 'MP_median', 'CBI_median']],
               on='date', how='left')
matched = m['pc1'].notna().sum()
print(f"Matched meetings: {matched}/{len(ours)} ({matched/len(ours)*100:.1f}%)")
unmatched = m.loc[m['pc1'].isna(), 'date'].dt.strftime('%Y-%m-%d').tolist()
if unmatched:
    print(f"Unmatched dates: {unmatched}")

# ── 单位对齐探测：target_shock vs pc1 ──
sub = m.dropna(subset=['target_shock', 'pc1'])
X = sm.add_constant(sub['pc1'])
r = sm.OLS(sub['target_shock'], X).fit()
print(f"\n[单位探测] target_shock ~ pc1: slope={r.params['pc1']:.4f}, corr={sub['target_shock'].corr(sub['pc1']):.4f}")
print(f"  -> target_shock ≈ pc1 * {r.params['pc1']:.3f}  (1bp官方 = {r.params['pc1']:.4f} 我们单位)")
# 1bp = 0.01个百分点 => 若 slope≈1, 我们也是bp; 若≈100, 我们是百分点
# 官方 pc1 单位是 ED4 价格单位(tick=bp) —— 由 mypc.m rescale 确认

# ── 1. 分类一致性 ──
print("\n" + "="*70)
print("1. 分类一致性 (我们: target x 全日VW sign | 官方: pc1 x 30min SP sign)")
print("="*70)
both = m.dropna(subset=['pc1'])
mp_ours = both['is_mp_ours'] == 1
mp_off = both['MP_pm'] != 0
tab = pd.crosstab(mp_ours, mp_off, rownames=['我们判MP'], colnames=['官方判MP'])
print(tab)
agree = (mp_ours == mp_off).mean()
print(f"一致率: {agree*100:.1f}%  ({(mp_ours == mp_off).sum()}/{len(both)})")
disagree = both.loc[mp_ours != mp_off, ['date', 'target_shock', 'vw_ret_pct', 'pc1', 'SP500']]
print(f"\n不一致会议 ({len(disagree)}):")
print(disagree.to_string(index=False))

# ── 2. 数值相关性 ──
print("\n" + "="*70)
print("2. 数值相关性")
print("="*70)
c1 = both['target_shock'].corr(both['pc1'])
c2 = both['target_mp_ours'].corr(both['MP_pm'])
c3 = both['target_cbi_ours'].corr(both['CBI_pm'])
print(f"corr(target_shock,   pc1)     = {c1:.4f}")
print(f"corr(target_mp_ours, MP_pm)   = {c2:.4f}")
print(f"corr(target_cbi_ours, CBI_pm) = {c3:.4f}")

# ── 3. 重跑 6.7 回归 ──
print("\n" + "="*70)
print("3. 重跑 6.7: H1 sentiment / H2 CRSP VW returns")
print("="*70)

def run_reg(df, xs, y_col, mult=1.0):
    d = df.dropna(subset=xs + [y_col]).copy()
    X = sm.add_constant(d[xs])
    y = d[y_col] * mult
    mod = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': 4})
    return mod, len(d)

res = {}
# H1 baseline
mod, n = run_reg(m, ['target_shock', 'path_shock'], 'sentiment')
res['h1_baseline'] = {'n': n, 'bT': mod.params['target_shock'], 'pT': mod.pvalues['target_shock'],
                      'bP': mod.params['path_shock'], 'pP': mod.pvalues['path_shock'], 'r2': mod.rsquared*100}
# H1 我们的分解
mod, n = run_reg(m, ['target_mp_ours', 'target_cbi_ours', 'path_shock'], 'sentiment')
res['h1_ours'] = {'n': n, 'bMP': mod.params['target_mp_ours'], 'pMP': mod.pvalues['target_mp_ours'],
                  'bCBI': mod.params['target_cbi_ours'], 'pCBI': mod.pvalues['target_cbi_ours'],
                  'bP': mod.params['path_shock'], 'pP': mod.pvalues['path_shock'], 'r2': mod.rsquared*100}
# H1 官方 pm 分解（注意单位换算：官方 pc1 是 bp（tick），除以100换成百分点与 target_shock 同量纲）
for scale_name, s in [('pm_bp', 1.0), ('pm_pct', 100.0)]:
    m[f'MP_pm_s'] = m['MP_pm'] * s
    m[f'CBI_pm_s'] = m['CBI_pm'] * s
mod, n = run_reg(m, ['MP_pm_s', 'CBI_pm_s', 'path_shock'], 'sentiment')
res['h1_official_pm'] = {'n': n, 'bMP': mod.params['MP_pm_s'], 'pMP': mod.pvalues['MP_pm_s'],
                         'bCBI': mod.params['CBI_pm_s'], 'pCBI': mod.pvalues['CBI_pm_s'],
                         'bP': mod.params['path_shock'], 'pP': mod.pvalues['path_shock'], 'r2': mod.rsquared*100}
# H1 官方 median 分解
m['MP_md_s'] = m['MP_median'] * 100.0
m['CBI_md_s'] = m['CBI_median'] * 100.0
mod, n = run_reg(m, ['MP_md_s', 'CBI_md_s', 'path_shock'], 'sentiment')
res['h1_official_median'] = {'n': n, 'bMP': mod.params['MP_md_s'], 'pMP': mod.pvalues['MP_md_s'],
                             'bCBI': mod.params['CBI_md_s'], 'pCBI': mod.pvalues['CBI_md_s'],
                             'bP': mod.params['path_shock'], 'pP': mod.pvalues['path_shock'], 'r2': mod.rsquared*100}
# H2: 官方 pm + 我们的 path -> CRSP VW
mod, n = run_reg(m, ['MP_pm_s', 'CBI_pm_s', 'path_shock'], 'vwretd_day', mult=100)
res['h2_official_pm'] = {'n': n, 'bMP': mod.params['MP_pm_s'], 'pMP': mod.pvalues['MP_pm_s'],
                         'bCBI': mod.params['CBI_pm_s'], 'pCBI': mod.pvalues['CBI_pm_s'],
                         'bP': mod.params['path_shock'], 'pP': mod.pvalues['path_shock'], 'r2': mod.rsquared*100}
# H2: 我们的分解（原论文结果）
mod, n = run_reg(m, ['target_mp_ours', 'target_cbi_ours', 'path_shock'], 'vwretd_day', mult=100)
res['h2_ours'] = {'n': n, 'bMP': mod.params['target_mp_ours'], 'pMP': mod.pvalues['target_mp_ours'],
                  'bCBI': mod.params['target_cbi_ours'], 'pCBI': mod.pvalues['target_cbi_ours'],
                  'bP': mod.params['path_shock'], 'pP': mod.pvalues['path_shock'], 'r2': mod.rsquared*100}

for k, v in res.items():
    print(f"\n[{k}] n={v['n']}")
    for kk, vv in v.items():
        if kk != 'n':
            print(f"  {kk} = {vv:.6f}" if abs(vv) < 1 else f"  {kk} = {vv:.4f}")

with open('results/jk_official_comparison.json', 'w') as f:
    json.dump({k: {kk: float(vv) for kk, vv in v.items()} for k, v in res.items()},
              f, indent=2, default=float)
print("\nSaved -> results/jk_official_comparison.json")
