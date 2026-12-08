
## 2026-12-08 jk 月匹配全面审计（reconciliation bug 的全管线排查）

排查对象：workspace 全部读 jk_shocks_meeting.csv 的管线（12 条）。判定标准：月匹配是否经 FOMC 会议表过滤（正确做法），还是直接 jk groupby/全量 join（bug：吸入样本期外月 + 样本期内非会议月）。

| 管线 | join 方式 | 判定 |
|---|---|---|
| RT.panel（v8 headline 类层） | fomc 表 join + dropna | ✓ 干净（+5.277 复现实证） |
| p0 orthogonalization (+5.66) | fomc join left + notna | ✓ 干净 |
| p2 sign_rule diagnosis | fomc join + notna | ✓ 干净 |
| p3 five_se | fomc join + notna | ✓ 干净 |
| p4 predictive | fomc join + notna | ✓ 干净 |
| professor_batch1 | fomc join | ✓ 干净 |
| referee_local_battery | fomc join | ✓ 干净 |
| gen_figures (Fig.2 等) | fomc_dataset merge inner | ✓ 干净 |
| fund_battery_wrds (t9 表) | fomc merge jk | ✓ 干净 |
| fund_level_sensitivity | fomc merge inner + dropna | ✓ 干净 |
| test4 retail/inst 拆分 | v8 SQL + panel(fomc) | ✓ 干净，无需重跑 |
| fund_level_fe_wrds | **jk groupby（无过滤）** | ✗ bug，已修（bd606277）+重跑定案 |

结论：bug 只有 fund_level_fe_wrds.py 一处； flows 章节所有其他数字的月匹配均正确。
正确月集合资产：results/reconciliation_v2/valid_meeting_months.csv（161 会议月，2006-01..2026-04）。
已知口径：FOMC_DATA 会议表只到 2026-04（2026-06 会议缺失），全部管线一致。
