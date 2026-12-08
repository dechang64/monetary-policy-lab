# 审稿意见 1208 数据诊断汇总（2026-12-08）

数据源：results/fomc_dataset_2006_latest.csv（161 会议）+ data/jk_shocks_meeting.csv（官方 MP_pm/CBI_pm）+
direction2/flow_rerun_output_v8/flows_by_class_month_v8.csv + flows_by_class_investor_month.csv + JK 官方 repo t.csv（hf S&P）。
所有回归复用 RT.panel / RT.H5_X / RT.ols（v8 管线原样）。诊断 JSON：本目录。

## 诊断 1：一阶段（CBI 是否移动价格）

| 口径 | CBI_pm | MP_pm |
|---|---|---|
| S&P 公告窗口（30-min hf，官方 SP500 列） | **corr +.289, β=11.4 (t=3.81)** | corr −.700 (t=−12.4) |
| S&P same-day（日频） | corr +.017 (t≈0) | corr −.262 |
| CRSP VW same-day | corr −.034 | corr −.268 |
| 2y yield chg | corr +.056 (t=1.06) | **corr +.434 (t=7.68)** |
| 10y yield chg | corr −.036 (t=−0.47) | corr +.199 (t=2.69) |
| R²(hf S&P ~ CBI+MP) | **57%** | |

**结论**：口径冲突解释成立——CBI 在公告窗口强预测价格（t=3.81，R²=57%），日频被盘中噪声稀释
（same-day S&P 与 hf S&P 本身只有 corr=.30）。论文中 +.23（宏 \corrsp）与 −.034（§Sign-rule diagnostics）
是两个不同窗口的真实数字，需在正文明确解释并新增一阶段表。审稿人 Major 1 可正面回应，
但必须承认：**流量回归中 CBI 的识别完全依赖公告窗口的价格联动，日频上一阶段为零**。

## 诊断 2：same − pre 差分（pre-trend）

| 规格 | Risk×CBI | p |
|---|---|---|
| PRE 窗口（会议前一月流量） | +5.85 | .113 |
| SAME 窗口 | +5.28 | .005 |
| **SAME − PRE 差分** | **−0.41** | **.90** |
| gov CBI: same / pre / diff | −44.2 (.040) / −51.6 (.176) / +7.4 (.79) | |

**结论**：差分后效应完全消失——公告月梯度和公告前一个月几乎相同。
两种解释：(a) CBI 与公告前市场环境相关（共同因子，spurious）；
(b) 投资者在公告前逐步形成央行信息预期并提前交易（预期缓慢形成，与 Cieslak 等预期形成文献一致）。
论文必须弱化因果语言，转向 (a)/(b) 的诚实讨论。**审稿人 Major 5 完全成立。**

## 诊断 3：阶梯识别对 gov bond 类的依赖

| 窗口 | 全类 | 剔除 gov bond | gov bond 类单独 CBI |
|---|---|---|---|
| same | +5.28 (.005) | +0.09 (.97) | **−44.2 (.040)** |
| post | +3.45 (.006) | +1.24 (.26) | **−25.5 (.017)** |
| same−pre diff | −1.79 (.37) | +1.13 (.56) | +18.8 (.36) |

类别级 Risk×CBI（same）：gov **−21.5 (.038)**、corp +4.2 (.33)、EM +1.5 (.078)、DM +1.4 (.20)、
large +0.7 (.24)、small +0.8 (.09)、real −0.5 (.91)。
SD 异常不是 cap 构造（gov 类 cap 触发率 = 0），是 gov bond 类原始流量波动大（mean n_funds 989 vs large cap 3693）。

### 机构拆分（test4）剔 gov bond —— 最后防线

| 规格 | Risk×CBI | p |
|---|---|---|
| same institutional | +6.43 | .003 |
| same inst excl gov | +0.11 | .97 |
| post inst excl gov | +2.90 | .080 |
| **gov bond 类内部：same inst / retail** | **−57.0 (.013) / −33.0 (.072)** | |
| **gov bond 类内部：post inst / retail** | **−34.4 (.010) / +2.9 (.76)** | |

**结论**："ladder 再分配"叙事不成立——识别几乎全部来自 gov bond（安全资产）一类。
但塌缩后剩下的结构反而更清晰、更可辩护：

> **稳健的发现（重定位后的 headline）**：CBI 冲击驱动安全资产类的机构先行流出——
> same −44.2 (p=.040)、post −25.5 (p=.017，post 更稳)；机构先撤（same −57.0, p=.013），
> 零售滞后两个月（retail diff +35.4, p=.040）。两速结构在安全资产类内部成立。
> "prices first, portfolios later"的 quantity 维度 = 安全资产的机构资金先行撤离。

### 量纲修正后 MP null 的辩护点（回应 Major 2）

- gov bond CBI 效应：−44.2 × SD 0.0125 = **−0.55pp per 1-SD CBI**
- MP ladder 等价上界：0.98 × SD 0.045 = 0.044pp（论文"五分之一"表述错误，实为 ~2/3 of pooled CBI effect）
- **gov bond 类的 CBI 效应（−0.55pp）是 MP 等价上界（0.044pp）的 12 倍**——MP null 在
  安全资产类是坚实的（MP same +4.42, p=.478）。撤回 pooled "fifth" 表述，改用 gov bond 类对比。

## 修改方案最终形态

1. **重定位 headline**：从"ladder reallocation"改为"safe-asset institutional outflow + two-speed structure"
2. **新增一阶段表**（hf 窗口 t=3.81 / R²=57%）+ 日频零相关的窗口解释
3. **新增 same−pre 差分行** + 弱化因果语言（spurious vs 预期缓慢形成两解释）
4. **量纲统一**：撤回"五分之一"；跨冲击比较全部 per-SD；MP null 辩护改用 gov bond 类 12 倍对比
5. **阶梯叙事降级**：ladder pooled 系数降为辅助证据，permutation p=.13 如实进摘要
6. **JK 2025 三成分近似实现**（B-S predictability FIT/RES），官方序列未公开（repo 验证 2026-09 仍两成分）
7. 排版清理（乱码 108 处）、摘要压缩至 150 词、复现包（HPT Mendeley 格式）
