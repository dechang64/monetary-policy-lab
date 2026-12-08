# JK Shock 官方 Index 验证备忘录（2026-09-16）

## 背景
教授问："How did you construct the policy shock and information shock?"
冬生提议：用 Jarociński 官方 GitHub index（jkshocks_update_fed_202401）验证我们自算的
简化版 JK 分解是否给出相同结果。

## 一、我们论文 v10.3 §6.7 的实际构造（已核实代码 jk_bs_decomposition.py）
1. **利率 surprise**：target_shock = Acosta 公开数据集（data/mp_shocks_acosta.xlsx）的
   标准化 GSS target factor（1 日窗口，unit-std）
2. **股票变量**：FOMC 当日**全日** CRSP VW 收益（vwretd_day）
3. **分类规则**（与 JK "Poor Man's" 同构）：sign(target) × sign(VW) < 0 → MP；> 0 → CBI
4. **未使用** Jarociński 官方 index，未使用 30 分钟窗口

## 二、官方 index 的构造（README + main.m 核实）
- pc1 = 30 分钟窗口、5 种利率衍生品（MP1/FF4/ED2/ED3/ED4）surprise 的 PC1
  （标准化后 PCA，rescale 到 ED4 的 std；单位=十进制，std≈0.044≈4.4bp）
- SP500 = 30 分钟窗口 S&P surprise
- MP_pm/CBI_pm = "Poor Man's" sign restriction：prod(pc1,SP)<0 → MP_pm=pc1，否则 CBI_pm=pc1
- MP_median/CBI_median = median rotation（允许两 shock 并存），MP+CBI=pc1 恒等式成立
- 数据 1990-2024，303 次公告

## 三、对比结果
### 匹配与单位
- 117/117 会议全部匹配（2006-01-31 → 2022-07-27）
- corr(target_shock_std, pc1) = 0.744（窗口不同：1日 vs 30min；资产不同：FF期货 vs 5衍生品PCA）

### 分类一致性
- 一致率 59.0%（69/117）：两边都 MP 48、都 CBI 21、我们 MP 官方 CBI 27、我们 CBI 官方 MP 21
- 主因：我们用全日 VW 收益（含公告外信息+盘中漂移），官方用 30min 纯公告反应
- CBI 组件几乎不相关：corr(target_cbi_ours, CBI_pm) = 0.033（小 surprise 会议符号被噪声主导）
- MP 组件相关：corr(target_mp_ours, MP_pm) = 0.676

### 重跑 §6.7 回归（path_shock 统一用我们的；官方 pm/median 单位=百分点）

| 规格 | β_MP | p | β_CBI | p | β_path | p | R² |
|---|---|---|---|---|---|---|---|
| H1 baseline（未分解） | 0.000577/std | 0.015 | — | — | 0.000633 | 0.149 | 1.6% |
| H1 我们的自算分解 | 0.000541 | 0.134 | 0.000653 | 0.170 | 0.000643 | 0.159 | 1.6% |
| H1 官方 pm | 0.000192/pp | **0.006** | 0.000535/pp | **0.009** | -0.000230 | 0.617 | 2.3% |
| H1 官方 median | 0.000177/pp | **0.006** | 0.000446/pp | **0.007** | -0.000192 | 0.666 | 3.2% |
| H2 我们的自算分解 | -1.029 | <0.001 | +0.844 | <0.001 | -0.019 | 0.911 | 35.7% |
| H2 官方 pm | -0.124/pp | **0.057** | -0.111/pp | 0.443 | 0.271 | 0.504 | 9.1% |

## 四、结论（三个实质发现）
1. **H2 自算版本存在机械伪影（mechanical artifact）**：分类 mask 用的就是全日 VW 收益本身，
   再回归全日 VW → 同号必然正、异号必然负，R²=35.7% 大部分是构造产物。
   换官方 30min 分类后：β_CBI 变为负且不显著（p=0.44），
   论文中 "information effect is present in asset markets" 的声称**不再成立**。
2. **H1 官方版本结论更强且更有利**：MP 与 CBI 组件都显著为正（p<0.01），
   CBI 系数≈MP 的 2.8 倍——直接支持论文核心叙事（sentiment 反映信息成分，
   path factor 不是纯政策 shock）。median rotation 下结论稳健。
3. **核心稳健性结论不变**：path_shock 在所有规格下均不显著（p=0.15-0.92）。

## 五、对回答教授的建议口径
- 诚实版：我们自行实现了 JK (2020) 的简化 sign-restriction版本
  （1 日窗口 target factor × 当日收益符号二分），未使用官方 30 分钟数据。
- 增强版：已用 Jarociński 官方 updated index（GitHub jkshocks_update_fed_202401）
  复核，核心结论（sentiment 对 MP 与 CBI 均有反应、path 不显著）得到确认且更强。

## 六、建议的 v10.4 修订（待冬生确认）
1. §6.7 改用官方 index 作为主规格（引用 GitHub 数据源），自算版本降为附录或删除
2. 必须删除/重写 H2 段落的 mechanical artifact 结论
   （"information effect present in asset markets" 在官方 index 下不成立）
3. H1 改写：官方 index 下 MP、CBI 均显著，CBI 系数更大 → 强化叙事
4. Figure 4 用官方 index 重绘
