# #5 Class×Retail-Tier Flows × CBI/MP 交互回归（2026-12-07）

## 数据
- `flows_by_class_tier_month.csv`：3430 = 2 tiers × 7 classes × 245 months（2006-02~2025-12），CRSP MF + style 标签 + 12b-1/front-load 分层
- 冲击：官方 Jarociński 月度序列（jkshocks_update_fed_202401，CBI_pm/MP_pm），merge 后 2006-02~2024-01，N=3024，CBI 非零月 658
- SE：month-clustered；CBI/MP ×100 缩放；FE：bond_grp/eq_grp 分组 + trend

## 覆盖率
- 12b-1 区间表覆盖 42.3%（tier 二分中 NaN 归入 no12b1，需用 mean_12b1 连续变量稳健对照）
- front-load 覆盖 12.2%（太薄，仅辅助）

## 结果
| Spec | 样本 | 交互项 | β | p |
|---|---|---|---|---|
| A pooled CBI×tier | 全部7类 N=3024 | CBI100:tier12b1 | +0.00074 | .201 |
| B bond only CBI×tier | gov+corp N=864 | CBI100:tier12b1 | +0.00200 | **.064** |
| C equity only CBI×tier | 4类股票 N=1728 | CBI100:tier12b1 | +0.00030 | .656 |
| D 连续 12b1 强度 | 全部 N=3024 | CBI100:mean_12b1 | +0.144 | .220 |
| E pooled MP×tier | 全部 N=3024 | MP100:tier12b1 | +0.00064 | **.036** |
| F hawk/dove 不对称 | 全部 N=3024 | dove:tier12b1 / hawk:tier12b1 | +0.00149 / +0.00006 | .136 / .880 |

- tier12b1 主效应（全期均值差异）：散户层月均 flow 比 no12b1 层低 0.55pp（p<.001）——散户整体净流出、机构净流入，与 test4 方向一致
- 边际效应：MP 正一单位（MP×100，即 CBI 0.01 量级）→ no12b1 机构层 −0.027pp 流出、12b1 散户层 +0.037pp——机构 fast money 先动，散户 slow

## 诚实定位
- 只有 MP 交互（E, p=.036）过 5%；CBI pooled（p=.20）不过多重检验
- 债券类 CBI 边缘（p=.064）方向与 ladder 叙事一致但按我们的纪律只能标 suggestive
- **定位：#19 test4（fund_flow_vol 异质性）的补充维度（class-level 异质性），不是独立 headline**

## #7 七类资产事件响应（v1，2026-12-07）

- 表：`direction2/flow_class_response_v1.json`（7 类 × 6 shock spec，各 N=432，month-clustered）

### 核心模式：鸽派驱动的 risk-on 再配置，鹰派静默
Dove CBI 家族（BH 校正内 4/7 过 5%）：
- EM equity **+0.00248 (p=.00001)**、DM equity **+0.00299 (p=.0038)**、Large-cap **+0.00075 (p=.0085)** ✅
- Gov bonds **−0.00922 (p=.016)** ✅ —— 镜像流出：好消息时债券基金流出+股票基金流入 = 沿 ladder 向上重配
- Hawk CBI 全部不显著（gov hawk p=.20，其余 p>.27）——**不对称极强：好消息追涨、坏消息不动**

### 与论文叙事的关系
- 现有 headline 是鹰派信息 → de-risking（且脆弱、系于 2008-09-16）；本表补的是**流入端**：鸽派信息 → bond→equity risk-on reallocation，跨三类股票资产方向一致，比 de-risking 侧更稳健
- 与 Real Assets hawk MP 边缘负（p=.060）呼应：紧缩时实物资产承压

### 诚实定位
- Dove family BH 4/7（EM/DM/LC/gov），SC p=.087 与 corp p=.145 同方向未过——不是全线碾压，是"股票侧一致+债券侧镜像"的结构性模式
- dove MP 侧 DM 显著（p=.013）EM 边缘（p=.058），与 dove CBI 交叉印证
- 定位：**flow 侧最强的新叙事候选**（de-risking 不稳、risk-on 稳），v12 修订可作为 flows 段的重心转移依据，最终由教授定调

## 文件
- 结果 pickle：direction2/flow_tier_results.pkl（A-E）
- 数据：wrds_out/flows_by_class_tier_month.csv（冬生 JupyterHub 拉取，wrds_pull_step3_tiers.py v7）

## #12 类别收益/风险月度截面（v1，2026-12-07）

- 数据：`class_returns_month.csv`（1722 class-months，246 月 × 7 类，VW/EW + TNA + n_funds）
- 输出：`direction2/class_risk_return_v1.json`（年化收益/波动/Sharpe/MaxDD/worst month）+ `direction2/class_corr_matrix_v1.json`（VW 月收益相关矩阵）

| Asset class | Ann. ret (VW) | Ann. vol | Sharpe* | Max DD |
|---|---|---|---|---|
| Gov Bonds | 1.93% | 0.76% | 2.52 | −0.9% |
| Corp Bonds | 4.70% | 5.68% | 0.83 | −15.7% |
| Real Assets | 7.09% | 16.81% | 0.42 | −53.6% |
| Large-Cap Eq | 11.19% | 15.92% | 0.70 | −50.7% |
| DM Eq | 6.85% | 14.62% | 0.47 | −50.5% |
| Small-Cap Eq | 9.43% | 15.07% | 0.63 | −49.3% |
| EM Eq | 6.95% | 18.56% | 0.37 | −58.2% |

*raw return/vol，rf=0，非真 Sharpe（2006-2025 低利率期债券牛市推高 gov bond 比率）

### Ladder 静态证据（分散化研究的横截面基础）
- Gov bond 与股票类相关 0.01-0.15（small-cap 0.01、large-cap 0.04）——梯子底部是唯一的真分散化来源
- Corp bond 与股票相关 0.65-0.71——**公司债不是债券分散化，是信用 beta**；"债券→股票"的真实跳变发生在 gov→corp 之间
- Equity 家族内部相关 0.79-0.97——四类股票本质是一个资产，ladder 上半段是名义多样性
- Gov bond VW vol（0.76%）远低于 EW（1.71%）——TNA 集中在超低波动机构份额，VW 口径体现机构持有结构，报告中需标注

### 与 #5/#7 的闭环
静态：风险梯子的相关性结构（本表）→ 动态：好消息沿梯子向上重配（Test 8 dove CBI）→ 异质：机构先动散户跟（Test 4 + tier 交互）。三块拼成完整的 diversification ladder 实证叙事。
