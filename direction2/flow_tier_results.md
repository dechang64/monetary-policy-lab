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
- 边际效应：MP 正一单位（紧缩）→ no12b1 机构层 −0.27pp 流出、12b1 散户层 +0.37pp 相对不动/微入——机构 fast money 先动，散户 slow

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
