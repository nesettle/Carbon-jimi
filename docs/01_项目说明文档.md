# HER 多元素电催化剂元素相容性统计建模与物理冶金/经济联合诊断项目

## 1. 项目概述

本项目面向**析氢反应（Hydrogen Evolution Reaction, HER）高熵与多元电催化剂**的组合爆炸难题，基于大语言模型（LLM）从 Web of Science 文献中结构化抽取的 **7,890 条催化剂元素组成集合记录**（对应 7,464 个唯一非空 DOI，固定词表包含 **20 种金属 M + 7 种非金属 X**，共 351 个无序元素对），构建了一套**“去热度度校正经验贝叶斯共现先验挖掘 + 零超参物理冶金相态路由与成本帕累托决策”**的完整计算与验证工程。

### 核心方法与实证亮点
1. **分块二部图配置模型（Block-BiCM）与经验贝叶斯（Gamma–Poisson EB）统计排序**
   - 按金属块（M）与非金属块（X）分别拟合严格保持双向度序列的最大熵零模型（BiCM），并引入块内二阶矩配对总量校准因子 $\omega_r$，彻底消除高频元素（如 `Ni, Co, Fe`）边缘度垄断以及单金属记录（训练期占比 40.2% 的 $k_M=1$ 记录）造成的分母畸变。
   - 在训练窗口（$\le 2024$ 年，6,235 条记录）上拟合单 Gamma（`A_BiCM_SG`，$a_0=4.272617, b_0=4.534413$）与混合双 Gamma（`B_BiCM_MGPS`）先验，输出三类正交后验统计量：
     - $\log\text{EBGM}_{ij}$：后验对数几何均值（**去热度探索 Exploration**，与训练热度相关性解耦至 $\approx 0$）；
     - $\log\text{EB05}_{ij}$：后验第 5 百分位数下界（**高置信稳健优选 Exploitation**）；
     - $\log\text{EB95}_{ij}$：后验第 95 百分位数上界（**显著排斥 vs 低频采样空白判别**）。
   - 在时间外窗口（$\ge 2025$ 年，1,655 条记录，含 21 条 2027 Early Access 记录）及多折交叉验证上系统对比 $2\times 2$ 消融组合（`BiCM/Simple × SG/MGPS`）与三类传统基线（原论文余弦 `BL_PaperCosine`、二值余弦 `BL_BinaryCosine`、纯热度 `BL_Popularity`）。

2. **研究路线分流效应揭示与化学族重排图谱（新版 Fig. 2）**
   - 剥离热度背景后，351 对元素矩阵自发涌现出 **fcc 贵金属核心团簇**（如 `Pd–Au +0.949`、`Pt–Au +0.924`）与 **3d 过渡金属核心团簇**（如 `Fe–Cr +0.947`、`Ni–Cr +0.640`）及 `Cu–Zn–Sn` 亚簇。
   - 揭示跨贵/非贵区块大面积负值源于**“研究路线分流效应（Research-track Segregation）”**而非热力学不互溶，并精准识别出逆势正值的两类跨簇桥接通道：**亲氧/SMSI 界面桥**（`Pt–Ti +0.599`、`Ru–Ti +0.466`、`Ru–Ce +0.382`）与**币族电子稀释桥**（`Cu–Ag +0.409`、`Cu–Pd +0.243`、`Pt–Cu +0.057`）。

3. **零超参“文献拓扑 × 物理冶金 × 原料成本”联合诊断与四类相态路由（新版 Fig. 4 & 升级版 Table 3）**
   - 摒弃传统存在采样盲区偏置的 `$C_{ij}\ge 1$` 或最弱边一刀切硬删除，耦合正向协同子图连通分量数 $k_{\text{comp}}^+$、95% 后验上界排斥边数 $n_{\text{repulse}}$，以及零时间泄漏对齐（$\le 2024$）的四大权威物理/经济描述符：
     - **原子尺寸失配度 $\delta$**（Miracle & Senkov, *Acta Mater.* **2017**, 12 配位金属原子半径）；
     - **Miedema 液相混合焓 $\Delta H_{\text{mix}}$**（Takeuchi & Inoue, *Mater. Trans.* **2005**, 190 对二元混合焓逐格核验）；
     - **价电子浓度 $\text{VEC}$**（Guo et al., *J. Appl. Phys.* **2011**，指示 fcc / fcc+bcc / bcc 晶体结构倾向）；
     - **质量加权原料成本 $\text{Cost}$**（官方 **USGS *Mineral Commodity Summaries 2025*** 发布的 **2024 年度单质折算均价**，USD/kg）。
   - 将 `5M` 全空间（15,504 个五元金属组合，涵盖 `0PM` 纯非贵 1,287、`4N1P` 单贵金属稀释 5,005、`4NPt` 低铂 715）精确路由为四类机制原型：
     - **类型 I（`I_Dual_SS`）**：文献单连通协同 + Yang–Zhang 物理固溶双优型（全空间仅占 2.0%，在主方法 Top-100 中富集 **18.5×** 至 37%）；
     - **类型 II（`II_Segregation_SS`）**：研究路线分流掩蔽 + 物理固溶窗口救回型——**2025–2026 测试期全新报道的 11 个纯金属五元高熵合金中，10/11（90.9%）落入此型**（相对全空间固溶基线富集 **2.59×**，精确二项检验 $p = 2.02 \times 10^{-4}$），直接证明传统最弱边硬删会误杀 >90% 的真实实验新突破；
     - **类型 III（`III_Intermetallic_Hetero`）**：强放热金属间化合物 / 大尺寸差多相异质界面协同型（如 `Pt-Ti-Pd-Au-Ag`、`Ni-Fe-Pt-Ti-Cr`）；
     - **类型 IV（`IV_Immiscible_Warn`）**：正混合焓体相不互溶 / 相分离预警型（如精准预警 `Pt-Pd-Rh-Au-Ir` 中 `Au–Ir +13 kJ/mol` 混溶隙）。
   - 求解全空间精确**成本—协同帕累托前沿**：`5M` 涌现 **11 个非支配解**（纯非贵拐点 `Ni-Co-Fe-Mn-Cr` 仅 `$14.23/kg`，以全贵榜首 `$56,151/kg` **1/3,947 的成本**实现其 **78.3%** 的超额协同得分）；`4M1X`（33,915 个四金属一非金属组合）涌现 **13 个非支配解**，低成本端自发收敛至多元过渡金属磷化物（`Ni-Co-Fe-Cr + P` `$15.57/kg`，`Ni-Fe-Mn-Cr + P` `$7.52/kg`）。

---

## 2. 目录结构说明

```text
HER_Catalyst_Compatibility_Project_20261211/
├── README.md                                  # 项目总说明文档（本文件）
├── requirements.txt                           # Python 运行环境依赖包清单
├── FILE_MANIFEST_SHA256.csv                   # 全项目所有文件的相对路径、分类、字节大小与 SHA256 清单
├── run_integration.py                         # 核心统计建模与时间外评价 CLI 总入口脚本
│
├── config/                                    # 【1. 配置文件目录】
│   ├── experiment.yaml                        # 便携版主配置文件（相对路径指向 data/raw/，解压即跑）
│   └── experiment_frozen_20261112.yaml        # 历史原始冻结配置备份（保留原机绝对路径与源哈希审计记录）
│
├── src/                                       # 【2. 核心统计建模源码包】
│   ├── __init__.py
│   ├── data_io.py                             # 数据加载、7,890 行与 SHA256 强校验、2024/2025 时间切分
│   ├── backgrounds.py                         # 简单独立背景与分块 BiCM + 块内二阶矩配对总量修正
│   ├── gamma_models.py                        # 单 Gamma (SG) 与双 Gamma (MGPS) 边缘对数似然优化
│   ├── posterior_scores.py                    # 后验 log(EBGM) 解析计算与 log(EB05) 数值 CDF 求根
│   ├── train_fit.py                           # 训练期 4 方法 × 3 shape_cap (50/150/500) 先验参数拟合
│   ├── train_scores.py                        # 351 对元素对训练期统计量与后验得分输出
│   ├── candidates.py                          # 5M (15,504) 与 4M1X (33,915) 候选目录及 10 条边索引构建
│   ├── rankings.py                            # 48 份完整候选推荐榜与 Top-20 摘要表生成
│   ├── future_targets.py                      # 2025+ 测试窗口 4 类 T2 目标分数构造
│   ├── affinity.py                            # MM / MN 逐种子金属伙伴亲和度（Partner Affinity）评估
│   ├── evaluation.py                          # Spearman 秩相关、Top-k 重合率与热度相关性计算核心
│   ├── run_evaluation.py                      # 时间外评价流程主控模块
│   ├── baselines.py                           # 三类补充基线（原论文余弦、二值余弦、纯热度）实现与对比
│   ├── validation_core.py                     # 背景度残差、似然收敛与分位数残差自动化校验
│   ├── validation_rank.py                     # 排行榜完整性、排序单调性与并列规则校验
│   ├── validation_eval.py                     # 公共评估掩码与评价指标一致性校验
│   ├── validation_baselines.py                # 增补基线前后主实验文件 SHA256 零变动校验
│   └── validation_report.py                   # 综合验收报告 validation_report.md 与运行清单生成器
│
├── scripts/                                   # 【3. 联合诊断、出版级可视化与补充实验脚本】
│   ├── joint_diagnostics/
│   │   └── run_joint_diagnostics.py           # 【核心新增】物理冶金/成本联合诊断、四类路由、帕累托与 2025+ 验证
│   ├── plotting/
│   │   ├── plot_fig2_clustered_heatmap.py     # 【新版 Fig. 2】按化学族重排 + 零点对称色阶 log(EBGM) 中英双语热图
│   │   ├── plot_fig4_joint_diagnostics_pareto.py # 【新版 Fig. 4】物理冶金相态路由 + 协同—成本帕累托中英双语双联图
│   │   └── legacy/                            # 初稿历史绘图脚本（fig_common.py, fig2_trends.py, fig3c/3e 等）
│   └── supplementary/                         # 补充验证脚本（5折/10折 CV、4:1 随机 DOI 切分、4N1P/4NPt、酸性子集等）
│
├── tests/                                     # 【4. 自动化单元测试目录】
│   ├── conftest.py                            # pytest 路径注入配置
│   ├── test_core_numerics.py                  # BiCM 残差、Gamma 似然与 EB05 求根精度单元测试
│   ├── test_evaluation.py                     # 公共掩码、并列秩次 Spearman 与伙伴亲和度单元测试
│   └── test_baselines.py                      # 余弦与热度基线矩阵公式等价性单元测试
│
├── data/                                      # 【5. 原始数据集与权威物理/经济常数资源】
│   ├── raw/
│   │   ├── 原始数据_元素分析数据表.xlsx       # 唯一主建模输入（7,890 条，SHA256 前缀 2aa47afc0d6ecb02）
│   │   ├── 元素分析数据表_含摘要.csv          # 含标题、摘要文本、电解质线索与词表外元素的扩展表（CSV）
│   │   ├── 元素分析数据表_含摘要.xlsx         # 含摘要扩展表（Excel 版本）
│   │   └── WoS来源_WoS_合并_12000条.xlsx      # Web of Science 原始检索合并底表（12,000 条溯源数据）
│   └── constants/
│       ├── element_physical_economic_constants.csv  # 27 元素原子半径、VEC、摩尔质量与 USGS 2024 年度单价基准表
│       └── miedema_hmix_20metals_takeuchi2005.csv   # 20 金属 190 对 Miedema 二元液相混合焓对称矩阵（kJ/mol）
│
├── results/                                   # 【6. 实验计算产出目录】
│   ├── (核心统计建模冻结输出文件)             # pair_scores_train_long.csv、fit_summary_*.csv、rankings/(54份榜单)、baselines/ 等
│   ├── supplementary_tasks/                   # 4N1P、4NPt、10折 CV、4:1 DOI 切分、PMI 基线等补充任务结果表
│   └── joint_diagnostics/                     # 【本轮新增】全空间物理冶金联合诊断、帕累托前沿与 2025+ 新合金验证表
│
├── assets/                                    # 【7. 出版级图表、论文汇总表与汇报演示资源】
│   ├── figures_publication/                   # 【新版出版级高清图库】600 DPI PNG + Type-42 可编辑矢量 PDF（共 12 份）
│   ├── figures_legacy/                        # 初稿旧版配图与绘图底表（fig2_trends, fig3c, fig3e）
│   ├── tables_manuscript/                     # 论文排版用汇总对照表（Excel / CSV）
│   └── slides/                                # 组会汇报 PPT（16:9）及讲稿规划
│
└── docs/                                      # 【8. 项目说明、论文具体脉络、初稿与权威参考文献】
    ├── 01_项目说明文档.md                     # 项目说明文档副本（与根目录 README.md 一致）
    ├── 02_论文具体脉络与下一步工作计划.md     # 【核心规划】重构后全文逐节脉络、图表布局与分优先级下一步计划
    ├── manuscript/                            # 现有中文论文初稿（.md / .docx）、早期中英草稿与 Word 构建脚本
    ├── references/                            # 权威参考文献原文 PDF（Takeuchi 2005、USGS MCS 2025、CarbonCat-LLMs 等）
    └── audit_and_notes/                       # 历史运行日志、DuMouchel (1999) 公式逐项核查与交接审计档案
```

---

## 3. 各模块核心文件用途详表

### 3.1 配置、入口与核心源码（`config/`、`src/`、`scripts/`）

| 文件路径 | 核心用途说明 |
| :--- | :--- |
| `run_integration.py` | 统计建模主工程唯一 CLI 入口，按 `--stage audit / predict / evaluate / baselines / all` 顺序执行并记录耗时与状态至 `results/stage_status.json`。 |
| `config/experiment.yaml` | **便携版主实验配置**：锁定 7,890 行输入表 SHA256 前缀 `2aa47afc0d6ecb02`、2024/2025 时间切分、20M+7X 元素表、BiCM 收敛阈值 $10^{-13}$、`shape_caps=[50,150,500]` 等全部超参；相对路径开箱即跑。 |
| `src/backgrounds.py` | 实现简单独立背景（`Simple`）与分块二部图配置模型（`BiCM`）Newton/不动点求解及块内二阶矩配对总量修正因子 $\omega_r$。 |
| `src/gamma_models.py` | 实现单 Gamma（`SG`）与双分量混合 Gamma（`MGPS`）负对数边缘似然函数与 L-BFGS-B 多起点全局寻优（固定随机种子 `20261112`）。 |
| `src/posterior_scores.py` | 计算后验几何均值 $\log\text{EBGM}_{ij}$ 与混合后验累积分布函数数值求根 $\log\text{EB05}_{ij}$（CDF 残差 $<10^{-8}$）。 |
| `src/baselines.py` | 严格复现对照论文记录级分块余弦（`BL_PaperCosine`）、二值共现余弦（`BL_BinaryCosine`）及纯边缘热度（`BL_Popularity`）三类基线。 |
| `scripts/joint_diagnostics/run_joint_diagnostics.py` | **零超参联合诊断主脚本**：只读加载 `results/` 训练得分与先验，计算 $\log\text{EB95}$、正向协同子图连通分量数 $k_{\text{comp}}^+$、$\delta$、$\Delta H_{\text{mix}}$、$\text{VEC}$、$\text{Cost}$，输出四类机制原型路由表、精确帕累托前沿表及 2025+ 新报道五元 HEA 外部验证表。 |
| `scripts/plotting/plot_fig2_clustered_heatmap.py` | **新版 Fig. 2 绘图脚本**：按 `7 非金属 | 13 非贵金属 | 7 贵金属` 化学族重排 27 元素，采用零点严格居中的 `[-0.85, +0.85]` 对称色阶输出中/英文 × 团簇桥接标注/纯净版共 8 份 600 DPI PNG 与矢量 PDF。 |
| `scripts/plotting/plot_fig4_joint_diagnostics_pareto.py` | **新版 Fig. 4 绘图脚本**：绘制 Panel (a) $\delta\text{–}\Delta H_{\text{mix}}$ 物理冶金相态路由平面（叠加 2025–2026 真实新报道纯金属五元 HEA 金星验证点）与 Panel (b) 协同得分—原料成本对数坐标精确帕累托前沿双联图（中/英文 PNG + Type-42 PDF）。 |

### 3.2 数据、常数资源与核心结果表（`data/`、`results/`）

| 文件路径 | 核心内容与关键字段说明 |
| :--- | :--- |
| `data/raw/原始数据_元素分析数据表.xlsx` | **唯一主建模输入表**（`Sheet1`，7,890 条提取记录，27 列 `元素_*` 0/1 矩阵及年份、DOI、文献标题等元数据）。 |
| `data/raw/元素分析数据表_含摘要.csv` | 在 7,890 条主表基础上附带英文摘要全文与 `词表外元素_不入X` 字段，用于纯金属五元合金界定（剔除氧化物/碳化物）及酸碱介质文本挖掘。 |
| `data/constants/element_physical_economic_constants.csv` | 20 种金属与 7 种非金属的原子序数、贵金属标记、Miracle 12 配位原子半径 $r_i$（Å）、Takeuchi 原子半径对照值、$\text{VEC}_i$、IUPAC 摩尔质量与 USGS MCS 2025（2024 年度）单价及出处说明。 |
| `data/constants/miedema_hmix_20metals_takeuchi2005.csv` | 从 Takeuchi & Inoue (2005) Table 1 & Table 2 逐格核验提取的 $20\times 20$（190 对无序金属对）Miedema 二元液相混合焓对称矩阵（单位：$\text{kJ/mol}$）。 |
| `results/pair_scores_train_long.csv` | 4 种统计方法 × 3 种 `shape_cap` × 351 个元素对 = 4,212 行的训练期完整配对统计表（含 `C_train, E_train, log_EBGM, log_EB05, Q`）。 |
| `results/rankings/5M/` & `4M1X/` | 48 份主方法完整候选排行榜 + `results/baselines/rankings/` 下 6 份基线完整排行榜（共 54 份全空间排序 CSV）。 |
| `results/joint_diagnostics/joint_diagnostics_5M_all_15504.csv` | **5M 全空间 15,504 个五元金属组合完整联合诊断总表**：含全空间及 `0PM/4N1P/4NPt` 子榜排名、十边均值、最弱边、`min_log_EB95`、正向连通分量数 `n_pos_components`、`delta_pct`、`Hmix_kJ_mol`、`VEC`、`cost_usd_kg`、`is_pareto_5M` 及四类机制原型 `archetype` / `archetype_detail`。 |
| `results/joint_diagnostics/joint_diagnostics_4M1X_all_33915.csv` | **4M1X 全空间 33,915 个“四金属 + 一非金属”组合完整联合诊断总表**：含文献拓扑指标、金属骨架物理描述符、5 元质量加权原料成本及帕累托前沿标记 `is_pareto_4M1X`。 |
| `results/joint_diagnostics/pareto_frontier_5M.csv` & `pareto_frontier_4M1X.csv` | `5M`（11 个非支配解）与 `4M1X`（13 个非支配解）的“最大化 $\overline{\log\text{EBGM}}$ vs 最小化 $\text{Cost}$”精确帕累托前沿清单。 |
| `results/joint_diagnostics/archetype_distribution_summary.csv` | `5M`、`0PM`、`4N1P`、`4NPt` 在全空间、主方法 Top-100 与 Top-20 中四类联合机制原型（I / II / IIIa / IIIb / IV）的精确占比与富集倍数统计表。 |
| `results/joint_diagnostics/future_2025plus_5M_validation.csv` | 2025+ 测试窗口所有五元金属记录（含 11 个全新纯金属五元高熵合金）在训练期排行榜中的排位百分位、最弱边与物理冶金相态落点明细表。 |

### 3.3 出版级图表、文档与权威文献（`assets/`、`docs/`）

| 文件路径 | 核心用途说明 |
| :--- | :--- |
| `assets/figures_publication/fig2_clustered_heatmap_logEBGM_*.{png,pdf}` | **论文新版图 2**：化学族重排元素对 $\log\text{EBGM}$ 热力图（含 `zh/en` × `annotated/clean` 共 8 个文件，600 DPI 高清 PNG + 可编辑矢量 PDF）。 |
| `assets/figures_publication/fig4_joint_diagnostics_pareto_{zh,en}.{png,pdf}` | **论文新版图 4**：物理冶金相态路由平面（含 2025–2026 新五元 HEA 外部验证）与协同—成本帕累托前沿双联图（中英文共 4 个文件，600 DPI PNG + Type-42 矢量 PDF）。 |
| `docs/02_论文具体脉络与下一步工作计划.md` | **论文统稿作战蓝图**：结合最新实证结果重构的逐节具体叙事脉络、图表安排及按 P0–P3 分级的下一步行动计划。 |
| `docs/manuscript/论文初稿_中文.md` / `.docx` | 前期撰写的中文论文初稿及 Word 排版脚本 `build_docx.py`（供后续统稿升级为基础底稿）。 |
| `docs/references/*.pdf` | 四份核心外部权威文献原文 PDF：Takeuchi & Inoue (2005) Miedema 混合焓表原文、USGS *Mineral Commodity Summaries 2025* 官方矿产年鉴、以及对照基线 CarbonCat-LLMs 正文与 SI。 |

---

## 4. 运行与使用方式

> **工作目录约定**：以下所有命令均在解压后的项目根目录 `HER_Catalyst_Compatibility_Project_20261211/` 下执行。

### 4.1 环境准备
建议使用 **Python 3.10 – 3.12**（实测环境为 Python 3.12）：
```bash
pip install -r requirements.txt
```

### 4.2 运行自动化单元测试（验证核心数值算法与基线一致性）
```bash
python -m pytest tests -q
```
预期输出：`16 passed`（涵盖 BiCM 行列度残差、Gamma 边缘似然梯度、EB05 数值 CDF 求根精度、公共评估掩码、并列秩次 Spearman 与三类基线等价性检验）。

### 4.3 运行物理冶金与原料成本联合诊断（生成联合诊断表、帕累托表与 2025+ 验证表）
```bash
python scripts/joint_diagnostics/run_joint_diagnostics.py
```
- **输入**：只读读取 `results/pair_scores_train_long.csv`、`results/fit_summary_train.csv`、`results/rankings/` 与 `data/raw/元素分析数据表_含摘要.csv`（**零修改任何既有冻结结果**）。
- **输出**：自动更新 `data/constants/` 下两张物理/经济常数基准表与 `results/joint_diagnostics/` 下 6 张核心结果 CSV，并在终端打印 Cantor 合金基准校验、四类机制分布汇总、帕累托前沿及 2025+ 新五元 HEA 验证表。

### 4.4 重新生成出版级高清双语图表（Fig. 2 与 Fig. 4）
```bash
# 重新生成新版图 2（化学族重排双语热力图，600 DPI PNG + PDF）
python scripts/plotting/plot_fig2_clustered_heatmap.py

# 重新生成新版图 4（物理冶金路由平面 + 成本—协同帕累托双语双联图，600 DPI PNG + Type-42 PDF）
python scripts/plotting/plot_fig4_joint_diagnostics_pareto.py
```
生成文件输出至 `assets/figures_publication/`。所有 PDF 均已启用 `mpl.rcParams["pdf.fonttype"] = 42`（TrueType 嵌入），可直接拖入 Adobe Illustrator / Affinity Designer 无损编辑文字。

### 4.5（可选）从头完整重跑核心统计建模四阶段管线
`results/` 目录中已完整保留经哈希校验的主实验输出。如需从原始 Excel 重新完整跑通四阶段管线：
```bash
# 分阶段或一次性跑通（audit -> predict -> evaluate -> baselines）
python run_integration.py --config config/experiment.yaml --stage audit
python run_integration.py --config config/experiment.yaml --stage predict
python run_integration.py --config config/experiment.yaml --stage evaluate
python run_integration.py --config config/experiment.yaml --stage baselines

# 或一键执行全部四阶段
python run_integration.py --config config/experiment.yaml --stage all
```

---

## 5. 注意事项与合规规范

1. **原始输出哈希保护与只读原则**
   - `data/raw/原始数据_元素分析数据表.xlsx` 的 SHA256 前缀必须为 `2aa47afc0d6ecb02`（共 7,890 行），代码在加载时会自动强制校验哈希与行数，严禁混入早期未清洗的 8,815 行旧表或手工修改 Excel。
   - `results/` 下的主实验输出（如 `pair_scores_train_long.csv`、`rankings/`）均有历史 SHA256 记录（见 `results/run_manifest.json` 与 `FILE_MANIFEST_SHA256.csv`）。新增后处理、联合诊断或新评价指标脚本应**只读**消费 `results/` 并写入独立子目录（如 `results/joint_diagnostics/`）。
   - 注意：`src/validation_report.py` 会核查 `config/experiment_frozen_20261112.yaml` 中 `sources:` 字段记录的早期历史参考脚本（D1–D2, C1–C7）本机路径；跨机器复现核心计算请使用便携配置 `config/experiment.yaml`。

2. **严格时间切分与零时间泄漏（Zero Temporal Leakage）**
   - 训练窗口严格限定为发表年份 $\le 2024$（6,235 条）；回顾性时间外评价窗口为 $\ge 2025$（1,655 条，其中 21 条标注为 2027 年的期刊 Early Access 记录必须按预设规则全部保留在评价集，不得人为剔除）。
   - 外部原料单价基准严格采用官方 **USGS *Mineral Commodity Summaries 2025*** 中汇总的 **2024 年度市场均价**，与训练文献截止时间（$\le 2024$）完全对齐，杜绝引入 2025–2026 未来价格波动造成的任何时间泄漏；严禁根据 2025+ 测试集表现回调任何先验超参或物理固溶阈值（Yang–Zhang 判据固定为经典文献常数 $\delta \le 6.6\%, -15 \le \Delta H_{\text{mix}} \le +5\text{ kJ/mol}$）。

3. **科学口径与物理诠释边界**
   - 论文表述中须明确区分**“文献超额共现关联（$\log\text{EBGM}$）”**与**“热力学单相互溶性 / 本征电催化活性”**：跨贵/非贵元素对的文献负分主要反映研究者在“无贵金属替代”与“铂族合金微调”两条路线上的采样分流（Research-track Segregation），绝不能一刀切当作不互溶硬门槛剔除，而必须结合本项目的四类物理冶金相态路由（特别是类型 II 固溶救回与类型 III 异质界面锚定）联合诠释。
   - 当前物理冶金与原料成本计算默认以**五元等摩尔基准**（$c_i = 0.20$，成本按对应摩尔质量折算质量分数加权）进行高通量先验筛选；若针对特定非等摩尔极低铂掺杂配方（如 $\text{Pt}_{0.05}\text{M}_{0.95}$）开展实验合成，可在 `run_joint_diagnostics.py` 的 `calc_5m_descriptors()` 中直接传入目标摩尔分数向量计算精确配方成本与混合焓。

4. **CSV 编码与跨平台兼容**
   - `results/joint_diagnostics/` 与 `data/constants/` 下含有中文说明或公式符号的 CSV 统一采用 `UTF-8 with BOM (utf-8-sig)` 编码写出，在 Windows Microsoft Excel 中双击即可直接正常显示中文，同时完全兼容 `pandas.read_csv()`。
