# 来源映射：新工程函数与原项目代码

原项目与原文档全部只读，新工程没有改动它们。各文件 SHA-256 前缀记录在 `config/experiment.yaml` 的 `sources`，完整哈希在 `results/run_manifest.json`。

## 引用的原文档与原代码（绝对路径）

| 编号 | 绝对路径 |
|---|---|
| D1 | C:/Users/lbwnb/Desktop/审核/pkg2/项目文件/工作整理_完整步骤_公式_指标_20261110.md |
| D2 | C:/Users/lbwnb/Downloads/opus_pkg/分析成果/元素相容性与MGPS计算流程说明.md |
| C1 | C:/Users/lbwnb/Desktop/审核/pkg2/项目文件/实验_零模型与时间窗稳健性_20261109/run_robustness.py |
| C2 | C:/Users/lbwnb/Desktop/审核/pkg2/项目文件/实验_零模型与时间窗稳健性_20261109/run_mgps.py |
| C3 | C:/Users/lbwnb/Desktop/审核/pkg2/项目文件/falsification_test/falsification_test.py |
| C4 | C:/Users/lbwnb/Downloads/opus_pkg/分析成果/rolling_validation.py |
| C5 | C:/Users/lbwnb/Downloads/opus_pkg/分析成果/rolling_validation2.py |
| C6 | C:/Users/lbwnb/Downloads/opus_pkg/分析成果/mgps_prior_fix.py |
| C7 | C:/Users/lbwnb/Downloads/opus_pkg/分析成果/robustness_checks.py |

唯一数据输入：C:/Users/lbwnb/Downloads/opus_pkg/原始附件/元素分析数据表.xlsx（Sheet1，7,890 条）。

## 新函数对应的来源、改动与原因

| 新模块与函数 | 来源 | 改了什么 | 为什么 |
|---|---|---|---|
| data_io.load_records、split_masks、build_audit | C4 数据读取块；C1 的元素布局 | 只读配置指定的 Excel，按列名取列；核对哈希、行数、0/1、年份、切分数量；拒绝旧 npz；无顶层副作用 | 旧脚本顶层读取 8,815 条旧数据并直接跑实验 |
| backgrounds.simple_background | C1 null_simple | 同一窗口的 n_i·n_j/N | 公式不变，去掉样本权重 |
| backgrounds.fit_block、bicm_background | C1 _bicm_fit、null_bicm；C4 bicm_probs、pair_stats | 以行度、列度残差判断收敛（容差 1e-13），而不是只看参数变化；展开为逐记录概率，MN 用同一记录的金属概率与非金属概率相乘；块内乘配对数修正，MN 不乘 | 满足执行说明 5.3、5.4；分组实现与逐记录实现由测试交叉核对 |
| backgrounds.eligibility | 执行说明 5.5 | 新增：C=0 保留；E=0 且 C>0 直接报错；E=0 且 C=0 标记并剔除 | 不用 epsilon 掩盖背景或索引错误 |
| gamma_models.nb_logpmf、nll_single、nll_double | C1 _ll；C2 nb_logpmf、negll | 统一 shape–rate；双 Gamma 分量按先验均值升序排列，权重随之交换 | 跨上限核对分量标签 |
| gamma_models.fit_single、fit_double | C2 mgps_fit、STARTS；C1 fit_prior；C4、C6 的边界思路 | 用 L-BFGS-B 在 log(shape)、log(rate)、logit(w) 空间施加真正的边界；固定起点加种子随机起点，并把前一上限的最优解作为暖启动；每个起点都记录 | 旧实现在目标函数内裁剪参数，或拟合后再裁剪；旧网格拟合没有 shape 上限 |
| posterior_scores.components、log_ebgm | C2 mgps_post | 同一接口处理单 Gamma 与双 Gamma；EBGM 用后验几何均值（digamma 形式） | 避免两套定义 |
| posterior_scores.eb05_one、eb05_table | C2 mgps_post 的 gammainc 加 brentq；C4 的抽样 EB05 | 在 t=log(q) 上自适应包围根，再用 brentq；单、双 Gamma 共用；保存区间、迭代数、CDF 残差；不用抽样；不设固定区间 [1e-12, 1e4]；不设 E 下限 1e-8 | 固定区间会漏根；抽样不是约定的算法 |
| candidates.build_5m、build_4m1x、validate | C3 CB5、CB4X；C5 的十边汇总 | 一份十边索引同时服务训练评分、未来目标和最弱边；4M1X 为 6 条 MM 加 4 条 MN，各占 1/10；非金属使用全局索引 | 纠正 C3 的 T2_4 权重错误（原来 MM 占 20%，MN 占 80%）和索引偏移风险 |
| train_fit、train_scores | C1 method_scores；C2 的拟合流程 | 12 组先验（2 背景 × 2 先验 × 3 上限）在同一合格元素对集合上拟合；上限按 50、150、500 递增 | 每组单独拟合，同一组同时服务 MM、MN、NN 与两类组合 |
| rankings | C5 的设计输出 | 48 份完整榜；候选目录；最弱边及其分数；MM 与 MN 分量；并列取平均名次 | 约定的输出规模与字段 |
| future_targets | C1 targets；C7 的平滑 log-lift | 四个固定目标，每个只生成一次；未来单 Gamma 先验上限固定 150；零共现对保留 | 所有方法面对同一套考题 |
| evaluation、affinity、run_evaluation | C1 evaluate、_corr；C5 seed_subsets、affinity | 去掉三层支持度；MM、MN 分开；每个种子至少 4 个有效伙伴；共同有效种子列表上等权宏平均；记录每个种子的原始结果 | 约定的指标范围 |

## 补充基线（2026-11-20 按用户要求追加）

| 新模块与函数 | 来源 | 改了什么 | 为什么 |
|---|---|---|---|
| baselines.paper_cosine | C1 faithful；C4 m_paper | 只用训练窗口；元素在训练期缺失时报错，而不是用 max(n,1) 掩盖；无顶层副作用 | 原论文余弦的机制复现（无碳结构通道） |
| baselines.binary_cosine | C3 m_binary_cos；C1 binary_cos | 同上 | ItemCF 余弦对照 |
| baselines.popularity | C3 m_popular；C1 popular | 与主实验热度诊断用的 H 完全相同，运行时核对 | 纯热度对照 |
| baselines.write_rankings、evaluate | rankings.ranking_table；evaluation、affinity | 复用主实验的十边索引（核对哈希）、四个 T2 目标和公共 ID；affinity 的共同种子列表在主方法加基线上联合判断 | 与主方法在同一套考题下比较 |

## 没有使用的旧内容（按约定排除）

C1 的 ALS、count、PPMI；C1 的文献整簇半抽样与区间；C1 的多切点和剔除单元素记录变体；C3 的 ALS、AP 与 T1/T3 目标；C4 的滚动窗口与 HeatS、ProbS；C5 的配对 bootstrap 和 `overlooked_recovery`；C7 的 DOI 并集版本。原论文余弦、二值余弦、纯热度三个基线已按用户 2026-11-20 的要求作为补充实验加入（见上一节）。

## 数据使用边界

- 不读取 8,815 条旧数据 npz。
- 不按 DOI 取元素并集，不额外去重，不删单元素记录。
- 2025 年及以后的 1,655 条记录（含 21 条 2027 年）只用于评价端；训练端不读取其内容。
