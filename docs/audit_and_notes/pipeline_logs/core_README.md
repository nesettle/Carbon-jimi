# HER 元素相容性整合工程（7,890 条记录）

本工程把两项 HER 文献共现工作整合在一起：两种背景（简单独立背景、分块 BiCM 加块内配对数修正）乘两种先验（单 Gamma EB、双 Gamma MGPS），在 Gamma shape 上限 50、150、500 下输出元素对的 EBGM 与 EB05，汇总成 5M 与 4M1X 两类候选的完整推荐榜，并用 2025 年及以后的 1,655 条记录（含 21 条 2027 年记录）做回顾性时间外评价。

相容性是文献共现层面的统计关联，不等于热力学稳定性、真实合成成功率或 HER 活性。2025+ 数据此前已被看过，所以评价结果是回顾性验证，不是未触碰的前瞻测试。所有结论只引用本工程的输出文件。

## 依赖

Python 3.12，numpy、pandas、scipy、openpyxl、pyyaml、pytest。安装命令：

    pip install numpy pandas scipy openpyxl pyyaml pytest

## 运行方式（工作目录为本工程根目录）

    python run_integration.py --config config/experiment.yaml --stage all
    python run_integration.py --config config/experiment.yaml --stage audit
    python run_integration.py --config config/experiment.yaml --stage predict
    python run_integration.py --config config/experiment.yaml --stage evaluate
    python run_integration.py --config config/experiment.yaml --stage baselines
    python -m src.validation_report config/experiment.yaml
    python -m pytest tests -q

阶段说明：audit 只读 Excel 并做数据审计；predict 在训练窗口（年份不超过 2024，6,235 条）拟合 12 组先验、算元素对分数、生成候选目录和 48 份完整榜；evaluate 用全部 1,655 条未来记录构造四个固定目标并计算全部指标；validation_report 做逐项验收并写出验收报告和运行清单。

## 输入与固定设置

- 唯一数据输入：C:/Users/lbwnb/Downloads/opus_pkg/原始附件/元素分析数据表.xlsx，Sheet1，7,890 条，输入文件哈希写入 config 并在每次运行时核对。
- 不读取旧的 8,815 条数据，不按 DOI 取并集，不额外去重。
- 全部研究选择固定在 config/experiment.yaml；150 是预先固定的参考上限，50 和 500 是敏感性检查，不根据 2025+ 指标挑选上限或方法。
- 单 Gamma 的拟合结果不受上限影响（不贴边）：方法 C 在三个上限下分数完全相同；方法 A 只有约 4e-8 的优化数值差，不影响任何指标。

## 结果文件索引（均在 results 目录）

| 文件 | 内容 |
|---|---|
| data_audit.json、split_records.csv、year_2027_records.csv、element_frequency.csv | 数据审计、切分记录、21 条 2027 年记录（全部纳入评价）、元素频次 |
| pair_index.csv | 351 对元素对的编号与类别 |
| background_diagnostics.csv | 两个窗口、两种背景的度残差、配对总量、收敛状态 |
| fit_diagnostics.csv、fit_summary_train.csv、fit_summary_future.csv | 每个优化起点的记录、12 组训练先验、2 组未来先验、贴边与分量检查 |
| pair_scores_train_long.csv | 4 方法乘 3 上限乘 351 对的 C、E、EBGM、EB05、Q，共 4,212 行 |
| quantile_diagnostics.csv | EB05 数值求根的区间、迭代数、CDF 残差 |
| candidates_5M.csv、candidates_4M1X.csv | 两类候选目录及各自的十条边编号 |
| rankings/5M、rankings/4M1X | 各 24 份完整榜，共 48 份；ranking_manifest.csv 为清单，top20_summary.csv 为便于阅读的摘要 |
| pair_targets_future_long.csv、candidate_targets_future_long.csv | 四个固定未来 T2 目标（元素对与组合） |
| evaluation_masks/ | 公共元素对与候选的编号、伙伴列表、哈希 |
| metrics_t2_spearman.csv | T2 Spearman，含 MM、MN、5M、4M1X |
| affinity_per_seed.csv、affinity_summary.csv | MM、MN 伙伴排序 affinity，逐种子与宏平均 |
| popularity_correlation.csv | 预测分数与训练热度的相关 |
| shape_cap_sensitivity.csv | 上限 50、150、500 的拟合、排名与指标变化 |
| validation_report.md、run_manifest.json、source_mapping.md | 验收报告、运行清单与哈希、来源映射 |
| 整合实验结果说明.md | 通俗中文结果说明 |
| baselines/ | 三个补充基线的元素对分数、6 份完整榜、指标和与主方法的对照表 comparison_with_main.csv |

## 本轮刻意不做的内容

重抽样排名稳定性、bootstrap、滚动窗口、ALS、WALS、HeatS、ProbS、三层支持度 affinity、AP、AUC、Top-k 命中率、显著性检验和性能预测。

## 补充基线（2026-11-20 按用户要求追加）

原论文余弦（BL_PaperCosine）、二值余弦（BL_BinaryCosine）和纯热度（BL_Popularity）三个基线在主实验完成后补做，放在 results/baselines 目录：

    python run_integration.py --config config/experiment.yaml --stage baselines

它们只用训练窗口，候选分取十条边原始分数的平均，用与主实验相同的四个 T2 目标、同一套元素对和候选 ID 评价。基线没有 shape 上限，不用来挑选任何东西。加入基线前后，主实验的全部输出文件哈希不变（验收报告中有对应检查）。

## 原件保护

原文档 D1、D2 与原代码 C1 至 C7 全部只读，哈希记录在 config 的 sources 中，验收脚本会重新核对。新工程位于独立目录，没有覆盖任何原件。
