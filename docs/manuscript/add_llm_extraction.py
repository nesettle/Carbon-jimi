from pathlib import Path
p=Path(r'C:\Users\lbwnb\Documents\Codex\2026-12-01\zi\outputs\manuscript\论文初稿_中文.md')
s=p.read_text(encoding='utf-8-sig')
old='从文献中提取的元素组合记录为高熵析氢电催化剂提供了规模化的候选筛选线索，但直接使用元素共现或余弦相似度，容易把“元素常被研究”误当成“元素彼此相容”。'
new='本研究先用大语言模型（LLM）从 HER 文献题名和摘要中抽取催化剂元素组成，再将抽取结果标准化为元素集合和二值指示矩阵。由此得到的文献衍生元素记录为高熵析氢电催化剂提供了规模化的候选筛选线索，但直接使用元素共现或余弦相似度，容易把“元素常被研究”误当成“元素彼此相容”。'
if old not in s: raise SystemExit('abstract zh anchor missing')
s=s.replace(old,new,1)
old='Literature-derived elemental composition records can help prioritize candidates for high-entropy hydrogen-evolution electrocatalysts, but raw co-occurrence and cosine similarity may confound pair association with the research popularity of individual elements.'
new='We first use a large language model (LLM) to extract catalyst elemental compositions from titles and abstracts of HER papers and normalize the outputs into element sets and binary indicators. These literature-derived composition records can help prioritize candidates for high-entropy hydrogen-evolution electrocatalysts, but raw co-occurrence and cosine similarity may confound pair association with the research popularity of individual elements.'
if old not in s: raise SystemExit('abstract en anchor missing')
s=s.replace(old,new,1)
old='Jiao 等提出的 CarbonCat-LLMs 框架将大语言模型辅助的信息抽取与元素上下文嵌入结合，并以余弦相似度评估元素之间的文献关联，再聚合元素对得分以排序多元素催化剂候选[3]。这种思路为大规模候选排序提供了可行范式。然而，文献共现同时受元素本身研究热度影响。'
new='Jiao 等提出的 CarbonCat-LLMs 框架将大语言模型辅助的信息抽取与元素上下文嵌入结合，并以余弦相似度评估元素之间的文献关联，再聚合元素对得分以排序多元素催化剂候选[3]。本研究沿用“从文献摘要得到结构化组成，再对多元素候选排序”的数据驱动主线，但将上游抽取结果作为组成记录，随后用统计背景和经验贝叶斯模型重新定义元素对分数。这种思路为大规模候选排序提供了可行范式。然而，文献共现同时受元素本身研究热度影响。'
if old not in s: raise SystemExit('intro anchor missing')
s=s.replace(old,new,1)
old='### 2.1 数据与元素矩阵\n\n输入为一份 HER 催化剂元素分析表，共 7,890 条记录、40 列，其中 27 列对应二值元素指示变量：20 种金属（Ni、Mo、Co、Fe、Ru、Pt、Cu、W、Ti、Pd、Mn、V、Zn、Rh、Au、Ce、Ag、Cr、Ir、Sn）和 7 种非金属（S、N、P、Se、B、Te、F）。一条观测是抽取表中的一个元素集合记录，不一定等于一篇独立论文。数据包含 7,464 个不同的非空 DOI，5 条 DOI 为空，另有 285 个 DOI 对应多条记录（共 706 条记录）；本研究按记录保留，不按 DOI 合并或去重。'
new='''### 2.1 文献摘要到结构化元素记录

本研究的输入不是直接从结构化材料数据库读取的组成标签，而是从 HER 文献摘要构建的元素记录。上游流程首先收集文献题名、摘要、年份和 DOI；随后将题名与摘要提交给 LLM，请其识别与催化剂组成相关的元素，并输出规范化的元素符号列表。LLM 抽取的对象是催化剂元素组成，而不是电解液、基底、表征仪器或其他实验条件中的元素。抽取结果同时保留词表外元素，以便追溯；后续建模只保留预先确定的 27 种元素。

在数据表中，该流程对应以下字段：`完整抽取元素_含词表外` 保存抽取到的完整元素集合，`词表外元素_不入X` 标记不进入模型词表的元素，`建模元素合集` 保存过滤后的元素集合，`建模金属数`、`建模非金属数` 和 27 个 `元素_*` 字段分别用于记录组成计数和二值矩阵。也就是说，LLM 负责把非结构化摘要转成候选组成记录，元素词表过滤、金属/非金属划分、二值编码、共现计数和后续统计评分由确定性程序完成。

摘要与记录的关联主要通过 DOI 完成：7,890 条最终记录中有 7,885 条通过 DOI 匹配摘要，另有 5 条采用题名匹配并标记为“需人工核对”。合并后的摘要字段在当前数据表中均非空。该步骤产生的 7,890 条“抽取元素集合记录”是本文后续模型的观测单位；一条记录不一定等于一篇独立论文。

当前工程包保存了最终抽取表及其字段，但没有完整保存 LLM 的模型名称和版本、系统提示词、示例提示、结构化输出约束以及独立人工标注的精确率/召回率审计。因此，本文把 LLM 抽取视为数据生成环节，并在可复现性与局限性中明确这一证据缺口；投稿前应补充抽取提示、模型版本、人工复核方案和错误分析。

### 2.2 数据与元素矩阵

输入为上述 HER 催化剂元素分析表，共 7,890 条记录、40 列，其中 27 列对应二值元素指示变量：20 种金属（Ni、Mo、Co、Fe、Ru、Pt、Cu、W、Ti、Pd、Mn、V、Zn、Rh、Au、Ce、Ag、Cr、Ir、Sn）和 7 种非金属（S、N、P、Se、B、Te、F）。数据包含 7,464 个不同的非空 DOI，5 条 DOI 为空，另有 285 个 DOI 对应多条记录（共 706 条记录）；本研究按记录保留，不按 DOI 合并或去重。'''
if old not in s: raise SystemExit('method anchor missing')
s=s.replace(old,new,1)
# Existing headings 2.2 onward need shift to preserve hierarchy after inserting a new 2.2.
s=s.replace('### 2.2 背景期望','### 2.3 背景期望',1)
s=s.replace('#### 2.2.1 简单独立背景','#### 2.3.1 简单独立背景',1)
s=s.replace('#### 2.2.2 分块 BiCM 背景','#### 2.3.2 分块 BiCM 背景',1)
s=s.replace('### 2.3 Gamma–Poisson 经验贝叶斯收缩','### 2.4 Gamma–Poisson 经验贝叶斯收缩',1)
s=s.replace('### 2.4 五元素候选分数与任务定义','### 2.5 五元素候选分数与任务定义',1)
s=s.replace('### 2.5 验证设计与评价指标','### 2.6 验证设计与评价指标',1)
s=s.replace('### 2.6 基线、消融与实现','### 2.7 基线、消融与实现',1)
# Update internal section references affected by the inserted subsection.
s=s.replace('第 3.2 节','第 3.3 节') if False else s
old='数据表记录的年度趋势与元素使用分布。图形源自现有项目绘图结果；数据集的检索和抽取流程仍需作者补充。'
new='数据表记录的年度趋势与元素使用分布。图形源自现有项目绘图结果；LLM 抽取的模型版本、提示词和人工复核方案见第 2.1 节的待补信息。'
s=s.replace(old,new,1)
old='第三，数据抽取过程、覆盖范围、元素识别误差和人工复核情况尚未形成可随稿复现的文档。输入数据的原始来源、检索式、纳入排除规则和使用许可需作者补充。词表只含预设的 27 种元素，无法评价范围之外的成分。'
new='第三，上游 LLM 抽取是本研究的关键数据生成环节，但当前工程包没有保存模型名称和版本、完整提示词、示例提示、结构化输出约束，也没有独立人工标注集来估计元素识别的精确率和召回率。因此，本文不能把 7,890 条记录视为无误标签；抽取错误可能改变元素频次和共现计数，并进一步影响 BiCM 背景与经验贝叶斯分数。输入数据的原始来源、检索式、纳入排除规则、LLM 抽取配置、人工复核方案和使用许可需在投稿前补齐。词表只含预设的 27 种元素，无法评价范围之外的成分。'
if old not in s: raise SystemExit('limitation anchor missing')
s=s.replace(old,new,1)
old='因此，该方法目前适合作为文献证据层面的元素组合优先级排序工具。它不能单独证明候选的 HER 活性、稳定性、合成可行性或成本优势。后续工作需要补充可审计的数据抽取流程、性能或合成标签、更多强基线，以及按论文簇重抽样的不确定性分析，再讨论面向实验决策的效用。'
new='因此，该方法目前适合作为文献证据层面的元素组合优先级排序工具。它不能单独证明候选的 HER 活性、稳定性、合成可行性或成本优势。后续工作需要补充可审计的 LLM 抽取流程和人工质量审计、性能或合成标签、更多强基线，以及按论文簇重抽样的不确定性分析，再讨论面向实验决策的效用。'
s=s.replace(old,new,1)
p.write_text(s,encoding='utf-8')
print('updated',p,'bytes',p.stat().st_size)
