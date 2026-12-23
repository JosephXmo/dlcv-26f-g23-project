# 胸片冻结表征识别左室射血分数降低：MIMIC-IV-Echo 标签的探索性分析

> **⚠️ 状态：Provisional — on-file, CI validity under review（2026-12-23 起）**
>
> 本文档下方的数值均来自 2026-12-21 旧版评估脚本（`eval_lvef.py` v1）。CodeBuddy 核验与代码复查确认旧脚本存在两处方法问题：(1) 在 5 折患者分组 CV 划折前就在全训练集上拟合了 `StandardScaler`（CV 调参阶段的缩放泄漏，但测试集未参与 scaler 拟合）；(2) 患者级 bootstrap 用 `keep = w > 0` 只保留被抽中患者而丢弃重复抽样次数。因此，**「四编码器 95% CI 全部不含 0」暂时不能作为确证结论引用**。
>
> 修正版 `lvef/eval_lvef.py` v2（折内 fit scaler、簇次数作为 `sample_weight` 的 2,000 次配对 bootstrap、重选 C、seed 42）与 8 个合成单测已就绪（CPU 即可用缓存嵌入重跑，命令见 `lvef/README.md`）。**预先登记的决策规则**：重跑后 4 个编码器的 ΔAP 与 ΔAUROC 区间仍全部不含 0 → 保留为第三级并更新本文；若 DeiT/Vim（或任一编码器）跨零 → 降为「探索性/功效不足」，A1 主图移入敏感性/附图，主故事收缩为「当前所见 vs 未来事件」两层，本文相应重写。重跑 JSON 回填前，下方数字仅作 on-file 历史记录保留。

**一句话 finding（on-file 旧结果，CI 有效性复核中，provisional）**：四个冻结胸片编码器（NIH/ImageNet DenseNet121、DeiT-Tiny、Vim-Tiny）均能在 AP/PA 投照位之上识别同次住院的超声心动图左室射血分数 ≤40%（LVEF ≤40%）；测试集 190 人 / 47 阳性，ΔAP +0.087 至 +0.125、ΔAUROC +0.081 至 +0.165，四项 95% CI 全部不含 0。与 48 小时病房预后增量的阴性结果不同，这是心功能识别上的稳定阳性信号（探索性）。

## 1. 数据与配对

- 胸片：Symile-MIMIC 1.0.0 官方拆分（train 10,000 / val 750 / test 464 张检索正配对图）；四编码器嵌入为全量抽取（11,214 张）。与既有 ward 缓存核对一致（数值级差异）。
- 标签：MIMIC-IV-Echo 1.0.1 `structured-measurement.csv.gz`，取 `measurement_description == "Left Ventricle - Ejection Fraction"` 的数值结果（`result`）。
- 配对：同患者、`measurement_datetime` 落在本次住院 `[admittime, dischtime]` 内，取距本次 CXR 最近的一条；同一住院多条取最邻近者。放射时间与超声时间中位差 −1.5 h（5–95% 分位 −45 至 +152 h）。
- 入组（按原拆分，未重新划分患者）：

| split | 住院数 | LVEF≤40% 阳性 | 阳性率 | 独立患者 |
|---|---:|---:|---:|---:|
| train | 4,434 | 1,089 | 24.6% | 4,051 |
| val | 335 | 70 | 20.9% | 333 |
| test | 190 | 47 | 24.7% | 189 |

（Symile 受试者中 7,197 人在全时段有 LVEF 记录；同次住院匹配后覆盖上述样本。未匹配者在本分析中排除，仅用于诊断性/心功能分析。）

## 2. 方法

- 模型：L2 逻辑回归。基线 = 仅 AP/PA 投照位（one-hot）；比较臂 = 投照位 + 冻结嵌入（NIH、ImageNet、DeiT、Vim，嵌入在训练子集上标准化）。
- 防泄漏与选参：训练集内 5 折患者分组 StratifiedGroupKFold（seed 42）按平均 AP 选 C ∈ {0.0001, 0.001, 0.01, 0.1, 1}；验证集仅检查；**测试集只评一次**。
- 指标：AP、AUROC、Brier；Δ 为与投照位基线的配对差，2,000 次患者级配对 bootstrap（seed 42）的百分位 95% CI。附表不含多重比较校正。
- 敏感性终点：LVEF ≤50%（同次住院，69/190 测试阳性）。

## 3. 主结果（测试集 190 人 / 47 例 LVEF≤40%，患病率 24.7%）

| 模型 | 验证 AP / AUROC | 测试 AP | 测试 AUROC | ΔAP [95% CI] | ΔAUROC [95% CI] |
|---|---|---:|---:|---|---|
| 仅投照位（基线） | 0.220 / 0.532 | 0.264 | 0.542 | — | — |
| + NIH DenseNet121 | 0.298 / 0.598 | 0.375 | **0.707** | +0.111 [+0.066, +0.188] | +0.165 [+0.104, +0.226] |
| + ImageNet DenseNet121 | 0.357 / 0.655 | **0.389** | 0.670 | +0.125 [+0.060, +0.227] | +0.128 [+0.057, +0.198] |
| + DeiT-Tiny | 0.236 / 0.562 | 0.351 | 0.622 | +0.087 [+0.027, +0.190] | +0.081 [+0.004, +0.160] |
| + Vim-Tiny | 0.334 / 0.582 | 0.357 | 0.623 | +0.093 [+0.028, +0.183] | +0.081 [+0.005, +0.158] |

- 四编码器相对投照位的 ΔAP、ΔAUROC 区间均不含 0；验证方向一致。
- 预测概率与连续 LVEF 呈负相关（Spearman：NIH −0.21，ImageNet −0.16，DeiT −0.09，Vim −0.07）。
- 敏感性终点（LVEF ≤50%，69 阳性，36.3%）：方向仍正但更弱：ImageNet 测试 AP 0.472 / AUROC 0.626（ΔAP +0.087 [+0.025, +0.168]，ΔAUROC +0.082 [+0.016, +0.148]）；Vim ΔAP +0.068 [+0.010, +0.150]（ΔAUROC 区间含 0）；NIH 与 DeiT 区间含 0。
- Brier（LVEF≤40%）：投照位 0.184；各编码器 0.171–0.183。
- 评估协议与 48h 病房风险实验相同（train CV 选参、val 检查、test 单次）；但本分析为新增终点、测试集影像此前用于他终点（标签未用于选参），属探索性。

## 4. 边界与局限

- **同期识别，非前瞻预测**：超声与 CXR 同次住院（中位 −1.5 h），不是"看胸片预测之后才发生的 LVEF"；未做时间外/前瞻验证。
- **超声开单选择**：只有被临床开具超声心动图的住院有标签（190/464 测试住院、4,434/10,000 训练），存在适应证偏倚；结果仅代表该子集。
- **对照仅投照位**：因 ward 队列中同时具备检验、ECG 与 LVEF 标签的测试例仅 66（12 阳性），无法用"检验+ECG+投照位"做稳定增量比较；因此这一 finding 只说明"超出投照位"，未说明"超出完整结构化临床模型"。
- **流行病学/临床**：单中心回顾式；LVEF 来自结构化测量表（非研究者复核）；AUROC 0.62–0.71 为中等，不可当诊断工具或因果声明。
- 未校正多重比较；四编码器为主设定，按报告规范一并给出。

## 5. 代码与复现

代码在 `lvef/`（见 `lvef/README.md`），聚合结果在 `lvef/results/`：

- `lvef/build_lvef_cache.py`：流式扫描 `structured-measurement.csv.gz`，保存 Symile 受试者的 LVEF 行（私有缓存）。
- `lvef/build_lvef_labels.py`：住院-超声时间匹配、生成标签与覆盖计数。
- `lvef/extract_full.py`（NIH/ImageNet/DeiT）、`lvef/extract_vim.py`（Vim，需 py310 + Mamba/Causal-Conv1d 依赖）：从 `data_npy` 抽取 11,214 张图像嵌入（GPU，约 7 分钟 + Vim 单独一轮）。
- `lvef/qa_lvef.py`：与既有缓存嵌入的一致性检查。
- `lvef/eval_lvef.py`（v2）：主评估（`python3 -B lvef/eval_lvef.py lvef_in 40 --out-dir <私有run目录> --bootstrap 2000`）与敏感性（`lvef_in 50` 同理），默认在 `--out-dir` 写出 `lvef_in_le40.aggregate.json` / `lvef_in_le50.aggregate.json` 聚合 JSON（CPU 即可运行，不重新提特征）。
- 产物：`lvef/results/lvef_in_le40.aggregate.json`、`lvef/results/lvef_in_le50.aggregate.json`（均仅聚合，无患者级数据）。

私有运行副本（含患者级中间嵌入、标签）位于 `/home/jukie/.private/cxr-ward-risk/lvef-pilot-20261221T090243Z/`（目录 700，文件 600），未随仓库共享。

## 6. 稿件位置

`manuscript.tex` 已加入：摘要一句、引言一句、Methods `Echocardiographic Ejection Fraction Analysis`、Results `Frozen Encoders Identified a Reduced Left Ventricular Ejection Fraction`（含 Table~`tab:lvef`，位于表区）、Discussion 一段、Limitations 三句、Conclusions 增改、参考文献 13（MIMIC-IV-Echo）。
