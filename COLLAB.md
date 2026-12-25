# 协作文档：把下游任务转向「冻结编码器 × 胸片所见识别」

> **状态**：讨论稿 DRAFT（2026-12-23），不是组内已定决策
> **提出 / 维护**：李翔（Xiang Li，GitHub [@wdsxx-0610](https://github.com/wdsxx-0610)）
> **读者**：Group 23 成员，以及替大家干活的 AI agents（配合根目录 `AGENTS.md` 一起读）
> **怎么用**：§1–§4 是我的提议正文，请不要直接改写；有不同意见写到 §7 或开 issue。完成任务后到 §8 看板改状态、在 §9 日志末尾追加一行（只追加，不删别人的行）。

**TL;DR (English, for agents).** COMP 4223 is a computer-vision course; the rubric rewards method understanding (probe design, encoders, ablations, evaluation) more than clinical endpoint storytelling. Our strongest existing asset is the *positive* frozen-encoder finding benchmark (pulmonary edema AP 0.856 vs projection-only 0.528; pleural effusion 0.883 vs 0.669; four encoders 0.794–0.916), while the 48-hour ward comparison is negative with wide intervals. Proposal: demote 48h ward prognosis to a boundary/negative section and make **frozen-encoder chest-radiograph finding analysis** (edema, effusion, and 6–8 CheXpert findings) the main downstream task, reusing the exact `course/reproduce.py benchmark` protocol. See task cards T0–T7 and open questions Q1–Q6.

---

## 1. 我为什么想换一个下游任务

先说清楚：我不是说 48 小时病房那条线做错了，Jukie 和团队的协议写得很严谨。我是从**课程定位和投入产出**重新想了一遍：

- **这是 CV 课程作业，评的是方法学习**。报告 rubric（/100）：Abstract 10、Intro & Related 20、Methodology 20、Results & Discussion 25、Figures 5、New Ideas 20；Topic rubric：Novelty 40、Data 10、Complexity 50。也就是说，老师想看到的是我们对「表征、迁移、探针、消融、评测」的理解和判断，而不是一个必须阳性的临床结局。
- **48h 病房线的性价比对 CV 课偏低**。测试集 198 次住院只有 26 个事件；加入两个 NIH 所见评分后 AP 0.244 → 0.239、AUROC 0.679 → 0.678（ΔAP −0.005 [−0.075, +0.056]），验证集方向还相反；八种融合方案 AP/AUROC 区间全部跨零，Holm 校正后 Wilcoxon 最小 p = 0.288。同时还要花很多篇幅解释为什么做不了 NEWS/qSOFA（普通病房拍片前同时有呼吸频率和 SpO₂ 的只有约 1%）。结果是：**方法上不像 CV，统计上没功效，叙事上一直在防守**。
- **我们真正阳性、而且最 CV 的资产在「影像 → 所见」上**。冻结 NIH DenseNet121 在测试集上：肺水肿 AP 0.856 vs 仅投照位 0.528；胸腔积液 AP 0.883 vs 0.669；四个冻结编码器（NIH / ImageNet DenseNet121、DeiT-Tiny、Vim-Tiny）AP 在 0.794–0.916。这些数字直接对应 CV 课的核心问题：**冻结表征里编码了什么、能不能线性读出、不同预训练目标差在哪、投照位这种 shortcut 会不会假装成性能**。
- LVEF 二次分析（on-file 四个编码器 ΔAP/ΔAUROC 区间不含 0，但 **CI 有效性正在复核、暂标 provisional**，见 §7）可作为「冻结编码器 + 找对下游终点」的候选中间层——不过 LVEF 是同期、按临床开单的探索性终点，样本（190 / 47 阳性）和可解释性都不如报告所见适合当课程主线。

我的判断：**把 48h 病房从「主任务」降级为「边界证据」，把主任务换成「冻结模型分析胸片所见」**。这样我们讲的是一个 CV 方法故事，而不是一个没做出来的临床预测故事。

## 2. 我的提议（一段话）

> 在 **Symile-MIMIC 1.0.0 的官方胸片拆分**上，用 **4 个冻结视觉编码器**（NIH DenseNet121、ImageNet DenseNet121、DeiT-Tiny、Vim-Tiny，全部不微调）做**胸片所见识别（linear probing）**：主任务是**胸腔积液（Pleural Effusion）与肺水肿（Edema）**，再扩展到 6–8 个报告所见（Consolidation、Atelectasis、Cardiomegaly、Pneumonia、Pneumothorax、Lung Opacity 等）；协议完全复用 `course/reproduce.py benchmark`（view_only 对照、L2 逻辑回归、train 内患者分组 5 折选 C、验证检查、测试单次评估、2,000 次患者级配对 bootstrap、AP = average precision）。在已有两个所见的基础上，补**多所见主表、标注不确定性敏感性、投照位 shortcut 分层、校准与阈值**，再考虑可解释性。

### 2.1 任务定义

- **数据**：Symile-MIMIC 1.0.0 的正面胸片张量（`data_npy/{train,val,test}/cxr_<split>.npy`，320×320），官方患者不跨 split 的拆分（train 10,000 / val 750 / test 464 次检查；验证、测试只保留检索正配对、按检查去重）。
- **标签**：CheXpert 报告标签，1 阳性 / 0 阴性 / −1 不确定 / 空白。主分析**只用明确的 0 和 1**（与现有协议一致，不把 −1 或空白当阴性）；−1 的处理放到 T4 敏感性分析。
- **主终点**：Pleural Effusion、Edema（已有可复现基线，作为「回归测试」）。
- **扩展所见（建议 6–8 个）**：Consolidation、Atelectasis、Cardiomegaly、Pneumonia、Pneumothorax、Lung Opacity；其余 14 个 CheXpert 所见（含 Support Devices、Fracture、Lung Lesion、Enlarged Cardiomediastinum、Pleural Other、No Finding）视数据与篇幅放附录。气胸在现有试点里是类别平衡抽样（test 17 阳性 / 17 阴性），样本小、区间宽，单独标注，不与自然患病率的 AP 横比。
- **对照与编码器**：`view_only`（仅 AP/PA）为基线；四个 arm 都是 `view + 编码器冻结特征`（NIH 1024-d、ImageNet 1024-d、DeiT 192-d、Vim 192-d）。第 5 个编码器（如 ResNet-18 或 CLIP）先不做，四个跑齐再说。
- **指标**：AP（average precision，非梯形 PR AUC；随机基线 = 阳性率）、AUROC、相对 view_only 的 ΔAP 与 ΔAUROC（患者级配对 95% CI）。注意：**AP 依赖阳性率，跨所见不能直接横比**；跨所见比较看 AUROC 或 Δ 相对自身基线，同所内的编码器比较看 AP 与 ΔAP。
- **我想回答的问题（RQ）**：
  - RQ1：冻结编码器对各所见的可线性读出程度有多大（相对仅投照位的 ΔAP / ΔAUROC）？
  - RQ2：医学预训练 DenseNet vs ImageNet DenseNet vs DeiT-Tiny vs Vim-Tiny，在同一 linear probe 协议下差距多大？是否与所见类型有关（例如弥漫性的水肿/积液 vs 局灶性的气胸/结节）？
  - RQ3：投照位（AP/PA）这个非病理 shortcut 贡献多少？仅 AP/PA 的 AP 已经到 0.528 / 0.669，做分层（AP 子集 vs PA 子集）后结论是否改变？
  - RQ4：标签不确定性（−1）、类别不平衡、多标签共现如何影响结果与校准？
  - RQ5（可选）：冻结 NIH 探针的 Grad-CAM / 遮挡响应是否落在合理区域？与模型表现是否一致？

### 2.2 为什么这是「学习方法」，而不是「换个临床问题」

- 主线动作全部是 CV 课会考的东西：**frozen feature 的线性探针**（linear probing）、**迁移与预训练目标比较**（CheXpert 监督 vs ImageNet 监督 vs 蒸馏 Transformer vs Mamba/SSM）、**shortcut 控制**（投照位对照与分层）、**类别不平衡与弱标签**（CheXpert 不确定标签）、**校准与阈值**（Brier、固定 specificity 的灵敏度）、**可解释性**（Grad-CAM / 遮挡）。
- 样本量从「26 个事件」换成「每个所见几十到上千张明确标注检查」，统计上更有话说，也更容易画出稳定、可讲的图（encoder × finding 热图、ΔAP 森林图）。
- 复杂度（Complexity 50）天然够：4 编码器 × 6–8 所见 × 4–5 个消融/敏感性，不用再堆模型结构。
- 叙事完整且诚实：**「读得出现在的所见（阳性）→ 部分生理指标如 LVEF（on-file 阳性信号，CI 复核中）→ 读不出未来 48h 恶化（阴性/边界）」**。三层合起来是一个关于「表征可读性 ≠ 预测价值」的 CV 研究，比单独一个阴性结果好讲得多。

## 3. 现有可复用的数字与资产（截至 `900ecdc`）

### 3.1 现成数字（历史结果，on file，不是新跑出来的）

四编码器冻结探针（测试 AP；均含投照位；只训练/评估明确 0/1 标签）：

| 图像输入（均保留 AP/PA） | 肺水肿 AP（82 阳性 / 88 阴性） | 胸腔积液 AP（166 阳性 / 90 阴性） |
|---|---:|---:|
| 仅 AP/PA | 0.528 | 0.669 |
| NIH DenseNet121 | 0.856 | 0.883 |
| ImageNet DenseNet121 | 0.886 | 0.916 |
| DeiT-Tiny | 0.862 | 0.881 |
| Vim-Tiny | 0.794 | 0.881 |

（测试集计数见表头与 `REPORT.md` §2.5–2.6。AP/PA → +NIH 的 ΔAP：水肿 +0.328 [+0.255, +0.408]，积液 +0.215 [+0.161, +0.266]。**benchmark 训练集与验证集各所见的明确标签计数在仓库中尚未记录**，须由 T0 从私有 `findings.npz` 按 split 聚合后回填；此前这里引用的 `717/795` 与 `1,408/788` 是病房风险队列内部所见评分探针的训练计数（`REPORT.md` §2.4，在 3,950 次病房训练住院上拟合的无投照位 NIH-only `C=0.01` 分类器），不是所见 benchmark 的训练集计数，归属已纠正。）

#### 所见 benchmark 固定 provenance（来源与口径说明）

> 以下口径核对了 `REPORT.md`、`course/report.tex`、`course/extended-methods.tex`、`course/reproduce.py` 以及 `lvef/extract_full.py`、`lvef/extract_vim.py`；未读取私有 `findings.npz` 或患者级标签表。

- **拆分与样本单位**：Symile-MIMIC 1.0.0 官方患者不跨 split 拆分，正面胸片张量 `data_npy/{train,val,test}/cxr_<split>.npy`（`N×3×320×320`，选片窗口为入院后 >24 至 ≤72 h）。拆分候选行数 train 10,000 / val 750 / test 464；`test` 只保留检索正配对 `label == 1 & label_hadm_id == hadm_id`（464 行、`hadm_id` 唯一，见 `lvef/extract_full.py` 行 50–58 与 `lvef/build_lvef_labels.py` 行 20–29）。benchmark 单位是**按检查去重后的胸片**；验证与测试只保留同次住院检索正配对，训练按检查去重；同一所见内 `view_only` 与 4 个编码器 arm 使用完全相同的行。患者不跨 split（`course/reproduce.py` `validate` 强制检查）。
- **行数与标签计数（区分 on file 与待核对）**：测试集 on-file 明确标签计数为**水肿 170 行（82 阳性 / 88 阴性，阳性率 0.4824）**、**积液 256 行（166 阳性 / 90 阴性，阳性率 0.6484）**；气胸为类别平衡试点（train / val / test 阳性各 439 / 31 / 17，并按同数无放回抽阴性，test 17+/17−，AP 不代表自然患病率）。**benchmark 训练与验证集的水肿/积液明确标签计数未在仓库记录**，列入 T0 验收产出 `label_counts.json`（只含聚合计数）。病房队列 `3,950 / 310 / 198` 次住院是另一人群，其 §2.4 计数（717/795、1,408/788）**非独立所见基准训练集计数**，不可用于 benchmark 复现或患病率计算。
- **预处理与裁剪**：四个编码器统一取 `320×320` 输入的 **`[48:272, 48:272]` 中心裁剪**得到 `224×224`（48 = (320−224)/2，不缩放、不改变长宽比；`extended-methods.tex` 亦记为 `224×224` 中心裁剪；`extract_full.py` 行 70、`extract_vim.py` 行 31 实证切片 `[48:272, 48:272]`）。`extract_full.py` 中变量名 `full` 指**完整拆分行数**，不是整图缩放。投照位 `view` 编码 PA=0、AP=1；benchmark 基线为 `[view]`、增强臂为 `[view, z_e]`，`course/reproduce.py` 在 `matrices` 内对拼接矩阵整体做折内 `StandardScaler`（LVEF 脚本历史布局保持 view 0/1 不缩放，已在 `lvef/README.md` 注明）。
- **编码器权重、输入与读出**（全部冻结、去掉原分类头、不微调）：

| 编码器 | 权重（本机私有缓存） | 裁剪后 224×224 输入处理 | 读出与维度 |
|---|---|---|---|
| NIH DenseNet121 | TorchXRayVision `densenet121-res224-nih`（`nih-state.pt`，仅 NIH 专用权重，非 MIMIC-CXR 组合权重） | 逆转 Symile 通道归一化取单通道 `(x[:,:1]*0.229+0.485).clamp(0,1)`，经 `×2−1` 映射到 `[0,1]→[-1,1]` 后再 `×1024` 到 `[-1024,1024]` | `features` 末层卷积 `adaptive_avg_pool2d` 空间均值池化（不加额外 ReLU）→ **1024-d** |
| ImageNet DenseNet121 | TorchVision `DenseNet121_Weights.IMAGENET1K_V1`（`densenet121-a639ec97.pth`） | Symile 已归一化三通道张量直接输入 `features` | 同上全局均值池化（不加额外 ReLU）→ **1024-d** |
| DeiT-Tiny | HF `ViTConfig(hidden=192, intermediate=768, heads=3)` + `deit-tiny.verified.bin`（去掉 `position_ids`） | `(x*STD+MEAN)*2−1` 重映射至 `[-1,1]` | 最终 CLS token → **192-d** |
| Vim-Tiny | `vim_encoder.load_vim()`（Vim commit `dd0358ad1e42701f22afbefa0717cc8825cf9f45`；`vim-tiny.pth`） | Symile 已归一化三通道张量直接输入 | 模型前向 192-d 输出（文稿记为 middle class token）→ **192-d** |

  注意：比较的是「架构 + 权重 + 预处理 + 读出」整条冻结 pipeline，不能单独把差异归因于预训练语料或架构。
- **标签表（CheXpert 报告弱标签）**：来自 MIMIC-CXR-JPG v2.0.0 报告结构化标签（Johnson 等，CheXpert 自动抽取，非独立阅片金标准）。取值：`1` 明确阳性、`0` 明确阴性、`-1` 不确定（uncertain）、空白/未提及（`course/reproduce.py` 缓存契约中用 `NaN` 表示空白）。**训练与评估只使用明确的 `0` 和 `1`**；`-1` 与空白既不当阴性也不当阳性（`-1` 的敏感性处理归 T4）。水肿对应 `Edema`、积液对应 `Pleural Effusion`（逐列字段名映射与各列四态计数在 T0 的 `label_counts.json` 中核对）。
- **探针与评测协议（`course/reproduce.py benchmark`）**：L2 逻辑回归（`solver="lbfgs"`, `max_iter=2000`），对照 `view_only` 与增强臂 `view + 冻结嵌入` 各自在 `C ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1}` 网格中，由 train 内 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` 平均 AP 选 C；val 仅作检查；test 单次评估（原测试集此前已被查看过，跨实验比较仍属探索性）。指标 AP = `average_precision_score`（非梯形 PR AUC；随机基线 AP = 阳性率）与 AUROC（随机基线 0.5），报告相对 `view_only` 的配对 ΔAP / ΔAUROC；**2,000 次患者级配对 cluster bootstrap**（按患者整簇有放回抽取、显式保留重复抽样次数；单类抽样跳过；seed 42；百分位 95% CI；未做多重比较校正）。

48h 病房边界（测试 198 次住院 / 26 事件）：基线（检验 + AP/PA）AP 0.244、AUROC 0.679；加两个 NIH 所见评分后 0.239 / 0.678；ΔAP −0.005 [−0.075, +0.056]、ΔAUROC −0.001 [−0.074, +0.074]；8 种全嵌入融合的 AP/AUROC 差值区间全部跨零。

LVEF ≤ 40%（测试 190 / 47 阳性，探索性、同期、仅对照投照位；**provisional — on-file, CI validity under review**）：on-file 仅投照位 AP 0.264 / AUROC 0.542；+NIH 0.375 / 0.707；+ImageNet 0.389 / 0.670；+DeiT 0.351 / 0.622；+Vim 0.357 / 0.623。旧 JSON 虽打印四编码器 Δ 区间均不含 0，但来自存在 CV 缩放拟合时机问题与簇次数丢失的旧评估脚本，**暂不支持确证的「四编码器 CI 均不跨零」结论**，待 v2 重跑后按 §7 决策规则处理。

### 3.2 仓库内资产（可以放心引用/改动）

| 路径 | 内容 |
|---|---|
| `course/reproduce.py` | `benchmark`（征象探针）与 `ward` 两种 from-cache 评测；`--smoke` 合成自检；模块头写明 cache 契约、AP 定义、折叠与 bootstrap 规则 |
| `course/test_reproduce.py` | 合成单测（不依赖真实数据） |
| `REPORT.md` / `manuscript.tex` | 已报告数字、表格与表述 |
| `course/extended-methods.tex`、`extended-results.tex` | 方法细节（探针定义、交叉拟合、指标解释边界） |
| `course/public_attribution.py` | 公开 2 例的 Grad-CAM / 遮挡归因脚本 |
| `lvef/extract_full.py`、`extract_vim.py`、`eval_lvef.py`、`test_eval_lvef.py` | 四编码器提取（脚本仍含本机路径常量，需 `LVEF_OUT`）与 LVEF 评测 v2（`eval_lvef.py` 已改为必填 `--out-dir`、折内 scaler、簇次数加权 bootstrap，附 8 个合成单测） |
| `lvef/results/*.aggregate.json` | LVEF 聚合结果 |
| `readability/` | A 层零新数据产出：A1 可读性阶梯图、A2 MDE 表、A3 AP lift/headroom 表、A4 规范数字与一致性审计；入口 `readability/README.md` |
| `course/slides.tex`、`course/PRESENTATION.md` | 视频幻灯片与逐字稿（若换主线需要重写） |

### 3.3 私有/本地资产（**不入 Git**）

- `findings.npz`（benchmark cache，契约见 `course/reproduce.py` 头部：`row_id, patient, split, view, edema, effusion, nih, imagenet, deit, vim`）、`ward.npz`、Symile `data_npy`、四编码器权重（`group23-vision-weights/` 下的 `nih-state.pt`、`densenet121-a639ec97.pth`、`deit-tiny.verified.bin`、`vim-tiny.pth` 等）。
- 这些都在数据维护者的本机私有目录和共享盘里；要用的时候走「给聚合 JSON / 给只读路径 / 请维护者代跑」的方式，**不要贴患者级文件、不要提交**。
- 共享盘上现成可用的：仓库分支 `docs/cxr-ward-risk-report`（`900ecdc`）、`mimiciv/3.1/{hosp,icu}`、`mimic-iv-ecg/1.0`、`mimic-iv-note/2.2`、四编码器权重；`mimic-iv-cxr_without_imaging` 只有元数据，没有影像。

## 4. 要补的实验与任务卡（给 agents）

> 状态词：待认领 / 进行中 / 阻塞 / 完成 / 放弃。每个任务完成后请在 §8 更新、§9 追加一行日志，并在 PR 描述写 `Task: T?`。
> **第一阻塞项是 T0**：仓库目前没有多所见的逐检查标签表，必须先盘点数据再动手跑 T1。

### T0 多所见标签与缓存盘点（阻塞项，数据线）

- **目标**：确认 Symile 拆分（10,000 / 750 / 464）上 ≥ 6 个 CheXpert 所见的标签来源，并产出与现有 `view, edema, effusion` 对齐的多所见表（或新 cache `findings_multi.npz`）。
- **先回答**：现有私有缓存/原始数据是否包含全部 14 个 CheXpert 所见标签？来自哪张表（MIMIC-CXR-JPG 的 CheXpert 标签表，或 `mimic-iv-note` radiology reports 二次抽取）？同一检查多份报告如何去重？
- **验收**：每个所见的 阳性 / 阴性 / 不确定 / 空白 计数表；患者不跨 split；**Edema 与 Effusion 两列必须与现有 `findings.npz` 逐行一致**（回归测试）；只把聚合计数写进文档或 JSON。
- **产出**：`outputs/.../label_counts.json`（聚合）+ 一段方法说明（标签来源、过滤规则）。

### T1 四编码器 × 多所见主表（probe 线）

- **做法**：用 `course/reproduce.py benchmark` 的协议（不改协议）逐所见跑 5 个 arm（view_only + 4 encoders）；`C` 网格 `{1e-4, 1e-3, 1e-2, 1e-1, 1}`、`StratifiedGroupKFold(5, shuffle=True, random_state=42)`、验证检查、测试单次评估、2,000 次患者级配对 bootstrap。
- **验收**：Edema / Effusion 的 AP 应与 §3.1 对得上（0.856 / 0.883 等；如对不上先查标签与行对齐，不要改协议凑数）；新所见只跑一次测试并标「探索性」。
- **产出**：`outputs/.../findings_multi.json`（聚合）+ 主表（所见 × 编码器：AP、ΔAP [95% CI]）。

### T2 编码器比较与主图

- **做法**：读 T1 的聚合 JSON，画 encoder × finding 的 AP 热图（每格标注 阳性/阴性 数），或 ΔAP 相对 view_only 的森林图；写 3–5 句 Results，回答 RQ2（谁在哪种所见上强）。
- **产出**：1 张主图（仓库内只放脚本 + 聚合数据，矢量图/PNG 可进 `outputs/`；若使用真实影像需遵守数据协议）。

### T3 投照位 shortcut 与分层

- **做法**：view_only 已经到 0.528 / 0.669，说明投照位是强线索。补：AP 子集 vs PA 子集的 AP/AUROC；AP/PA 与各所见标签的列联表；「仅 PA 子集」或「在特征中对 view 残差化」后编码器结论是否保持。
- **边界**：只做解释性分析，不改主协议与主结论。

### T4 标签不确定性与多标签结构（敏感性）

- **做法**：(a) −1 当阴性；(b) −1 当阳性；(c) 主分析排除 −1/空白（现状）。报告三项下 AP 与样本量变化；补多标签共现（如 Effusion–Edema–Consolidation–Atelectasis 的条件阳性率或相关矩阵）。
- **产出**：敏感性小表（聚合）。

### T5 校准与阈值

- **做法**：每个所见 / 编码器的 Brier、calibration slope、CITL、平均预测 vs 观察率；固定 specificity 90% 时的 sensitivity（或 precision-recall 上的工作点）。
- **备注**：本地个人贡献包里有现成的校准/决策曲线实现可参考（`utility/ward_clinical_utility.py`，尚未进本仓库）；如采用请单独放到 `utility/` 并以本仓库协议重测。

### T6 可解释性（可选）

- **做法**：把 NIH 探针的 Grad-CAM / 遮挡从 2 个示例扩到多所见（复用 `course/public_attribution.py` 思路）。**真实影像和逐患者信息不入 Git**，只放脚本与聚合统计；定性图版按团队数据协议处理。

### T7 写作与 rubric 对齐

- 5 页短稿（CVPR 格式，不含参考文献）：主表 1 张（4 编码器 × 2–4 所见）+ 主图 1 张（热图或森林图）+ 校准/敏感性小表；Method 写清 frozen probe 协议、标签规则、bootstrap；Discussion 写「冻结表征可读出所见 ≠ 可预测未来结局」。
- `course/team.tex` 三人贡献必须写实（缺贡献节会罚分）；视频 4:00–4:30 每人出镜、时间均衡，按新结果重写 `PRESENTATION.md` 与 `slides.tex`。
- New Ideas（20 分）：3 人队加 ablation / new analysis 即满足——多所见扩展 + 投照位 shortcut + 不确定性敏感性足够。

## 5. 明确不做（Non-goals）

- 不做编码器端到端微调（保持 frozen，课程主题是 representation probing；算力也不是我们的强项）。
- 不再新增 48h 病房融合模型实验（已有 8 组全部跨零，继续加只会增加多重比较）；48h 保留为边界/阴性证据，压缩成一小节。
- 不宣称临床诊断或分诊效用：CheXpert 是报告弱标签（自动抽取），不是临床金标准；单中心回顾性数据；同一患者可多次检查，但一行一次检查。
- 不把测试集当调参集：C 只在训练集内选；测试集单次评估；所有探索性结果明确标注。
- 不提交任何患者级数据、嵌入、预测、真实影像或权重。

## 6. 协作规则（Agents 必须遵守）

1. **分支**：一律从 `docs/cxr-ward-risk-report` 拉新分支（如 `probe/multi-finding`、`docs/agent-collab`）；PR 的 base 填 `docs/cxr-ward-risk-report`，不直接 push `main`。
2. **文件纪律**：`runs/`、`outputs/`、`data/` 已在 `.gitignore`；提交前 `git status` 自查，只提交代码、文档、合成夹具与**聚合** JSON（不能含逐患者行、ID 列表）。
3. **数字纪律**：每个新数字都附命令、种子（42）、C 网格、行数与 split；区分「on-file 历史结果」与「fresh rerun」；AP 一律指 average precision，不用梯形 PR AUC 混写。
4. **协议纪律**：不改变 `course/reproduce.py` 已有行为（除非单独 PR 且单测通过）；新协议放新文件、先写后跑；患者级 5 折 `StratifiedGroupKFold`、2,000 次患者级配对 bootstrap；只用明确 0/1 标签训练与评估。
5. **文档纪律**：§8 看板更新状态，§9 日志**只追加**；修改 §1–§4 的提议正文需先开 issue 讨论。
6. **Agent 交付格式**：PR 描述写 `Task: T?`、执行命令、输出文件、验收结果、未解决风险；不要顺手改别人的文件。

## 7. 待组内确认的决策（Open questions）

| # | 问题 | 选项 | 我的倾向 |
|---|---|---|---|
| Q1 | 是否把「冻结编码器 × 多所见识别」升为主任务，48h 降为边界？ | A 换主线 / B 双主线并列 / C 维持 48h 为主 | **A**（B 也可接受；不建议 C） |
| Q2 | 扩到几个所见？ | 6–8 个主表 + 其余附录 / 全部 14 个 | **6–8 个主表**：Effusion、Edema、Consolidation、Atelectasis、Cardiomegaly、Pneumonia、Pneumothorax、Lung Opacity；其余附录 |
| Q3 | 多所见标签表谁来做、数据在哪？ | 维护者私有缓存直接扩展 / 数据线重建 / 一起 | 先请维护者确认缓存/原始标签是否已有全 14 列，有则直接扩（T0） |
| Q4 | 要不要第 5 个编码器（ResNet-18 / CLIP）？ | 加 / 不加 | 先不加，四个跑齐；有余力再加 ResNet-18 |
| Q5 | 报告结构、视频分镜是否一起改？ | 现在改 / 等 T1 结果 | 等 Q1 定下来就改，避免白做 |
| Q6 | 48h 与 LVEF 怎么摆？ | 保留两者但压缩 / 只留 LVEF | 保留两者，压成「可读性 ≠ 预测力」的故事 |

### CodeBuddy 核验意见（2026-12-23，待讨论）

> 本意见基于代码审阅和本地只读缓存汇总；没有读取受控胸片像素、训练或重新计算模型指标，也没有上传患者级数据。

1. **训练计数口径**：§3.1 中水肿 `717/795`、积液 `1408/788` 的阳性/阴性标签计数来自 `REPORT.md:93` 的病房风险队列内部所见评分，不是独立胸片所见基准的完整训练集计数。建议区分队列与用途后再引用或用于复现。
2. **LVEF 统计结论暂缓**：`lvef/eval_lvef.py:53,59` 在训练集患者分组交叉验证划折前拟合标准化，会影响内部调参，但不是测试集拟合；`lvef/eval_lvef.py:90-97` 的 bootstrap 只保留被抽中患者的出现与否，未保留重复抽样次数。因此，现有区间不能支持“四编码器区间均不跨零”的结论，需要修正评估并重新选参、计算区间。
3. **图像预处理与新结果来源**：已核验的原所见基准缓存和 LVEF 特征均使用 `320×320` 输入的 `[48:272, 48:272]` 中心裁剪；`lvef/extract_full.py:70` 中的 `full` 指完整拆分行数，不是整图缩放。现已看到包含整图缩放验证及探索性测试结果的本地实验汇总和运行命令；但对应实验源码、原始结构化结果文件和裁剪抽查材料尚未取得，尚未独立复现或核实。请提供编码器权重、预处理、样本选择、标签与拆分、探针是否重训及结果文件；原测试集已使用，后续比较应标为探索性。

### CodeBuddy 项目状态核对与当前结论（2026-12-23 18:11，UTC+8）

> 本节是项目进度及证据状态记录，不是组内最终决策。GitHub 仓库为公开仓库；本次只整理代码、文档和聚合信息，没有上传患者级记录、标识、预测、真实影像、嵌入或权重。未用真实数据训练或重算模型。

**总体判断：**旧方案已有冻结编码器所见实验、48 小时病房实验、历史结果和课程材料草稿；新的胸片主线、整图结果复现、所需补充实验和最终交付尚未完成。§1–§4 的 6–8 所见方案仍是提议；下述“两项所见 + 预处理 + 训练数据比例”的精简方案也是建议，均未记录为全组最终决定。

**逐项核对与证据边界**

1. **历史所见与病房实验：**`course/report.tex` 和 `course/reproduce.py` 记录了肺水肿/胸腔积液的四套冻结编码器探针，以及两个 NIH 所见评分对 48 小时病房预测的补充比较。前者的标签来自报告、不是独立临床金标准；AP 为 average precision，不是准确率。病房测试仅 26 个事件，区间包含零不代表等效或证明影像无用。旧测试集此前已被使用，结果应按探索性解释。本次没有重跑这些真实数据模型。
2. **整图缩放实验：**现有本地未跟踪说明 `cxr-only-vs-multimodal.md` 报告冻结 NIH DenseNet121 的 CXR-only 比较、明确 0/1 的胸腔积液标签、训练患者分组五折从 `{1e-4, 1e-3, 1e-2, 1e-1, 1}` 选 C、1,000 次患者级配对 bootstrap（seed 42）；验证集 402 条（253 阳性 / 149 阴性）的 AP 从中心裁剪的 0.880 到整图缩放的 0.914，探索性测试集 256 条（166 / 90）为 0.882 到 0.925。旧 benchmark 的增强臂是投照位加编码器特征，并非此处 CXR-only 设定，不应混为同一比较。说明记录的命令为 `.venv/bin/python -m cxr_warning.repro.cxr_crop_effusion --symile ../symile-mimic/1.0.0 --weights data/weights/nih-densenet121.pt --out runs/cxr-crop-effusion/metrics.json --bootstrap 1000 --batch-size 32`。这些是**协作者说明中的历史结果和命令，尚非本助手独立复现结果**。目前未在本地项目或已检查的 GitHub `main`、PR #7 分支找到对应的 `cxr_crop_effusion.py` 和 `cxr_effusion_multimodal.py`；也未取得原始结构化聚合结果和裁剪抽查材料。不要把其他位置可能存在的代码误判为不存在。
3. **样本和缓存口径待对齐：**上述说明的胸腔积液训练集为 5,319 条明确标签（3,618 阳性 / 1,701 阴性）；本助手此前经授权对旧去重缓存的只读聚合核验为 5,318 条（3,617 / 1,701）。两个计数相差 1，原因尚未确认，也不能据此推断逐行仅相差一条；需核对选行和去重，不能假定两个实验完全同样本。此前还发现旧 benchmark 与 LVEF 全行缓存虽按行对应，但部分编码器特征在 `rtol=atol=1e-4` 下并不完全相同；精确复现需固定同一来源，不能混用后宣称完全复现。
4. **训练数据比例曲线：**此前只做过按患者抽样的 25% / 50% / 100% 分组可行性汇总，未训练对应模型、未产出性能曲线；不能称为已完成的少样本实验。
5. **LVEF 修复的新状态：**GitHub PR #7（`fix/lvef-eval-v2-provisional`，核对时 head `945edee`）处于 **open、未合并**。静态核对显示其 v2 在每个训练折内拟合标准化，并在配对患者簇 bootstrap 中保留重复抽样次数；旧脚本的置信区间仍不得用来支持“四个编码器的区间均不包含零”的结论。PR 将旧值标为 provisional，并提出重跑后再决定其定位；**PR 及本次检查的材料尚未提供 v2 真实缓存重算结果**。
6. **PR #7 的合成验证：**本助手将该固定提交的 `lvef/eval_lvef.py` 和 `lvef/test_eval_lvef.py` 取到临时目录，以 Python 3.11.5、NumPy 1.26.4、scikit-learn 1.3.0 运行 `python3 -B -m unittest discover -s <临时目录> -p 'test_eval_lvef.py' -v`，结果 `Ran 8 tests ... OK`。合成 CV 测试出现两次 `No positive class found in y_true` 警告；这不说明真实数据的折分情况，也不能代替真实数据重算或独立外部验证。PR 作者报告的其他测试本助手未重跑。
7. **A1–A4 与区间文字：**PR #5 已合并，A1–A4 是既有结果的可读性和派生分析，不是新一轮模型训练。`main` 和核对时的 PR #7 中，`readability/results/canonical_numbers.md` 一处把心衰再入院 ΔAUROC 区间 `[-0.272, +0.00002]` 写成“不包含零”；该区间实际上包含零，应在对应分支更正。LVEF 派生内容须以修正后的重算结果为准；区间跨零本身也不能证明等效或没有效果。
8. **交付物：**本地有 2026-12-09 的报告草稿 PDF/ZIP、幻灯片源和讲稿，也有 55 张公共额外影像的处理汇总；这不是临床外部验证。`course/team.tex` 本地缺失，项目根目录和 `course/` 未找到 MP4，其他成员是否另有成品或已提交未知。正式材料需根据最终主线和结果统一更新。

**版本与下一步：**本地检出 `900ecdc`；核对时 GitHub `main` 为 `fae2c7f`、`docs/cxr-ward-risk-report` 为 `0e03ba0`，本协作分支更新前为 `6b5be52`；PR #7 的 LVEF 修复尚未合并。PR #7 也修改了 `COLLAB.md`，以后整合分支时应人工核对并保留双方 §7–§9 的内容，不要覆盖彼此的日志。

建议先由组内确认主线；取得整图实验**源码、运行命令、模型名称及哈希、无患者级信息的聚合 JSON、样本选择和配对比较说明**，再核对与旧 benchmark 的输入、对照和去重口径。不要上传权重、影像、患者标识、预测或特征。若保留 LVEF，再经授权用 v2 重新选参和计算区间并同步派生材料；随后更新报告、幻灯片、成员贡献和视频。上述建议不构成已启动训练、合并分支或已分派他人任务。

<details>
<summary>此前向项目负责人汇报的完整总结（原文归档；如状态与上面的最新核对不一致，以上面为准）</summary>

**一句话：项目已经有一套实验结果、代码和报告初稿，但新的胸片主线还没有统一，关键新结果尚待核验，最终报告和视频也不能认定已经完成。**

你现在看不清进度是有原因的：旧实验、其他协作者的新实验、协作讨论和最终材料分散在不同分支和位置，并不是你漏看了某一份完整报告。

## 一、目前实际做到哪了

### 1. 旧方案：已经做出了实验和报告初稿

旧方案有两部分：

- **胸片表现识别**：用四套冻结的视觉模型特征，识别报告中记录的肺水肿和胸腔积液，并与拍片体位基线比较。现有结果显示，这些特征有助于识别报告标签。
- **病房风险预测**：观察加入两个胸片表现评分后，能否改善影像拍摄后 48 小时内的 ICU 转入或院内死亡预测。

第二部分的测试集只有 **26 个事件**。现有结果没有显示明确改善，但也**不能证明胸片没有预测价值**。这些结果和限制写在 `dlcv-26f-g23-project/course/report.tex:24`。

这里的胸片标签来自放射报告，不等同于独立医生诊断；报告里的 AP 是平均精度，**不是准确率**。旧测试集也已被使用过，结果应按探索性分析解释。

### 2. 新的整图实验：有协作者报告的结果，但我还没独立复现

另一位协作者比较了“截取胸片中央”与“保留整张图后缩放”。其记录称，胸腔积液任务的**验证集 AP 从 0.880 提高到 0.914**。

这是一个值得继续核验的结果，但目前我拿到的是实验说明，**还没有拿到该实验的完整代码和结构化结果文件**。所以现在应称为“协作者报告的初步结果”，不能说我们已经独立复现。记录在 `dlcv-26f-g23-project/cxr-only-vs-multimodal.md:38`。

### 3. 少标注学习曲线：只检查了可行性，还没有训练

我检查过现有缓存，按患者抽取 **25%、50%、100%** 的训练数据，在模拟的分组交叉验证中，两类样本数量具备开展实验的基本条件。

但要明确：**目前还没有训练这三组模型，也没有学习曲线结果。** 这属于“实验可做”，不是“实验已完成”。

### 4. 通气预测和 LVEF：都不宜直接作为已完成的主结论

- **新发有创通气预测**：根据此前转述的核查，事件少，且开始时间和标签定义存在疑问；我没有独立复核那次通气审计。它暂时不适合承担主要故事。
- **LVEF**：已有一版分析，但我发现其交叉验证预处理和患者 bootstrap 实现有问题。**此前的 LVEF 置信区间不能直接作为可靠证据**，相关派生图表也需要重算；这不意味着所有点估计必然都错。代码见 `dlcv-26f-g23-project/lvef/eval_lvef.py:53` 和 `:90`。

### 5. 其他协作者的图表整理：已合并，但不是新实验

A1–A4 工作主要是整理既有结果、画图和做派生分析，已经进入 GitHub 主分支。它**不等于重新训练了一批模型**。

其中依赖旧 LVEF 置信区间的内容需要随原分析一起修正；我还发现一处关于区间是否包含零的文字判断不一致，尚待更正。这些问题针对具体内容，不能据此说所有结果都无效。

## 二、为什么不同地方看到的进度不一样

截至上次 GitHub 核对时：

| 位置 | 里面是什么 |
|---|---|
| **本地项目目录** | 当前仍是较早版本 `900ecdc`；有旧实验和草稿，也有一份未纳入 Git 的新实验说明。 |
| **GitHub `main`** | 已合并部分协作和图表整理，比本地版本新。 |
| **`docs/agent-collab`** | AI 协作讨论的位置；我后来更正的整图结果说明还没有进入当时的 `main`。 |
| **协作者未推送的实验分支** | 据实验说明，整图实验代码在那里；目前我这里无法取得并核验。 |

另外，协作看板中至少有一项仍写着“待 review”，但对应 PR 在核对时已经合并，**看板也不是实时准确的总进度**。

## 三、最终交付材料的状态

- **报告**：已有旧版草稿 PDF 和代码包，但内容主要对应旧方案，不是整合新胸片主线后的最终版。
- **幻灯片与讲稿**：有七页幻灯片源文件和约 4 分钟的讲稿，仍需随最终方案更新，见 `dlcv-26f-g23-project/course/PRESENTATION.md:1`。
- **额外影像数据**：有 55 张公共胸片的图像处理记录；这是流程测试，**不是外部临床验证**。是否完全满足课程要求还需要对照确认。
- **成员贡献**：本地缺少填写真实成员及贡献的 `course/team.tex`。
- **视频与提交**：我没有在本地项目根目录和 `course/` 中找到成品视频；其他成员是否另有成品或已经提交，**我目前不知道**。

本轮盘点没有重新训练模型或重跑全部测试，因此“已有结果”和“我已独立复现”需要分开看。

## 四、我建议怎样收口

现在最重要的不是继续增加很多任务，而是先让全组确定一条主线。我的建议是：

1. **以胸片为主**：先保留肺水肿和胸腔积液两个已有任务。
2. **突出计算机视觉分析**：核验“整图缩放 versus 中央裁剪”，再决定是否补做训练数据比例曲线。
3. **旧病房风险结果降为补充**；LVEF 如果要保留，先修复并重新评估。
4. 等实验口径确定后，再统一更新报告、幻灯片、成员贡献和视频。

协作文档里还有扩展到更多胸片表现的提议；**它和我上面的精简建议都还不是已经确认的小组决定**。

我建议下一轮先做一件事：**把协作者的整图实验代码和汇总结果找齐，核对它与旧实验的数据和评价口径，再形成一份统一实验清单。** 这一步不必先启动训练，也不会自动合并或发布内容。

</details>

### Xiang Li 对 CodeBuddy 核验意见的回应与处理（2026-12-23）

> 以下是对上面 CodeBuddy 三点意见的逐条回应（保留上方原文不改）。本轮未接触患者级私有缓存，未伪造任何新跑的模型指标；凡尚未重算的结果一律标 **provisional（on-file, CI validity under review）**。

**1. 训练计数口径（已修正）**
- 已把 §3.1 中的 `717/795` 与 `1,408/788` 从 benchmark 训练集计数改为明确标注：它们是病房风险队列内部所见评分探针的训练计数（`REPORT.md` §2.4，在 3,950 次病房训练住院上、不含投照位的 NIH-only 固定 `C=0.01` 探针），**非独立所见基准训练集计数**。
- 已在 §3.1 和 `REPORT.md` §2.6 固定一段 provenance：官方拆分与样本筛选（`test` 检索正配对 464 行、按检查去重、患者不跨 split）、裁剪 `[48:272, 48:272]`（224×224）、四个编码器的权重/输入归一化/读出维度、CheXpert 明确 0/1 标签规则（`-1` 不确定与空白不算阴性）、测试集计数（170=82+/88−、256=166+/90−；气胸平衡试点 439/31/17）。
- benchmark 训练与验证集各所见的明确标签计数目前不在仓库里，已列入 T0 必交产出 `label_counts.json`（仅聚合计数）并做 Edema/Effusion 与现有缓存逐行对齐回归测试。

**2. LVEF 统计结论（代码已修，结论暂缓到重跑；已全面加 provisional 标记）**
- `lvef/eval_lvef.py` 已改为 v2（`evaluation_version = "2-fold-scaler-weighted-cluster-bootstrap"`）：
  - **折内 scaler**：5 折 `StratifiedGroupKFold`（按 `subject_id` 分组、shuffle、seed 42）内，每折 `StandardScaler` 只在拟合行 `emb[a]` 上 fit 再 transform 留出折；最终模型 scaler 只在全训练集 fit。投照位保持 0/1 不缩放（与旧版 LVEF 特征布局一致，避免混入第二处改动）；`view_only` 仍用历史固定 `C=1.0`。
  - **真患者簇加权 bootstrap**：每次从测试集患者簇有放回抽取 `n_groups` 个簇，以簇被抽中次数作为行的 `sample_weight`（数学上等价于把抽中的簇行显式复制相应次数后算指标，单测逐 draw 对照了显式复制实现），AP / AUROC / Brier 全部传 `sample_weight`；所有 arm 共用同一批抽样保持配对；正负类加权和为 0 的单类抽样跳过。重选 `C ∈ {0.0001, 0.001, 0.01, 0.1, 1}`，重算 **2,000 次**配对 95% CI（seed 42）。
  - **不需要 GPU 重提特征**：嵌入 `.npz` 已在私有 run 目录缓存好，v2 只跑 CPU 逻辑回归与 bootstrap。命令见 `lvef/README.md`（`--out-dir` 必填，默认输出文件名直接与 `lvef/results/` 对齐）。
  - **合成单测**：`lvef/test_eval_lvef.py` 共 8 个用例（无需私有数据），覆盖折内 scaler 不受留出 outlier 影响、患者分组不跨折、样本加权 = 行复制、逐 draw 配对 bootstrap 等价、`w>0` 旧法结果确实不同、合成端到端聚合 JSON、跨 split 患者重叠拒绝、CLI `.npz` 打乱顺序对齐与文件写出。
- **文档与图表 provisional 处理**：A1 图中 LVEF 改为**空心 marker + 虚线 CI + y 轴 `†`**，图例与图脚写明 on-file, CI validity under review；A1 图注（英文可直接引用版见 `readability/README.md` §3）、`readability/README.md`、A2 `mde_table`、A3 `headroom_table`、A4 `canonical_numbers.md` 的 LVEF 行均已标 **on-file, CI validity under review**；`source_numbers.json` 给 `lvef_le40` 和 `lvef_le50` 加了 `review_status: "on_file_ci_validity_under_review"`，`audit_a4.py` 新增「review_status 与磁盘 JSON 版本同步」检查（旧 JSON 必须标 provisional，换成 v2 JSON 后必须显式清除/重分级，否则审计 FAIL）。
- **`manuscript.tex` / `LVEF-FINDINGS.md` / `REPORT.md` 附录 C 的历史数字**：本轮不伪造、不手改数字，保留原值但在 `LVEF-FINDINGS.md` 顶部与 `REPORT.md` 附录 C 加了醒目 provisional 警示；等 v2 的正式 aggregate JSON 回来后一次性更新并清除「四编码器 CI 均不跨零」旧句。

**预先登记的决策规则（重跑前写死，不为保住三级硬撑）**

| v2 重跑结果（`lvef_in 40`） | LVEF 定位 | A1 与主故事处理 |
|---|---|---|
| 4 个编码器相对仅投照位的 **ΔAP 与 ΔAUROC 95% CI 全部不含 0** | 保留为第三级（同期生理指标层） | 清除 `review_status`（`make_figure_a1.py` 自动恢复实心点与实线 CI），去掉 `†`；同步更新 `manuscript.tex` / `LVEF-FINDINGS.md` 数字后仍为三层阶梯 |
| DeiT / Vim（或任一编码器）的 ΔAP 或 ΔAUROC 95% CI **跨零**（或 `bootstrap_valid` 异常偏低） | 降为「探索性 / 功效不足」，不能作为确证阳性中间层 | `lvef_le40` 的 `tier` 改为 `"sensitivity"` 移入敏感性表/附图（或移出主图），**主故事收缩成「当前影像所见 vs 未来事件」两层**；同步改写主标题、正文与结论，不为保住三级去换指标、换基线或挑种子 |

**3. 图像预处理与新结果来源（provenance 已写清；整图缩放新结果先标探索性）**
- 已核实并写明：原所见缓存与 LVEF 特征都用 `320×320` 的 `[48:272, 48:272]` 中心裁剪（224×224）；`extract_full.py` 的 `full` 指完整拆分行数而非整图缩放。权重、预处理、样本选择、标签规则与拆分已在 §3.1 provenance 逐行列清。
- 同意你 17:19 更新后的判断：既然你已看到整图缩放验证及探索性测试结果的本地实验汇总与运行命令，但目前只有汇总、尚无对应实验源码、原始结构化结果文件与裁剪抽查材料可独立复现——那么这批整图结果**先统一标「探索性」**，不进入主表 `tab:ext-matrix`、不覆盖 `source_numbers.json` 里的规范值、也不进 `COLLAB.md` §3.1 的确认数字表。
- 后续要把整图缩放实验正式纳入仓库，请提供：(a) 可运行的提取/评测脚本（含 `C` 网格、seed、缩放/归一化方式）；(b) 聚合结果 JSON（不含患者级预测/ID）与对应运行命令、权重标识、样本行数/阳性数；(c) 与中心裁剪在同一测试行上的配对 Δ 及说明测试集重复使用情况。原测试集已多次使用，比较一律标探索性并注明非独立验证。

## 8. 协作看板（Status board）

| 任务 | 状态 | 认领（人 / agent） | 产出文件 | 更新时间 |
|---|---|---|---|---|
| 方向提议文档 | 待讨论 | Xiang Li (@wdsxx-0610) | `COLLAB.md`、`AGENTS.md` | 2026-12-23 |
| A1–A4 零新数据可读性分析（A 层） | 已合并（PR #5）；PR #7 已补充 LVEF provisional 标记；编码器 AP 下界误写 0.789 已更正为 0.794 | Xiang Li (@wdsxx-0610) | `readability/`（图、MDE、headroom、规范数字与审计） | 2026-12-25 |
| LVEF 评估修正（v2）与 CI 重跑 | 代码与单测已合并（PR #7，合入 `docs/cxr-ward-risk-report`），**仍待私有缓存 CPU 重跑** | Xiang Li（脚本/单测/文档）；Jukie（私有缓存重跑） | `lvef/eval_lvef.py`、`lvef/test_eval_lvef.py`、`lvef/README.md` | 2026-12-25 |
| 项目进度与证据核对（18:11 复盘） | 完成（已并入本分支历史；整图实验源码材料仍待提供） | CodeBuddy | `COLLAB.md` §7 | 2026-12-25 |
| T0 多所见标签/缓存盘点 | 阻塞（待 Q3） | 待认领 | — | — |
| T1 四编码器 × 多所见主表 | 待认领（依赖 T0） | — | — | — |
| T2 编码器比较主图 | 待认领（依赖 T1） | — | — | — |
| T3 投照位 shortcut 与分层 | 待认领（依赖 T0） | — | — | — |
| T4 不确定性 / 多标签敏感性 | 待认领（依赖 T0） | — | — | — |
| T5 校准与阈值 | 待认领 | — | — | — |
| T6 可解释性（可选） | 待认领 | — | — | — |
| T7 写作 / 图 / 视频重排 | 待认领（依赖 Q1） | — | — | — |

## 9. 协作日志（Append-only）

| 时间（UTC+8） | 谁 | 做了什么 | 文件 | 下一步 |
|---|---|---|---|---|
| 2026-12-23 | Xiang Li (@wdsxx-0610) | 建立本文档与 `AGENTS.md`：提议把下游任务改为冻结编码器胸片所见识别（水肿、积液等），48h 降级为边界 | `COLLAB.md`、`AGENTS.md` | 等组内对 Q1–Q6 表态；请维护者确认 T0 标签来源 |
| 2026-12-23 | Xiang Li (@wdsxx-0610) | 完成 A1–A4（零新数据）：A1 五终点 ΔAP/ΔAUROC 可读性阶梯图；A2 由 CI 反推 SE/MDE₈₀ 及 48h 样本量外推；A3 AP lift 与 headroom 校正；A4 数字一致性审计并订正 8 处旧抄写（积液 AP 改为 0.883、配对 CI/delta 对齐主表；详见 `readability/results/canonical_numbers.md`） | `readability/`（`README.md`、`source_numbers.json`、`make_figure_a1.py`、`derive_metrics.py`、`audit_a4.py`、`results/`）；同步 `REPORT.md`、`MANUSCRIPT.md`、`COLLAB.md` | 请组内 review 图与口径（PR #5）；B 层依赖 T0 缓存；新增聚合结果先登记 `source_numbers.json` 再重跑脚本 |
| 2026-12-23 16:52 | CodeBuddy（协作助手） | 在 §7 记录训练计数口径、LVEF 评估问题和预处理来源；未重跑模型 | `COLLAB.md` | 核对基准队列、提供整图实验材料；修正 LVEF 评估后重算 |
| 2026-12-23 17:19 | CodeBuddy（协作助手） | 更正 §7：已看到整图实验的本地汇总，但尚未独立复现 | `COLLAB.md` | 核对实验源码、结构化结果及裁剪抽查材料 |
| 2026-12-23 | CodeBuddy（协作助手） | 核对分支、项目进度和 PR #7；8 项合成测试通过（含警告），未重算真实数据；归档上一版完整总结 | `COLLAB.md` | 取得整图源码及聚合结果、确认主线；后续协调 PR #7 与协作文档 |
| 2026-12-23 17:58 | Xiang Li (@wdsxx-0610) | PR #5/#4/#6 已由 Jukie 合入 main；按核验意见完成止损更新：① 修正 `eval_lvef.py` v2（折内 fit scaler、簇次数作为 sample_weight 的配对 bootstrap、重选 C、2,000 次抽样、CPU 即可跑）并补 8 个合成单测（全过）；② 预先登记 LVEF 去留决策规则，A1 图改空心点+虚线 CI，A1 图注/README/A2/A3/canonical 全部标 on-file, CI validity under review，`audit_a4.py` 加标记同步检查并保持 PASS；③ 纠正 §3.1 训练计数归属并补 benchmark 固定 provenance（REPORT §2.6 同步），在 §7 保留原评审并补点对点回应 | `lvef/eval_lvef.py`、`lvef/test_eval_lvef.py`、`readability/`、`COLLAB.md`、`REPORT.md`、`LVEF-FINDINGS.md` | 请 Jukie 在私有 run 目录跑 v2 的 `lvef_in 40` 与 `50`（命令见 `lvef/README.md`），回传两个 aggregate JSON；按决策规则决定保留或降级 LVEF 后再改稿件正文 |
| 2026-12-23 20:17 | Jukie | 合并 PR #7 到 `docs/cxr-ward-risk-report`（merge commit `16f29922`） | `lvef/`, `readability/`, `COLLAB.md`, `REPORT.md`, `LVEF-FINDINGS.md` | LVEF v2 私有缓存重跑仍未做 |

## 10. 快速命令与协议速查

```sh
# 环境（Python 3.12+，uv）
uv sync --locked --extra repro

# 合成自检（不产出论文数字）
uv run --locked --extra repro python -B course/reproduce.py smoke
uv run --locked --extra repro python -B -m unittest discover -s course -p 'test_*.py'
uv run --locked --extra repro python -B -m unittest discover -s tests

# 真实数据（缓存放私有路径，不入库）
python -B course/reproduce.py benchmark /private/path/findings.npz
python -B course/reproduce.py ward /private/path/ward.npz
```

- 协议要点：AP = average precision；`view_only` 为对照；每个 arm 用 `[view, features]`；L2 逻辑回归；`C ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1}` 由 train 内 5 折患者分组平均 AP 选取；标准化只在拟合折上拟合；2,000 次患者级配对 bootstrap（seed 42，单类抽样跳过）。
- Cache 契约（见 `course/reproduce.py` 模块头）：`row_id, patient, split, view, edema, effusion, nih, imagenet, deit, vim`（benchmark）；`labs, outcome` 替换四个嵌入中的三个（ward）。所有数组同序、同长、患者不跨 split。
