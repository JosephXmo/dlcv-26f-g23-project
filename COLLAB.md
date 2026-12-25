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

### Xiang Li 补充更新（2026-12-25，承接 PR #7 合并与 CodeBuddy 18:11 复盘）

> 本节是对上方 CodeBuddy 18:11 复盘及 12-23 各方讨论的增量更新；上方原文（含 `<details>` 归档）全部保留未删。本轮未接触私有患者级缓存，未产生新的真实数据模型指标。

1. **分支状态与祖先收口**：PR #7 已于 **2026-12-23 20:17（UTC+8）** 由 Jukie 合入 `docs/cxr-ward-risk-report`（merge commit `16f29922`）。CodeBuddy 18:11 复盘第 5 点写的「PR #7 处于 open、未合并」是其核对时刻（18:11）的快照，当晚已合并。本工作分支已合并 `origin/docs/agent-collab`（保留 CodeBuddy 18:11 复盘与 `<details>` 归档全文，与 Xiang Li 12-23 回应并存），并合并了 `origin/main`（领先的 4 个 commit 经逐一核对均为合并气泡，`git diff --cached` 为零文件内容变化）。后续 Jukie 把 `docs/cxr-ward-risk-report` 合回 `main` 时祖先关系已打通。
2. **回应 18:11 第 7 点（HF 区间文字）——已修正，且额外发现并修掉一处 AP 下界误写**：
   - `[-0.272, +0.00002]` 下界为负、上界为小正数，**区间跨零（包含零）**。`mde_table` 代码列本来就输出 `CI excludes 0? = no`，但 `derive_metrics.py` 的散文与 manifest 的 `rounding_notes` 误写成「excluding zero」，现已统一改为「crosses zero / 区间跨零」，5 位小数只是为了避免上界舍入成 `0.000`。
   - 额外自查发现：四编码器两所见合并的 **AP 下界应为 0.794（Vim 肺水肿 AP）**，而此前 TL;DR 与 §1 写的 AP 范围下界误用了 Vim 胸腔积液的 **AUROC**（`source_numbers.json` 可程序复核：水肿 AP 最小 0.794、积液 AP 最大 0.916）。已修正 TL;DR、§1、`readability/README.md` 与 `audit_manifest.json` 的 `required_strings`（消除反向锁死），并新增 stale regex 防止再犯。`source_numbers.json` 的原始数值未做任何改动。
   - `readability` 单测增至 20 个（新增 3 个防回归测试），`derive_metrics.py` 与 `audit_a4.py` 重跑全部 PASS。
3. **`manuscript.tex` 旧 LVEF 结论误导风险——已加限定、未改历史数字**：`manuscript.tex` 不是课程正式提交稿（不含 `team.tex` 与 Open-i，正式链是 `python3 course/package.py --final` → `course/report.tex`）。已在 `\begin{document}` 后插入醒目 status notice（标明 `must not be submitted directly`、LVEF 结论均为 provisional），并在 Abstract、LVEF 结果段、Discussion、Conclusions 共 4 处把无保留的「CI 均排除 0」表述加上 `legacy on-file evaluation; provisional, CI validity under review` 限定。原 on-file 数字一个未改，等 v2 重跑后再按预登记规则一次性替换或降级。
4. **把「目前本机能做的实验与代码工作」做完了**：新增 `course/reproduce_extensions.py`（纯 CPU、只读复用 `course/reproduce.py` 协议、只输出聚合 JSON 并以 0600 权限原子写出）与 15 个合成单测，把**不需要新标签列、不需要 GPU、不需要重提图像特征**的 5 组分析全部写成可代跑命令：`label_audit`（两所见四态计数 + view 关联 + 双标签 4×4 联合表 + `row_id`/`patient` 基数）、`encoder_pairwise`（编码器两两配对 Δ 与预注册家族 Holm 校正）、`view_strata`（AP/PA 分层 + 可选折内残差化与跨投照位泛化）、`uncertainty_sensitivity`（U-Ignore / U-Zeroes / U-Ones 固定明确测试集配对比较 + `-1` 分数分布）、`learning_curve`（患者嵌套抽样 + 固定 C / CV LR / 零超参 Prototype-Cosine 与 shrinkage LDA）。本机用合成数据验证通过，真实数据代跑任务卡见 **§11**。

## 8. 协作看板（Status board）

| 任务 | 状态 | 认领（人 / agent） | 产出文件 | 更新时间 |
|---|---|---|---|---|
| 方向提议文档 | 待讨论 | Xiang Li (@wdsxx-0610) | `COLLAB.md`、`AGENTS.md` | 2026-12-23 |
| A1–A4 零新数据可读性分析（A 层） | 已合并（PR #5）；PR #7 已补充 LVEF provisional 标记；2026-12-25 修正 HF 跨零文字与编码器 AP 下界（误用 AUROC 下界 → AP 下界 0.794）及 `required_strings`，A4 重跑 PASS（单测 20/20） | Xiang Li (@wdsxx-0610) | `readability/`（图、MDE、headroom、规范数字与审计） | 2026-12-25 |
| `manuscript.tex` LVEF 误导风险保护 | 已加顶部非正式提交声明与 4 处 provisional 限定（历史数字未改；20/20 单测覆盖） | Xiang Li (@wdsxx-0610) | `manuscript.tex` | 2026-12-25 |
| LVEF 评估修正（v2）与 CI 重跑 | 代码与单测已合并（PR #7，合入 `docs/cxr-ward-risk-report`），**仍待私有缓存 CPU 重跑**（任务卡 §11 J-1） | Xiang Li（脚本/单测/文档）；Jukie（私有缓存重跑） | `lvef/eval_lvef.py`、`lvef/test_eval_lvef.py`、`lvef/README.md` | 2026-12-25 |
| 项目进度与证据核对（18:11 复盘） | 完成（已并入本分支历史；整图实验源码材料仍待提供） | CodeBuddy | `COLLAB.md` §7 | 2026-12-25 |
| from-cache 纯 CPU 扩展实验脚本（5 子命令 + smoke） | 代码与 15 个合成单测已完成（course 共 22/22 OK），**真实缓存待代跑**（任务卡 §11 J-2） | Xiang Li（脚本/单测）；Jukie（私有缓存代跑） | `course/reproduce_extensions.py`、`course/test_reproduce_extensions.py` | 2026-12-25 |
| `course/package.py` 打包与产物收口 | 已完成：CORE 移除无生成脚本的两张旧 PNG，改入已入库可复现 PDF 主图及绘图脚本/源表；Open-i `summary.json` 已在本机用 `extra_data.py` 独立重算生成（与正文 0.997/0.875 一致）；`--final` 增加占位拦截与「正文第 5 页、参考文献第 6 页」硬校验；隔离副本 `--final` + 全新空目录解压重编译实测通过（SHA256 全对、无 `??`、无 Overfull）。**仍待**：第三位真实姓名确认后替换本地 gitignored `team.tex` 占位并填作者栏 | Xiang Li（脚本/打包校验）；全体（确认姓名） | `course/package.py`、`course/test_package.py`、`readability/plot_report_figures.py` | 2026-12-25 |
| T0 多所见标签/缓存盘点 | 两所见四态计数与标签审计脚本已就绪（`label_audit`，不依赖 14 列）；6–8 所见扩展仍待确认缓存列，**本期正文不建议铺 6–8 所见大表**（见 §11 J-3） | 两所见部分：Xiang Li（脚本）/ Jukie（代跑）；14 列：待确认 | `label_audit` 聚合 JSON | 2026-12-25 |
| T1 四编码器 × 多所见主表 | 本期建议**收缩为 2 主所见（水肿、积液）做深**（补编码器两两配对 `encoder_pairwise`，不依赖 T0 14 列）；多所见大表降级为可选附录 | Xiang Li（脚本就绪）；Jukie（代跑） | `encoder_pairwise` 聚合 JSON | 2026-12-25 |
| T2 编码器比较主图 | 规范主图已入库（`figure_finding_contrast.pdf/.png`，点估计+CI 误差棒，无伪造 violin 密度，字节级可复现）并已替换 `report.tex` 缺图；`encoder_pairwise` 与 `view_strata` 可选图函数已写好并通过合成信封提取测试（正式用须 `fresh_rerun_from_cache` JSON，脚本默认拒绝 smoke 合成输入） | Xiang Li（脚本/主图）；Jukie（真实 JSON 代跑） | `readability/plot_report_figures.py`、`figure_finding_contrast.*` | 2026-12-25 |
| T3 投照位 shortcut 与分层 | **不再依赖 T0 14 列**：`view_strata` 已支持水肿/积液 PA/AP 分层、可选折内残差化与跨投照位泛化，待 Jukie 代跑 | Xiang Li（脚本）；Jukie（代跑） | `view_strata` 聚合 JSON | 2026-12-25 |
| T4 不确定性 / 多标签敏感性 | `-1` 三策略（U-Ignore / U-Zeroes / U-Ones）固定明确测试集配对比较脚本已就绪（`uncertainty_sensitivity`），待代跑；多标签共现见 `label_audit` 4×4 表（水肿×积液） | Xiang Li（脚本）；Jukie（代跑） | `uncertainty_sensitivity` 聚合 JSON | 2026-12-25 |
| T5 校准与阈值 | 建议仅放附录/附图（5 页正文不开校准专节）；若做，须固定测试集并标 exploratory | 待认领（可选） | 附表/附录图 | 2026-12-25 |
| T6 可解释性（可选） | 非本期优先级；如做仅放脚本与聚合统计，真实影像不入 Git | 待认领（可选） | — | 2026-12-23 |
| T7 写作 / 图 / 视频重排 | **按最新组内决定不再等待新实验出稿**：PPT（`course/slides.tex`，7 页）明确组织为**三个并列部分且不写死讲者姓名**——Part 1（Slides 1–2，PART 1 标签：问题与 AP/PA 动机，0:00–1:25）、Part 2（Slides 3–4，PART 2 标签：实验设计与四编码器主结果，1:25–2:55）、Part 3（Slides 5–7，PART 3 标签：病房边界、敏感性/Open-i 与结论，2:55–4:20），Slide 1 底部加三部分路线图；`PRESENTATION.md` 已重写为三部分独立逐字稿（总长目标 4:20 = 85/90/85s，语速约 115/117/125 wpm；Part 2/3 开头带承接句便于分段录后按序拼接），顶部为**留空认领表**（一人认领一部分后自行填名），并附不口播的答疑口径（含 LVEF 因未重跑 v2 保持 provisional 不入主线的说明）；`team.example.tex` 与本地 `team.tex` 移除提前绑定的讲者姓名，改为认领后再填 `[Name for Part 1..3]` 的单句映射；三人贡献仍为全流程共同参与各约三分之一。版面实测：报告 6 页（第 5 页 Individual Contributions、第 6 页 References，0 Overfull），slides 7 页 0 Overfull | 全体组员（各自认领 Part 1 / 2 / 3） | `course/slides.tex`、`course/PRESENTATION.md`、`team.example.tex`、`course/report.tex`、`course/test_package.py` | 2026-12-25 |
| E-LC 学习曲线（可选加分分析） | 脚本已就绪（`learning_curve`），纯 CPU 可代跑；与 FOV 在 5 页正文篇幅上**二选一**，不要两个都塞进正文 | Jukie（代跑，可选） | `learning_curve` 聚合 JSON | 2026-12-25 |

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
| 2026-12-25 | Xiang Li (@wdsxx-0610) | ① 修正 A4 两处错误（HF 跨零区间文字误写不包含零；四编码器 AP 下界误用 AUROC 下界并锁进 `required_strings`），重跑 A4 保持 PASS，`readability` 单测 20/20；② `manuscript.tex` 加非正式提交警示与 LVEF provisional 限定（不改历史数字）；③ 合并 `docs/agent-collab`（保留 CodeBuddy 18:11 复盘全文）与 `main` 合并气泡祖先；④ 新增 `course/reproduce_extensions.py`（5 个 from-cache 纯 CPU 分析 + smoke，聚合-only + 0600 写出）与 15 个合成单测（`course` 22/22 OK）；⑤ 改善 `package.py` 缺失预检并更新 `AGENTS.md`；⑥ 新增 §11 代跑与交付收口任务包 | `readability/`、`manuscript.tex`、`course/reproduce_extensions.py`、`course/test_reproduce_extensions.py`、`course/package.py`、`AGENTS.md`、`COLLAB.md` | Jukie 按 §11 J-1～J-4 代跑并回传聚合 JSON；全体按 §11 D-1～D-4 完成 `team.tex`、5 页收口与净室打包、slides/视频；iSpace 核实截止日期与 rubric 权重 |
| 2026-12-25 | Xiang Li (@wdsxx-0610)（由 Kimi Code 执行） | 实时核对 PR #8（仍 open/clean、0 review/0 comment，base `docs/cxr-ward-risk-report`）后完成本机独立收口：① 新增 `readability/plot_report_figures.py` 与已入库主图 `figure_finding_contrast.pdf/.png`（只读规范聚合数，误差棒森林图，无伪造分布，PDF 字节级可复现；另备 `encoder_pairwise`/`view_strata` 出图入口，拒绝合成 smoke 冒充正式图）；② `report.tex` 去除正文硬分页并实测收口为第 5 页 Individual Contributions、第 6 页 References，`+0.058` 补 `without laboratory inputs`，补线性探针参数量，Open-i 小节压缩；③ 本机用 conda `diamond`（torch 2.5.1）实跑 `extra_data.py` 生成公开 Open-i `summary.json`（0.996879/0.875297，与正文一致）；④ `slides.tex` 修页脚 51.2pt 溢出与第 3/4 页纵向遮挡（7 页 Overfull 清零），删除不存在的 `slide-additional.tex` 引用；⑤ 按用户要求写「三人全流程共同参与、各三分之一」`team.example.tex` 与本地 `team.tex`（gitignored，仅第三姓名留占位），`PRESENTATION.md` 改 4:20 三段连续不交叉（85/90/85s，词数对应 115–123 wpm）并与 slides 计时注释互锁；⑥ `package.py` 更新 CORE、`--final` 占位强拦截（含 bracket 标记）与 5/6 页硬校验，新增 `test_package.py` 14 个测试；在 `/tmp` 隔离副本用测试姓名跑通 `--final` → ZIP SHA256 全核 → 净室 `pdflatex`×2 复验通过 | `readability/plot_report_figures.py`、`readability/results/figure_finding_contrast.*`、`course/report.tex`、`course/additional-data.tex`、`course/package.py`、`course/test_package.py`、`course/team.example.tex`、`course/slides.tex`、`course/PRESENTATION.md`、`AGENTS.md`、`COLLAB.md` | 请李翔确认：① 第三位组员真实英文姓名（GitHub owner `JosephXmo` 实名 Sibo Qiu、为原型 `2513b8e` 作者，待李翔确认是否即第三位）及讲者段是否按 Speaker 1/2/3 分配；确认后替换本地 `team.tex` 占位、`report.tex` 作者行与 `PRESENTATION.md` Speaker 3 再跑 `--final`；② Jukie 代跑 J-1 LVEF v2 与 J-2 `findings.npz` 扩展（或把缓存拷到本机私有目录） |
| 2026-12-25 | Xiang Li (@wdsxx-0610)（由 Kimi Code 执行） | 按用户最新决定（暂不指定三人分配、不再做新实验、PPT 直接做三部分供一人认领一部分）调整：`slides.tex` 七页全部加上 `PART 1`/`PART 2`/`PART 3` 页眉标签并在 Slide 1 底部加三部分路线图，不写任何组员姓名（测试断言锁定）；`PRESENTATION.md` 重生成三部分连续逐字稿（Part 1 Slides 1–2 85s、Part 2 Slides 3–4 90s、Part 3 Slides 5–7 85s，总长 4:20；Part 2/3 开头加承接句方便三人各自录完后拼接），认领表三行均为 `To be claimed`，并附不口播答疑备答（LVEF 未重跑 v2 故不进主线、编码器两两未直接比、病房 CI 解读、Open-i 已核实来源）；`team.example.tex` 与本地 gitignored `team.tex` 改为贡献条不写死讲者、末尾单独一句在认领后填 `[Name for Part 1..3]`（`--final` 方括号拦截继续生效）；同步更新 `test_package.py` 的 Part 结构断言。编译实测：slides 7 页 Overfull 0，报告仍 6 页（5/6 页边界不变） | `course/slides.tex`、`course/PRESENTATION.md`、`course/team.example.tex`、`course/test_package.py`、`COLLAB.md` | 李翔把认领接龙发群里让三人认领 Part 1/2/3；认领齐后把 Part→姓名映射和第三位姓名给 Kimi Code 填入 `team.tex` 并跑 `--final`（不再阻塞于新实验代跑） |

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

## 11. 2026-12-25 可立即执行实验与交付收口任务包（AI 交互与代跑说明）

> 本节是给 Jukie（持有私有缓存与权重）、其余两位组员（报告 / slides / 视频）以及替大家执行任务的 AI agent 的**自包含执行手册**。所有命令均不修改 `course/reproduce.py` 主协议，不上传患者级数据、ID、嵌入、逐行预测、真实影像或权重。

### 11.0 本机已完成并验证的工作（无需重做）

- **代码与测试环境**：macOS 本机 Python 3.13 + NumPy / SciPy / scikit-learn（无 `torch`、无 `wfdb`、无患者级 `findings.npz` / LVEF 嵌入）。
  - `PYTHONPATH=course python3 -B -m unittest discover -s course -p 'test_*.py'` → **Ran 22 tests OK**（原 7 + 新 15）。
  - `python3 -B -m unittest discover -s readability -p 'test_*.py'` → **Ran 20 tests OK**。
  - `python3 -B -m unittest discover -s lvef -p 'test_*.py'` → **Ran 8 tests OK**。
  - `python3 -B course/reproduce.py smoke` 与 `python3 -B course/reproduce_extensions.py smoke --draws 64` 均通过。
  - `python3 -B readability/derive_metrics.py && python3 -B readability/audit_a4.py` → **PASS**（算术 40/40、LVEF JSON 76/76、stale 命中 0、必含串缺失 0、provisional 同步失败 0）。
- **已如实记录的预置环境限制（非本次改动引入）**：`tests/`（`cxr_warning` 测试）在未改基线与当前分支结果完全一致（缺 `torch`，以及 macOS `/tmp`→`/private/tmp` 软链接触发路径检查差异），请在装好 `uv sync --locked --extra repro` 的 Linux 环境跑；本机 TeX Live 精简版缺 `microtype.sty` / `xurl.sty` / `tikz.sty`，LaTeX 净室编译与正式 PDF 页数验证须在完整 TeX 环境完成。

---

### J-1【Jukie｜纯 CPU｜最优先】LVEF v2 重跑（约几分钟级）

- **在哪跑**：存有 `labels_lvef.npz` 与 `emb_{nih,imagenet,deit,vim}_{train,val,test}.npz` 的私有 LVEF run 目录对应仓库 checkout（合并本 PR 后的 `docs/cxr-ward-risk-report`）。不需要 GPU、不重提特征。
- **命令**（`<LVEF_RUN_DIR>` 换成私有目录绝对路径；`--out-dir` 指输入缓存所在目录）：

```sh
# 0. 先确认合成单测通过（8/8）
python3 -B -m unittest discover -s lvef -p 'test_*.py'

# 1. 用 v2 重算并输出到私有目录（避免直接覆盖仓库 on-file JSON）
python3 -B lvef/eval_lvef.py lvef_in 40 --out-dir <LVEF_RUN_DIR> --bootstrap 2000 --out-json <PRIVATE_OUT>/lvef_in_le40.v2.aggregate.json
python3 -B lvef/eval_lvef.py lvef_in 50 --out-dir <LVEF_RUN_DIR> --bootstrap 2000 --out-json <PRIVATE_OUT>/lvef_in_le50.v2.aggregate.json
```

- **回传物**：上述两个 `*.aggregate.json`（只含聚合指标与计数，可直接发群里或 PR 评论）。若决定直接用它们覆盖仓库 `lvef/results/lvef_in_le40.aggregate.json` / `lvef_in_le50.aggregate.json`，注意 JSON 内 `evaluation_version` 以 `"2-"` 开头后，`audit_a4.py` 的 `check_provisional_sync` 要求同步去掉 `source_numbers.json` 对应 `review_status`（并按预登记决策规则改 `tier`），再跑 `python3 -B readability/derive_metrics.py && python3 -B readability/audit_a4.py` 确认 PASS。
- **预登记决策规则（不得事后改口）**：`lvef_in 40` 四个编码器相对 `view_only` 的 **ΔAP 与 ΔAUROC 95% CI 全部不含 0** → 保留第三层（实心点/实线 CI、去 `†`），同步更新正文数字；**任一编码器（尤其 DeiT / Vim）ΔAP 或 ΔAUROC CI 跨零** → LVEF 降为「探索性/功效不足」（`tier` 改为 `"sensitivity"` 或移出主图），**主故事收缩为「当前影像所见 vs 未来事件」两层**。禁止换指标、换基线或换 seed 硬保三层。

### J-2【Jukie｜纯 CPU｜高优先】`findings.npz` 扩展实验代跑（全部零新标签、零 GPU）

- **前置**：切到合并本 PR 后的分支根目录，先跑通自检：

```sh
python3 -B -m unittest discover -s course -p 'test_*.py'   # 期望 22/22 OK
python3 -B course/reproduce_extensions.py smoke --draws 64 # stdout 为 JSON，result_origin="synthetic_smoke"
```

- **正式命令**（`FINDINGS` 为私有 `findings.npz` 路径，契约 `row_id, patient, split, view, edema, effusion, nih, imagenet, deit, vim`；`OUT` 为私有输出目录，**不要写进仓库被 git 跟踪的目录后误 `git add`**，如必须入库只 `git add` 经审核的聚合 JSON）：

```sh
# A. 标签四态审计 + 训练/验证缺失计数回填（最快，先跑，也是报告 provenance 必需）
python3 -B course/reproduce_extensions.py label_audit "$FINDINGS" --out-json "$OUT/label_audit.aggregate.json"

# B. 编码器两两配对比较（主推荐：直接支撑 RQ2 与 New Ideas 消融/新分析）
python3 -B course/reproduce_extensions.py encoder_pairwise "$FINDINGS" --draws 2000 --out-json "$OUT/encoder_pairwise.aggregate.json"
# 若正文想补「不加 view 的纯 CXR-only」对照（回应 CodeBuddy 对整图实验 CXR-only vs view+emb 口径的疑问），加 --include-cxr-only 再跑一份：
python3 -B course/reproduce_extensions.py encoder_pairwise "$FINDINGS" --include-cxr-only --draws 2000 --out-json "$OUT/encoder_pairwise_cxr_only.aggregate.json"

# C. 投照位 shortcut 分层 + 跨投照位泛化（T3 核心；--residualize-view 可选但建议加，能直接回答「去掉 AP/PA 线性成分后还剩多少」）
python3 -B course/reproduce_extensions.py view_strata "$FINDINGS" --draws 2000 --cross-view --residualize-view --out-json "$OUT/view_strata.aggregate.json"

# D. CheXpert -1 不确定性敏感性（T4 核心：U-Ignore / U-Zeroes / U-Ones，训练侧改映射、测试固定明确 0/1 集）
python3 -B course/reproduce_extensions.py uncertainty_sensitivity "$FINDINGS" --draws 2000 --out-json "$OUT/uncertainty_sensitivity.aggregate.json"

# E.（可选，与 FOV 在 5 页正文二选一）患者嵌套少样本学习曲线（T7 / 方案 A 可选消融）
python3 -B course/reproduce_extensions.py learning_curve "$FINDINGS" --repeats 8 --draws 2000 --out-json "$OUT/learning_curve.aggregate.json"
```

- **读结果时的口径纪律（写报告的人务必照此引用）**：
  1. 输出 JSON 的 `result_origin` 为 `fresh_rerun_from_cache`；所有 test 指标一律标 **exploratory**（原 test 已被查看过多次，不是独立外部验证）。
  2. `encoder_pairwise`：对 AP 的预注册主家族是 `view_plus_imagenet vs view_plus_nih` 与 `view_plus_deit vs view_plus_vim` 两对 × 两所见 = **m=4 Holm 校正**（字段 `pre_specified_family_holm_p_ap`）；其余两两对看 exploratory BH q。`ci95_percentile_unadjusted` 是 nominal 95% CI，**不要写成 simultaneous / family-wise CI**；不能用两个单臂 CI 是否重叠判断配对差。
  3. `view_strata`：AP 层内患病率不同，跨 PA / AP 层比较看 **AUROC** 或 `AP lift`（AP/患病率）；`view_only` 在单投照位层内是常数，故意不放入层内模型比较。残差化模型是折内拟合组均值 OLS 与折内 scaler，报告 `res_only` 而不是只看拼接了 view 的 `view_plus_res`。
  4. `uncertainty_sensitivity`：只引用「固定明确 0/1 test 上 `U-Zeroes/U-Ones − U-Ignore` 配对差」（AP m=8 Holm）与 `-1` 行预测分数分布 / KS 距离；**不要**把 U-Zeroes 自测集（含 `-1` 被当 0 后）的裸 AP 和 U-Ignore 自测集裸 AP 直接比，因为分母患病率变了。
  5. `learning_curve`：抽患者采用固定 seed 的患者级随机排列前缀（严格嵌套，1.0 预算各 repeat 完全相同，不做结局分层）；折数只在同 seed 下 5→3 回退（受「阳性患者数 < 折数」抽屉原理约束），绝不换 seed 重摇；`min_n_pos_patients` 和 `valid/requested_repeats` 必须随曲线一起报告；repeat 间 SD/分位数是描述性的，不是 CI。

### J-3【Jukie / 数据线｜信息核查，不铺大表】5,319 vs 5,318 与缓存一致性

- **已核实的两缓存事实**：
  - Symile 官方 `test` 是 4,640 行（464 query × 10 候选，464 住院 / 461 患者），取检索正配对 `label==1 & label_hadm_id==hadm_id` 后为 464 行（`hadm_id` 唯一）。
  - `label_audit` 输出会给出 `row_id` 唯一数、`patient` 唯一数、`n_rows - n_unique_row_id` 等基数与两标签 4×4 联合状态表（16 格之和已用断言校验等于 split 行数），可先看清缓存里 `row_id` 到底是「检查」还是「住院」粒度。
- **5,319（3,618+/1,701−）vs 5,318（3,617+/1,701−）相差 1 阳性、0 阴性的四个优先候选原因**（按可能性排序）：
  1. 去重顺序差异：先按 `hadm_id` 取首行再筛明确 0/1（`build_lvef_labels.py` 的 `if h not in meta`） vs 先筛明确 0/1 再按 `hadm_id` 去重——多报告住院中首行标签为 `-1`/NaN 而次行为 1 时恰好差 1 个阳性；
  2. `hadm_id` / `cxr_ViewPosition` 是否 `.strip()`（`cohort.py` 未 strip，`cxr.py` 有 strip）；
  3. 按「检查」去重 vs 按「住院」去重（`row_id` 真实含义待确认）；
  4. 标签来源表或 CSV 读取/连接差异（CheXpert 版本或空白解析差异）。
- **顺带确认两件事**（只回传结论与计数，不回传逐行表）：(a) `symile_mimic_data.csv`（或缓存源表）是否有全部 14 个 CheXpert 列，若有，抽 2 所见做 `Edema` / `Pleural Effusion` 与 `findings.npz` **逐行相等**核验（这是 T0 验收硬指标，但**本期 5 页正文不建议铺 6–8 所见大表**，避免稀释主线）；(b) 旧 benchmark 缓存与 LVEF 全行缓存同 `row_id` 的嵌入存在 `rtol=atol=1e-4` 级微差的原因（保存 dtype / 池化或批处理顺序），精确复现时固定同一缓存来源。
- **本地辅助脚本**：李翔工作区 `DLCV协作文档/实验脚本草稿_待审/` 下有 `diagnose_row_diff.py` 与 `preflight_counts.py`（未入库、未在私有数据上跑过的草稿，仅供排查参考），李翔可直接把这两个 `.py` 文件发给 Jukie 审阅使用。

### J-4【方案 B 可选｜严格时间盒】整图缩放 vs 中心裁剪（FOV）机制核验

- **背景核验（已查 PhysioNet 官方 Symile-MIMIC 1.0.0 说明页原文）**：`data_npy` 官方说明为 *“each CXR is scaled such that the smaller edge is set to `cxr_scale = 320`, followed by a square crop (random for training or center for validation and testing).”* 张量 shape `(n, 3, 320, 320)`。也就是说 **`data_npy` 的 320×320 已经是一个正方形裁剪窗口**（train 随机裁、val/test 中心裁），不是未裁剪的原始全胸片；现有 `[48:272, 48:272]` 只保留其中 `224²/320² = 49.0%` 面积；在正方形 320 张量上做「保持长宽比 letterbox 到 224」是空操作。因此若跑 320→224 缩放，只能称为 **「完整 320 窗口缩放（resize-full-window）」**，不能夸大为「原始完整视野（un-cropped FOV）」，必须在报告中写明这一上限。
- **启动条件与死线**：仅当组内明确选方案 B 时才启动；**时间盒 24 小时内完成，且必须不晚于录视频前 36 小时出最终聚合结果**。做不完或四件套不齐，正文**一字不写**该结果（包括 CodeBuddy 看到的 0.880→0.914 / 0.882→0.925 未独立复现数字），直接退回方案 A。
- **最小机制臂（统一 224 输入给 ViT/Mamba，避免输入尺寸混杂）**：
  - `P0`：现有中心裁剪 `[48:272]` → 224（基线回归锚点）；
  - `P1`：完整 320 窗口直接 resize → 224（`antialias=True`，抗锯齿平滑）；
  - `P2`：同 P1 但 `antialias=False`（分离「抗锯齿混叠」与「视野范围」效应）；
  - `P5` / `P6`（机制对照，低成本但极能说明 CV 方法理解）：224 中心内容放回 320 画布其余外环填均值 / 外环高斯模糊，区分「外圈真实解剖信息」与「平滑上下文」；可选 P3/P4 剂量臂（如 256 窗口）。
  - 编码器：主力 NIH DenseNet121（DenseNet 可另加 320 原生输入臂作参考）；若要跑 DeiT 需 position embedding 插值、Vim 输入硬断言 224 只能 resize 到 224——**报告里必须交代各 backbone 的输入尺寸差异**。注意仓库 `cxr_warning/repro/cxr.py` 的 `_backbone()` 是 **ImageNet 权重**，不要误当 NIH 权重用。
  - 评测纪律：同一臂内 CXR-only 与 `view+emb` **都跑**（不要混比 CXR-only 缩放与 view+emb 裁剪）；`[view, emb]` 的 scaler 与 view 缩放统一走 `reproduce.matrices` 口径；所有臂取共同 `row_id` 交集（解决 5,319 vs 5,318 行差）；直接算 **ΔAP(resize − crop) 与 ΔAUROC 配对患者簇 bootstrap（≥2,000 次，共享抽样）**并预注册 Holm 家族（例如 2 所见 × 1 主对比或明确列出的小家族），不要用两单臂 CI 重叠下结论；test 标 exploratory，val 点估计可辅助佐证。
- **验收四件套（缺一不可）**：(1) 参数化、入库可复跑的提取/评测脚本（无写死个人路径，权重名与 sha256、seed 42、batch size 写明）；(2) 同一 `row_id` 交集上的配对 Δ 与 95% CI（附样本量与正/负例数）；(3) 不含任何患者级信息的聚合 JSON + 运行命令；(4) provenance 说明（`data_npy` 320 窗口性质、resize 抗锯齿参数、权重来源、与旧缓存关系）。入库后把结果登记进 `readability/source_numbers.json` 并跑通 `audit_a4.py`。

---

### D-1【全体三人｜交付硬门槛】`team.tex` 与作者信息

- 复制 `course/team.example.tex` 为 `course/team.tex`（`.gitignore` 或提交规则按仓库约定确认；`package.py --final` 会在打包时检查它），填入**三位组员真实姓名**及各自**亲自确认做过**的贡献（课程 PDF 明确：缺 `Individual Contributions` 扣分；`package.py --final` 会拒绝含 `replace me` / `verified name` / `tbd` / `pending confirmation` 的内容）。
- 不要把未亲自做的实验写成自己做的，不要在正文贡献里写 AI 工具名；AI 辅助按课程规定在合适处如实说明（若课程有要求）。
- 同步把 `course/report.tex` L19 的 `\author{Deep Learning for Computer Vision ... Course Project}` 改为三位组员真实姓名（可加学号/邮箱按 CVPR 模板惯例匿名或非匿名要求核对）。

### D-2【报告负责同学 + AI】`report.tex` 收口到「正文 5 页 + 参考文献另起」与净室打包

- **课程 PDF rubric 已核实要点**（原 16 页 PDF 用 PyMuPDF 逐页核对）：
  - 正文 **ideally 5 pages excluding references**，过长可扣分；「small result done well」；3 人队 New Ideas `/20` 只需「一个 ablation 或 new analysis」。
  - Complexity `/50` 问的是 *“How complex is your network structure?”*（PDF p.15），**不是消融数量**——`COLLAB.md` 旧说法里把 Complexity 50 直接对应「多编码器×多所见数量」不准确；正文应写清网络/特征维度、冻结参数量 vs 可训练参数量（线性探针仅 ~1k–4k 参数）、预训练复杂度与计算预算。
  - New Data（PDF §6）字面只要求额外图像数据被处理：现有 **55 张 Open-i** 已合规，但只能写成「流程/外部域 smoke check」，**不能冒充外部临床诊断验证**（建议压成 4 行小节 + 指向附录/打包 summary）。
  - 视频要求 **4–4.5 min（不超 5 min）**、**每人必须讲**、须**单独提交 slides**。
  - PDF 未写正式终稿截止日期（只有 2022 旧历法且自相矛盾的 Oct 7），也未写四张 100 分 rubric 表（Report / Video / Topic / Code）之间如何加权 → **必须去 iSpace / 课程群核实**（见 D-5）。
- **版面收口**（当前 `course/report.tex` 硬分页在 L127 `\newpage`、L135 `\clearpage`、L144 `\newpage`、L156 `\clearpage`（References 前）、L166 `\newpage`）：
  - 删掉多余硬分页，让第 1–5 页紧凑排完 Abstract / Intro & Related / Methodology / Results & Discussion / Figures / Individual Contributions（L153 `\section*{Individual Contributions}` 必须在第 5 页内），**References 从第 6 页开始**（保留 L156 附近的 `\clearpage`）。
  - 正文主表/主图建议：主所见 × 4 编码器 AP 表（水肿、积液，附 view_only）+ 1 张新森林图或编码器配对图（由 J-2 的 `encoder_pairwise` / `view_strata` / `uncertainty_sensitivity` 聚合 JSON 生成）。**LVEF（若降级或篇幅紧）、48h HF 全局嵌入、17+17 气胸平衡试点、校准专节、多所见 6–8 大表都不进 5 页正文**（可留附录或不放）。
  - **口径澄清（非错误，但极易被误读）**：`report.tex:129` 的 `+0.058 [−0.009, +0.215]` 与 `REPORT.md:76`、`MANUSCRIPT.md:75`、`manuscript.tex` 完全一致（不是抄错数）；但它对应的是**病房 test 上 `projection_only → projection_only + NIH 全嵌入`（不含 labs 基线）**的 ΔAP，而前文主结论是 `labs + projection → + 两个所见评分`（AP 0.244→0.239）。若保留这句，必须一句话点明「without laboratory inputs」，避免评委以为前后矛盾。A1 的 0.883/0.215 等规范值继续以 `readability/results/canonical_numbers.md` 为准。
  - 补齐 provenance：从 J-2 `label_audit` 回填 benchmark train / val 的水肿、积液明确标签正/负计数（替换现在「尚未记录」的说明）；所有新代跑结果标 exploratory 与 nominal 95% CI。
- **修复 `package.py` 的三个缺失产物并做净室编译**（本轮已实测：干净 checkout 直接跑 `python3 course/package.py` 原先在第 38 行就因缺文件退出，本 PR 已改为一次性列出全部缺失项和原因；zip 内结构为 `source/course/report.tex` + `source/outputs/...`，与 `../outputs/` 相对路径匹配）：
  1. `outputs/course-extra-data/summary.json`：在允许联网的环境跑 `python3 course/extra_data.py` 下载处理 55 张公开 Open-i 图像生成（不入 Git，本地打包即可）。
  2. `outputs/cxr-route1-violin.png`（`report.tex` L68 引用）与 `outputs/ward-probes-by-risk.png`（L121 引用）：**全仓库没有任何脚本生成这两张 PNG**，而 `report.tex` 又没有 `\IfFileExists` 保护。两种处理任选其一：
     - 若 5 页新稿删掉这两个旧图引用 → 同步把 `package.py` `CORE` 里对应项删掉（最省事且最贴合新主线）；
     - 若保留/换新图 → 写一个**入库的确定性绘图脚本**（从聚合 JSON 或 `readability/source_numbers.json` 读数，绝不画编造的 violin 分布点；注意 violin 图若没有逐行预测数据**不能画伪分布**，建议改成带 95% CI 误差棒的森林图），输出路径加入 `CORE`。
  3. 在装有完整 TeX Live（含 `cvpr` / `microtype` / `xurl` / `tikz` 等）的机器上执行 `python3 course/package.py --final`，把生成的 zip **解压到一个全新的空目录**，从解压目录编译 `source/course/report.tex`（跑两遍 `pdflatex`），确认无 `File ... not found`、无 `??` 交叉引用，并核对 PDF **第 5 页末是 Individual Contributions 结尾、第 6 页是 References**。
  4. `PRESENTATION.md:41` 仍写着 `No processed result confirmed here`，与 55 张 Open-i 已处理矛盾——改成经核实的 4 行以内客观描述（只写处理了 55 张公共影像及流程验证结论，不写临床外部验证）。

### D-3【slides / 视频负责同学】`slides.tex` 与 `PRESENTATION.md` 统一

- `course/slides.tex` L187 `\InputIfFileExists{slide-additional.tex}{}{}` 引用的文件不在仓库中：要么补入该文件并加进 `package.py` `CORE`（如果 slides 单独打包），要么删掉这行；把新结果图/表放进 7 页 slides 对应位置（不要用旧病房线独占主体，主线换成「冻结表征读当前所见 vs 预测未来恶化」）。
- `PRESENTATION.md` 当前目标写 **4:15**（L3），三人分工表里成员 A 被拆成两段（0:00–1:01 讲 1–2 页 + 3:49–4:15 讲第 7 页，共 1:27），换人上台不连贯。建议统一成**连续三段、互不交叉**的分工（总长 **4:20**，稳妥落在 rubric 4:00–4:30 区间，远低于 5:00 上限）：
  - Speaker 1：85 秒（开场 + 任务与投照位 shortcut 动机）；
  - Speaker 2：90 秒（冻结编码器协议 + 水肿/积液主结果 + 1 个新消融/分层分析）；
  - Speaker 3：85 秒（病房/边界对比 + 额外数据 smoke check 一句话 + 结论）。
  - 三人同步改 `slides.tex` 页序、`PRESENTATION.md` 计时标题与 speaker 表，逐字排练计时；每人必须本人出声讲（禁止合成/克隆声音或代录冒充）。
- **单独导出并提交**：slides PDF（7 页或定稿页数齐全、轴与数字清晰）与 MP4（H.264/AAC，1080p 优先），全长用播放器实测在 4:15–4:25（绝不超过 5:00），片尾完整播完确认无截断。

### D-4【分支收口规则（给 Jukie 合并时看）】

- 本 PR 分支 `fix/a4-audit-and-from-cache-extensions` 的 base 是 `docs/cxr-ward-risk-report`；其中已包含 `origin/docs/agent-collab`（CodeBuddy 18:11 复盘）与 `origin/main`（4 个纯合并气泡 commit）的祖先合并，未来把 `docs/cxr-ward-risk-report` 合回 `main` 时祖先关系已打通、冲突风险很低。
- **不要**再往 `analysis/readability-ladder-a1-a4`（PR #5）或 `fix/lvef-eval-v2-provisional`（PR #7）这两个已 merged 的旧分支推代码；新实验分支一律从最新 `docs/cxr-ward-risk-report`（或合回后的 `main`）重新切。

### D-5【组长 / 任一同学｜本周内必须人工确认的课程信息】

- 登录 iSpace 或课程群确认：(1) **终稿 PDF + slides PDF + 视频 MP4 的正式截止日期与时区**（课程 PDF 里的 2022 旧日期无效）；(2) **上传入口、文件命名格式、zip/PDF/MP4 大小限制**、是否需要匿名；(3) **四张 100 分 rubric 表（Report / Video / Topic / Code）如何加权合成总评**。确认后把结论追加到本节末尾并在 §9 记一行。

**2026-12-25 收口进展补充（接 D-5 之后，编号不变）**：
- 本分支已新增可复现主图脚本与图文件，`report.tex` 与 `slides.tex` 的缺图/遮挡/硬分页问题已修复；在本机隔离 TeX 2025 用户树（缺包仅装到 `/tmp`，未改系统 TeX 主树）下实测：报告共 6 页、第 5 页末为 Individual Contributions、第 6 页起为 References、0 Overfull；slides 共 7 页、0 Overfull。
- 个人贡献按三人**全流程共同参与、各约三分之一总工作量**书写，每人为一段代表职责加一段连续视频段落（Segment 1：0:00–1:25 / Slides 1–2 归 Xiang Li；Segment 2：1:25–2:55 / Slides 3–4 归 Jukie ZHANG；Segment 3：2:55–4:20 / Slides 5–7 归 Speaker 3）。正文贡献未写 AI 工具名；三人须本人用自己的声音录制各自段。
- **唯一挡在 `--final` 前的人员信息**：第三位组员确认姓名（在本地 gitignored `course/team.tex` 中替换 `[Third member name to be confirmed]`，同步填 `course/report.tex` 的 `\author` 与 `PRESENTATION.md` 的 Speaker 3）。`package.py --final` 现在会同时拒绝旧占位词、待确认短语、方括号姓名标记和少于 3 个 `\item` 的文件，避免误把半成品打成 final。

**2026-12-25 补充更新 2（三部分开放认领版，接上文之后，编号不变）**：
- 用户已决定：当前不再开展新实验，直接基于已完成且核实的结果制作**三部分 PPT**，由三人各自认领一部分（Part 1 / Part 2 / Part 3 顺序固定连续、无交叉）。
- 三部分页码与讲稿对应：Part 1 = Slides 1–2（0:00–1:25，85s，开场已含 Group 23 自我介绍）；Part 2 = Slides 3–4（1:25–2:55，90s）；Part 3 = Slides 5–7（2:55–4:20，85s，含 Open-i 已核实一句流程检查）。三人可各自录自己认领部分的 slides 片段再按 Part 1→2→3 拼接，也可现场连录；每人用本人真实声音。
- `course/PRESENTATION.md` 顶部认领表填齐认领人姓名后，把同样的映射填进本地 `course/team.tex` 末尾 `[Name for Part 1]`、`[Name for Part 2]`、`[Name for Part 3]`（并确认第三位姓名占位），即可通过 `package.py --final` 生成正式报告包。slides PDF 单独编译提交。

