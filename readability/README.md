# readability/ — 零新数据的「可读性阶梯」分析（A1–A4）

> **状态**：完成（2026-12-23）。只使用仓库里已有的聚合数字，**不使用患者级数据、不重跑模型、不重做 bootstrap**。
> **维护**：李翔（Xiang Li，[@wdsxx-0610](https://github.com/wdsxx-0610)）。修改数字前先读 §6 和 `AGENTS.md` 的硬规则。
>
> **⚠️ LVEF 当前为 provisional：on-file, CI validity under review。** 仓库里 `lvef/results/` 的两个 LVEF 聚合 JSON 仍来自 2026-12-21 旧版评估脚本（CV 前在全训练集 fit 了 `StandardScaler`，且 bootstrap 只筛 `w > 0`、丢掉患者簇重复抽样次数），不能用来支持「四编码器区间均不跨零」。修正版 `lvef/eval_lvef.py` v2 与合成单测已就位，等维护者在私有数据上重跑出正式 JSON。在此之前，A1–A4 与图注中的 LVEF 一律按 provisional 展示。

这个文件夹回答一个不需要新数据就能回答的问题：**冻结胸片编码器「读得出」什么，这种可读性能不能延续到未来事件？** 我们把仓库里已经报告的五个终点放在同一张阶梯图上，并把两件常被忽略的事算清楚——现有样本量最多能检出多大的效应（A2），以及不同终点基线/患病率给 AP 造成了多少错觉（A3）。A4 顺手做了一次数字审计，修正了文档里几处与主表不一致的抄写。

## 1. 一页结论

| 层级 | 终点 | 测试样本 | 代表性 ΔAP（相对基线） | 95% CI | 读法 |
|---|---|---:|---:|---|---|
| 当前影像所见 | 肺水肿 | 170 张（82 阳性） | +0.266 至 +0.358（4 编码器） | 全部不含 0 | 读得出，效应约为 MDE 的 2.1–3.3× |
| 当前影像所见 | 胸腔积液 | 256 张（166 阳性） | +0.212 至 +0.247（4 编码器） | 全部不含 0 | 读得出，效应约为 MDE 的 2.6–3.5× |
| 同期生理指标 | LVEF ≤ 40%† | 190 次住院（47 阳性） | +0.087 至 +0.125（4 编码器） | on-file, CI validity under review（provisional） | on-file 效应约为 MDE 的 0.7–1.9×；CI 有效性待 v2 重跑确认 |
| 未来事件 | 48h 病房恶化 | 198 次住院（26 事件） | −0.005（2 个所见评分） | [−0.075, +0.056] | 观测仅为 MDE 的 0.05×，区间跨 0 |
| 未来事件 | HF 30 天再入院 | 85 次住院（13 事件） | +0.002（2 评分）；−0.110（全局嵌入） | 均跨 0 | 两个评分精确到只排除小效应；全局嵌入区间很宽 |

**一句话**：当前影像上的报告所见 → 同期 LVEF（目前 provisional）→ 48h 病房事件 / HF 30 天再入院，**Δ 的幅度、相对 MDE 的倍数和 AP 天花板闭合比例呈阶梯下降**。这是一条描述性的可读性阶梯，不是跨终点的因果比较：各终点的样本、标签来源、基线都不同，CI 也不是为跨行比较而构造的。

**† LVEF 重跑后的决策规则（预先写死，不为保住三级硬撑）**：

- **保留第三级**：若 v2 重跑后 4 个编码器相对仅投照位的 ΔAP 与 ΔAUROC 95% CI **仍全部不含 0** → LVEF 保留为第三级，去掉 `review_status`（脚本会自动恢复实心 marker 与实线 CI）并更新数字。
- **降级 LVEF**：若 DeiT / Vim（或任一编码器）95% CI 跨零 → LVEF 降为「探索性 / 功效不足」，在 A1 中把 `lvef_le40` 的 `tier` 改为 `"sensitivity"` 移到敏感性表（或移到附图），**主故事收缩成「当前影像所见 vs 未来事件」两层**；不为保住三级去改阈值、换指标或挑区间。

关键派生数字：

- **A2（MDE，80% 功效）**：48h 病房的 ΔAP 区间宽 0.131，反推 SE ≈ 0.0334，MDE₈₀ ≈ 0.094（ΔAUROC 约 0.106）。要把可检出的 ΔAP 降到 0.05，需要约 **3.5× 事件（≈92 事件 / ≈695 住院）**；降到 0.03 需要约 **9.7×（≈254 事件 / ≈1,929 住院）**。HF 再入院两个评分的 MDE₈₀ ≈ 0.012，而全局嵌入的 MDE₈₀ ≈ 0.19–0.22。
- **A3（AP lift / 天花板）**：以随机 AP = 患病率计，水肿 AP lift 为 1.65–1.84×、积液 1.36–1.41×、LVEF≤40 为 1.42–1.57×；48h 与 HF 两个评分行虽然 AP lift 分别有 1.82×、1.85×，但它们的基线 AP 本身已贴近患病率（0.244 vs 0.131；0.281 vs 0.153），而事件数少、CI 宽。按「关闭了多少剩余天花板」Δ/(1−基线) 计：水肿/积液 AP 关闭 56–76%，LVEF 关闭 12–17%，48h 为 −0.7%，HF 两评分仅 +0.3%；HF 全局嵌入为 −15.3%（方向相反，但区间很宽，不能当作确证的负效应）。
- **A4（一致性）**：主表 `tab:ext-matrix` 与 `manuscript.tex` / `course/report.tex` / `course/slides.tex` 一致；`REPORT.md` §2.5、`MANUSCRIPT.md` 与 `COLLAB.md` 里 8 处旧抄写已订正（0.884→0.883、CI 端点、0.271→0.270、0.79–0.92→0.794–0.916（下界更正：0.789 是积液 AUROC，不是 AP））。原因是主表在舍入前计算配对差，而旧稿在舍入后的水平值上做了加减（0.669 + 0.215 = 0.884；0.814 − 0.543 = 0.271）。审计脚本现为 `40/40` 算术检查、`76/76` LVEF JSON 核对、`0` 处旧串命中。

## 2. 四个任务与产出

| 任务 | 脚本 | 产出（均在 `readability/results/`） | 内容 |
|---|---|---|---|
| **A1** 可读性阶梯主图 | `make_figure_a1.py` | `figure_readability_ladder.png`（300 dpi）、`.pdf`、`figure_readability_ladder_plotdata.csv` | 5 个终点 × 可用编码器/评分臂的 ΔAP、ΔAUROC 分面森林图；每行标测试样本量与阳性数/事件数；零线加粗；比较基线分段标注 |
| **A2** 功效 / 最小可检测效应 | `derive_metrics.py` | `mde_table.json`、`mde_table.md` | 40 行（5 个主终点 30 行 + 2 个敏感性终点 10 行）：observed Δ、CI、隐含 SE、MDE₈₀、abs(Δ)/MDE₈₀、CI 是否含 0；48h 样本量外推表 |
| **A3** 患病率 / 天花板校正 | `derive_metrics.py` | `headroom_table.json`、`headroom_table.md` | 40 行：AP lift（AP/患病率）、基线 AP lift、剩余天花板 1−基线、headroom closed（AP 与 AUROC 各一张表） |
| **A4** 数字一致性审计 | `audit_a4.py` | `canonical_numbers.md`、`audit_report.json` | 规范数字表（含来源文件/字段）、订正登记、舍入说明、自动检查结果 |

另有：`source_numbers.json`（所有 on-file 聚合数字的唯一登记表）、`audit_manifest.json`（旧串扫描规则、必含规范串、订正记录）、`test_readability.py`（标准库 unittest）。

## 3. 图怎么读（A1）

- **上三行**（肺水肿、胸腔积液、LVEF≤40%）：每个彩色点是一个冻结编码器**加到 AP/PA 投照位**上的配对差；4 个编码器都画在同一个终点行内，按 y 方向微错开。基线是 projection-only，随机 AUROC = 0.50，随机 AP = 患病率。
- **LVEF 行的 provisional 画法**：LVEF≤40% 目前用**空心 marker + 虚线 CI**、y 轴标签带 `†`，图脚和图例标 **on-file, CI validity under review**；其余两行（水肿、积液）维持实心点 + 实线 CI。`source_numbers.json` 去掉 LVEF 的 `review_status` 后，`make_figure_a1.py` 会自动恢复实线画法。
- **下两行**（48h 病房、HF 30 天再入院）：橙色星号是「两个所见评分」；HF 行多一个蓝色圆点是「NIH 全局嵌入加到结构化基线」。48h 行只有一个臂，因为主比较不是四编码器全嵌入基准；HF 行没有四编码器基准。**空白 = 没跑过**，不是 0，也不是阴性。
- **横向比较要克制**：ΔAP 和 ΔAUROC 的横轴虽然都放在 [−0.48, 0.48]，但不同终点的测试集、患病率、基线、结局定义都不同。图的作用是看同一终点内编码器之间的一致性，以及五行的**整体形状**。
- **HF 全局嵌入的 AUROC 区间跨零**：区间是 −0.272 到 +0.00002，下界为负、上界为很小的正值；eTable 4 特意多给一位小数只是避免把上界四舍五入成 `0.000`，**不表示区间不含零**（A2 表格 `CI excludes 0?` 列为 `no`）。

**英文图注（可直接改写进报告）**

> **Figure X. Readability ladder across five endpoints.** Points show paired differences in average precision (A) and AUROC (B) against each endpoint's baseline; bars show 95% paired patient-bootstrap confidence intervals. The top three endpoints add a frozen encoder to AP/PA projection alone; the 48-hour ward comparison adds two NIH finding scores to laboratories plus projection; the heart-failure readmission comparison adds either the global NIH embedding or two finding scores to a structured clinical baseline. The 48-hour and readmission endpoints were not run as four-encoder benchmarks. Samples, baselines, and outcome definitions differ across rows, so differences are not directly comparable across endpoints. **† LVEF ≤ 40% is provisional (on-file, CI validity under review): open markers and dashed CIs denote intervals from an earlier evaluation script whose CV scaler fitting and cluster-bootstrap weighting are being corrected, pending rerun of `lvef/eval_lvef.py` v2.**

## 4. 公式与口径

- **隐含 SE**：`SE = (CI_high − CI_low) / (2 × 1.959964)`，假设百分位 bootstrap 区间近似对称正态。
- **MDE₈₀**：`(1.959964 + 0.841621) × SE ≈ 1.429 × 半宽`，即双侧 α = 0.05、80% 功效下可检出的最小真实配对差。
- **AP lift**：`AP / prevalence`。常数评分 AP = 患病率，所以 lift = 1 是随机水平。
- **Headroom closed**：`paired Δ / (1 − baseline)`，即从基线到指标上限（1.0）的剩余空间中，该臂移动了多大比例。负值表示朝远离上限的方向移动。
- **样本量外推（仅 48h）**：`events_required = events × (MDE₈₀ / target)²`，`admissions` 按同一倍数放大并向上取整，假设事件比例维持 26/198。是规划用的粗算，不是前瞻性功效分析。
- **舍入**：主表在舍入前算配对差，所以用打印出的水平值相减可能与打印的 Δ 差 0.001（见 A4 §4）。`source_numbers.json` 里水肿/积液/48h/HF 保留 3 位小数，LVEF 水平值保留 4 位、Δ/CI 保留 5 位（来自 JSON 精确值四舍五入）。

## 5. 如何运行

```sh
# 在仓库根目录；A2–A4 与测试只用标准库
python3 -B readability/derive_metrics.py      # 生成 mde_table.*、headroom_table.*
python3 -B readability/audit_a4.py            # 生成 canonical_numbers.md、audit_report.json；失败时退出码 1
python3 -B -m unittest discover -s readability -p 'test_*.py'

# A1 需要 matplotlib（项目 repro 依赖里没有；系统 python 或单独安装）
python3 -B readability/make_figure_a1.py      # 生成 figure_readability_ladder.{png,pdf} 与 plotdata.csv
```

脚本都支持 `--out-dir` 把输出写到别处，便于检查或做 PR 对比；`audit_a4.py` 另外支持 `--repo-root`。`audit_a4.py` 还会检查 `source_numbers.json` 里 LVEF 的 `review_status` 与 `lvef/results/` 磁盘上的 JSON 版本是否同步：旧版 JSON（无 `evaluation_version` 的 v2 标识）必须标 `on_file_ci_validity_under_review`，换成 v2 JSON 后必须显式更新/清除该标记（并重新分级），否则审计 FAIL。所有脚本只读 `readability/` 内的 JSON 与指定文本文件，**不访问 `~/.private/`、`data/`、`runs/` 或任何患者级缓存**。

## 6. 数据来源与规范顺序

| 终点 | 主来源 | 复核来源 |
|---|---|---|
| 肺水肿、胸腔积液 | `course/extended-results.tex` 表 `tab:ext-matrix`（行 50–62）及正文行 42 | `manuscript.tex` Table 2；`course/report.tex`、`course/slides.tex` 同表；`REPORT.md` §2.6；`COLLAB.md` §3.1 |
| LVEF≤40、LVEF≤50（当前 provisional，on-file, CI validity under review） | `lvef/results/lvef_in_le40.aggregate.json`、`lvef_in_le50.aggregate.json` 的 `counts.test`、`view.test`、`{arm}.test`、`{arm}.paired_test_vs_view` | `LVEF-FINDINGS.md` §3；`manuscript.tex` LVEF 小节与 `tab:lvef`；`REPORT.md` 附录 C |
| 48h 病房 | `course/extended-results.tex` 表 `tab:ext-boundary`（行 78–90）与正文行 92 | `REPORT.md` §2.4；`manuscript.tex` `tab:sens` |
| HF 30 天再入院 | `readmission-supplement.tex` eTable 3、eTable 4 | `REPORT.md` 再入院补充说明 |
| 气胸（敏感性） | `REPORT.md` §2.5 表 | `course/extended-results.tex` 行 69；`manuscript.tex` Table 2 |

**规范顺序**：`tab:ext-matrix`（说明「changes are computed before rounding」）优先于任何摘要表；摘要表若与主表冲突，以主表为准并登记到 `audit_manifest.json`。LVEF 以两个 aggregate JSON 为准。**不要**为了「让数字对上」去改动主表或协议；AGENTS.md 的硬规则仍然有效。

## 7. A4 订正记录（2026-12-23）

| 文件 | 位置 | 旧 | 新 |
|---|---|---|---|
| `REPORT.md` | §2.5 表，肺水肿行 | ΔAP `[+0.255, +0.407]`；ΔAUROC `[+0.209, +0.342]` | `[+0.255, +0.408]`；`[+0.209, +0.343]` |
| `REPORT.md` | §2.5 表，积液行 | AP 0.884；ΔAP `[+0.162, +0.267]`；ΔAUROC 0.271 | AP 0.883；`[+0.161, +0.266]`；ΔAUROC 0.270 |
| `MANUSCRIPT.md` | 摘要 Results 段 | `0.884` | `0.883` |
| `MANUSCRIPT.md` | Table 2，Edema 行 | `0.407`；`0.342` | `0.408`；`0.343` |
| `MANUSCRIPT.md` | Table 2，Effusion 行 | `0.884`；`0.162`；`0.267`；`0.271` | `0.883`；`0.161`；`0.266`；`0.270` |
| `COLLAB.md` | TL;DR 与 §1 | 积液 AP `0.884`；编码器 AP `0.79–0.92` | `0.883`；`0.794–0.916`（后由 2026-12-25 复核更正下界） |
| `COLLAB.md` | §3.1 备注 | 水肿 `[+0.255, +0.407]`；积液 `[+0.162, +0.267]` | `[+0.255, +0.408]`；`[+0.161, +0.266]` |

其他 `.tex` 文件（`manuscript.tex`、`course/extended-results.tex`、`course/report.tex`、`course/slides.tex`、`course/extended-report.tex`）本来就是规范值，未改。`REPORT.md` §2.5 的气胸行未改（与主表一致）。逐条原因见 `readability/results/canonical_numbers.md` §3。

## 8. 限制与不要过度解读

- **不是新实验，也不是预注册分析**：所有数字都是 on-file；多个终点共用了已查看过的测试集，区间未做多重比较校正。A2 的 `abs(Δ)/MDE` 不是 p 值；A3 的比值不是显著性检验。
- **A2 的 MDE 依赖正态近似**：百分位 bootstrap 区间在小事件数或偏态下不一定对称；48h 和 HF 的事件数只有 26 和 13，MDE 应看作数量级估计。48h 的外推还假设事件比例、聚类结构和模型校准随样本量不变。
- **A3 的基线不同**：前三行基线是 AP/PA 投照位，48h 是检验＋投照位，HF 是结构化临床变量。headroom closed 更小，部分是因为基线更强（尤其是 48h/HF），不能全归因于影像信息弱。
- **AP 不能跨终点横比**：患病率不同（0.131–0.648），随机 AP 不同；跨行只能看 Δ 相对自身基线和 AP lift。气胸是 17/17 平衡抽样，其 AP/患病率都不可与自然患病率终点比较，因此只放在敏感性表里。
- **48h 的 48 小时不是「48 小时预警」**：4/26 个测试事件发生在拍片后 2 小时内，终点不区分计划/非计划 ICU 转入（见 `REPORT.md` §2.3 后的讨论）。
- **HF 全局嵌入**：AUROC 区间跨 0（−0.272 到 +0.00002，区间包含零），既不能说有害，也不能说无效应；只能说区间很宽、不精确。
- **外部有效性**：Symile-MIMIC 的选片规则、单中心、回顾性；LVEF 只有被开超声的住院有标签（适应证偏倚）。不要把这里的 AUROC 当作诊断性能。

## 9. 给后续任务的接口

- **B 层（多所见、两两编码器、投照位分层、标签不确定性、校准、探针容量、CKA 等）需要新的缓存/标签**；在 T0 完成前不要在这里塞入新终点。拿到新聚合数字后，先在 `source_numbers.json` 追加 endpoint（带 `source` 和 `display`），再跑三个脚本；A1 默认只画 `tier="primary"` 的五个（按 `order` 排序），新增主终点会自动多一行。
- **新数字必须标 [on file] 或 [derived]**；如果是新跑的，另开 PR，写清 seed=42、C 网格、行/类别计数，并遵守 `course/reproduce.py` 的协议。不要用本文件夹的派生值覆盖主表。
- **重跑后检查 `audit_report.json` 的 `ok` 必须为 true**，且 `git diff` 里只应有预期变化的数字/文本。
- **LVEF v2 重跑 JSON 到手后的更新步骤**：
  1. 把新 `lvef_in_le40.aggregate.json` 和 `lvef_in_le50.aggregate.json` 覆盖到 `lvef/results/`（先核对 `evaluation_version` 以 `2-` 开头、`bootstrap_draws` = 2000、`bootstrap_valid` 计数合理）。
  2. 用新 JSON 更新 `source_numbers.json` 中 `lvef_le40` / `lvef_le50` 的 `baseline`、`arms.*.ap/auroc/*_delta/*_ci`、`prevalence` 等数值，并按上面的**决策规则**决定是否移除 `review_status`/`review_note`（保留第三级）或将 `tier` 改为 `"sensitivity"` 并降级为探索性（跨零时）。
  3. 若 LVEF 移出主阶梯，同步把 `test_readability.py` 中主终点数量与行号断言、A1 标题/正文「five endpoints」措辞改成新的主阶梯结构（当前所见 vs 未来事件两层 + LVEF 探索性）。
  4. 依次运行 `python3 -B readability/derive_metrics.py`、`python3 -B readability/audit_a4.py`、`python3 -B readability/make_figure_a1.py` 和全部单测，并同步 `manuscript.tex`、`REPORT.md` 附录 C、`LVEF-FINDINGS.md` 的 LVEF 结论措辞。

## 10. 文件清单

```text
readability/
├── README.md
├── source_numbers.json              # on-file 聚合数字登记（唯一数字来源）
├── audit_manifest.json              # A4 扫描规则、必含串、订正记录
├── common.py                        # 加载与格式化
├── make_figure_a1.py                # A1
├── derive_metrics.py                # A2 + A3
├── audit_a4.py                      # A4
├── test_readability.py              # 标准库 unittest
└── results/
    ├── figure_readability_ladder.png
    ├── figure_readability_ladder.pdf
    ├── figure_readability_ladder_plotdata.csv
    ├── mde_table.json
    ├── mde_table.md
    ├── headroom_table.json
    ├── headroom_table.md
    ├── canonical_numbers.md
    └── audit_report.json
```
