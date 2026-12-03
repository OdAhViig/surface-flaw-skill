# 整条漏检审计（135 视角视角级真值）

目标：找出「有真实缺陷，但整条缺陷没有任何候选覆盖」的视角。候选级判定只能衡量 precision，看不到整条漏检；本审计对 `runs/full30` 的全部 30 组 135 个视角做一次视角级复核，结果同时作为阶段 9 的人工抽查和后续回归真值。阶段 9 全量回归已于 2026-12-04 完成（点召回 60/181、整条漏检 22 视角，见 `交接.md` §8.11）。

> 当前阶段的范围、预算与退出条件见 `../范围合同.md`。真值集 v1 已冻结（2026-12-03）；新视角或新标注放 `truth/v2/`，不与 v1 混算。

## 文件

| 文件 | 作用 |
|---|---|
| `review.html` | 盲评界面：逐视角看原图，点缺陷中心、选类型，导出 `views_truth.json` |
| `review_template.html` | 盲评界面模板，`build_review.py` 的输入（`review.html` 由它生成） |
| `views.template.json` | 135 条空模板（风险顺序），也是 HTML/CSV 的视角清单来源 |
| `views.csv` | 不用 HTML 时的表格版；填完用 `csv_to_json.py` 转换 |
| `views_truth.json` | 首轮标注结果（78 clean / 48 defect / 9 unsure，181 点），审计与盲法评分共用 |
| `risk_manifest.json` | 风险标记与排序依据，**标注前不要打开**，避免锚定 |
| `build_review.py` | 从 `runs/full30` 重新生成以上材料 |
| `csv_to_json.py` | `views.csv` → `views_truth.json` |
| `audit_recall.py` | 真值 vs 候选，输出整条漏检、未覆盖缺陷点、按组/类型/D 桶统计 |
| `blind_eval_protocol.md` | 盲法对照实验的预注册（样本、指标、阈值、决策规则） |
| `build_blind_eval.py` | 生成仓库外的盲评包（42 视角、无真值/候选），映射写入 `runs/blind_eval_2026-12-03/manifest.json` |
| `score_blind_eval.py` | 读取盲评输出并评分，写 `runs/blind_eval_2026-12-03/report.md` |
| `calibration_protocol.md` | 阶段 7 校准的预注册（`N_min`/`r1` 的匹配规则、指标、扫描与选择规则、停止条件） |
| `calibrate_stage7.py` | 阶段 7 校准脚本：主 PR 曲线、`N_min` 扫描、S1–S6 敏感性、按来源 TP/FP、group bootstrap、完整候选↔点匹配；输出 `runs/stage7_calibration/` |

`images/`、`runs/` 不入库；`views_truth.json` 只含标签和坐标，可以入库。重新运行 `build_review.py` 时，如果 `views.csv` 已有标签或 `views_truth.json` 已存在会拒绝覆盖；确认重建用 `--force`。

## 标注口径

先读本节再开始；有疑问的视角标 `unsure`，不要猜。

**算缺陷**：材料缺失/崩边（missing_material、chip）、裂纹（crack）、划伤/擦伤（scratch、scuff）、凹坑（dent）、表面污染（contamination）、其他肉眼可见的物理表面异常。

**不算缺陷**：设计特征（引脚、端帽压接环/缝、模痕、文字、边缘轮廓）、光照（高光、反光、阴影）、背景纹理、正常色差。拿不准时标 `unsure`（界面按 `C`）并写备注。

**位置**：点缺陷中心即可，不需要画 bbox。同一视角多个缺陷就点多个点。

**严重度**：`major` 明显/影响功能或外观；`minor` 轻微但真实。校准只看真假，严重度仅作参考。

**盲评要求**：不要先看 `runs/*/judgments.json`、`final.json` 或 `risk_manifest.json`。风险顺序只用于减少翻图成本，界面不显示候选数和现有判定。

## 方式 A：网页盲评（推荐）

```bash
open truth/review.html
```

- 浏览：`←` / `→` 翻视角，`Z` 无缺陷，`X` 有缺陷，`C` 不确定。
- 点图记录缺陷中心；先选类型和程度，再点。小缺陷切「100%」查看。
- 顶部填标注人；进度自动存浏览器本地存储。
- 完成后点「导出 views_truth.json」，保存到 `truth/views_truth.json`。
- 换浏览器/清缓存前务必导出；也可用「导入」恢复。

## 方式 B：表格盲评

填 `truth/views.csv`：

```text
label  : clean | defect | unsure | 留空
defects: 一个或多个，分号分隔；每项 type@x,y@severity
         例：scratch@812,1200@major
             missing_material@500,640@major;scratch@700,900
```

坐标是原图像素，按该图实际分辨率（常见 1700、2028、2160，组间不统一；不要按固定 1700 校验）。填完：

```bash
python truth/csv_to_json.py --reviewer 你的名字
```

## 跑审计

```bash
python truth/audit_recall.py \
  --truth truth/views_truth.json \
  --candidates runs/full30_rel/candidates.json \
  --segment runs/full30/segment/segment.json \
  --out runs/truth_audit
```

输出：

- `runs/truth_audit/report.md`：摘要、整条漏检视角、未覆盖缺陷点、按类型/D 桶统计；
- `report.json`：同内容结构化；
- 干净视角但有候选的列表（潜在误报，供后续 precision 校准）。

匹配口径：缺陷点落在任一候选 bbox 内即算覆盖；`--margin 5` 可放宽 5px，默认 0。整条漏检 = 该视角所有缺陷点都没被任何候选覆盖。

**候选口径**：`runs/full30_rel` 只含脚本链路（`-cN` 基础候选 + `-aN` 自动提案），不含 `propose.py` 的 `-pN` agent 回退提案。因此这里的「整条漏检」是**脚本链路漏检**，不等于最终交付漏检；已知 p04 view-03、p11 就是靠 agent 粗框补上的。审计后要把漏检视角交给 agent 回退再测一次覆盖率，或把已有的 `-pN` 候选并入候选集。

可选：`--require-complete` 在有未标/无效视角时返回非零，适合作为阶段 9 的门禁。

## 标注后的决策规则（防止反复改逻辑）

1. **有候选但未覆盖点/被判拒绝** → 属于判定或阈值问题，调 `r1/r2/N_min`/prompt，不改检测代码。
2. **整条漏检，且同一模式 ≥3 视角或 ≥2 组** → 允许改一次检测逻辑；改完用 135 视角全量回归。
3. **整条漏检但属孤立个例** → 不改全局检测；走 `propose.py` 的 agent 粗框回退，并在报告记录残余风险。
4. 任何修复都把对应视角加入本真值集；以后先跑本审计再合并。

## 盲法对照（agent-only vs 脚本链路）

评测目录在仓库外（默认 `/Users/finlaas/blind-eval-2026-12-03/`）；注意其父目录是 home，本仓库是兄弟目录，因此盲法依赖 `INSTRUCTIONS.md` 禁止越界 + `run_log.md` 审计，不能声称「父目录无答案」。目录内只放无元数据 PNG 和中性说明，**不放真值、候选、判定**。控制组口径：`build_blind_eval.py` 选取的是「脚本至少覆盖一个缺陷点」的视角，不是「全部点覆盖」；首轮 10 个对照中 5 个全点覆盖、5 个部分覆盖。新会话在该目录跑完后，回仓库评分：

```bash
.venv/bin/python truth/score_blind_eval.py \
  --agent /Users/finlaas/blind-eval-2026-12-03/results/agent_boxes.json \
  --manifest runs/blind_eval_2026-12-03/manifest.json \
  --out runs/blind_eval_2026-12-03
```

评分前检查 `results/run_log.md` 有无越界读取，有则作废该次运行。首轮结果与解读见 `交接.md` §8.8、`实验记录.md` 7.20。

首轮 20 项 agent/人工不一致已按 `实验记录.md` 7.23 / `交接.md` §8.9 裁决：p08 5 项高倍 4x+CLAHE 仍不可见，标 unsure / 倾向标签噪声；p10+p26 6 项归档 unsure；其余 9 项人工对。**裁决不回改主指标，也不改 `views_truth.json` v1 标签。**

## 成本

135 视角，视角级判断约 30–60 秒/个，预计 2–4 小时；只标缺陷点和类型，不画 mask。
