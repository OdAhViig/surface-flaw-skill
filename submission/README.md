# Surface Flaw Skill — 交卷说明

多视角产品照片的**表面缺陷识别 Skill**：线状痕迹（划痕、擦痕、裂纹）与局部缺损（崩缺、材料缺失、凹坑）。
按「确定性 CV 产候选 → 宿主多模态 agent 裁决 → 脚本量化聚合 → 质量门控」分工，输出可按组比对的结构化报告。

## 交付内容

| 路径 | 说明 |
|---|---|
| `surface-flaw-skill/` | **Skill 本体**（Agent Skills 规范），入口 `SKILL.md` |
| `surface-flaw-skill/scripts/` | 8 个脚本，约 3.8k 行，无网络调用、无模型名、无密钥 |
| `surface-flaw-skill/requirements.txt` | 5 个依赖，全部为二进制 wheel |
| `方案说明.md` | 设计取舍、契约、指标演进与失败分析（1 页） |
| `results/metrics.md` | 30 组 135 视角的量化结果与复现方式 |

## 运行前提

- Python 3.12+（在 3.12.10 / 3.12.14 上验证）
- 依赖：`pip install -r surface-flaw-skill/requirements.txt`（numpy / opencv-python-headless / scikit-image / scipy / pillow）
- **宿主 agent 必须能读图**：Skill 步骤 0 用探针图自检，失败会明确退出，不会静默降级
- 输入目录：`images/item-pXX/view-YY.png`，一组一个文件夹，视角数不限

## 快速开始

```bash
pip install -r surface-flaw-skill/requirements.txt

# 0) 读图自检：生成探针图 -> 看图写 answer.json -> 校验（非 0 退出即停止）
python3 surface-flaw-skill/scripts/probe.py generate --out runs/probe
python3 surface-flaw-skill/scripts/probe.py check --out runs/probe

# 1) 确定性 CV 阶段（清单 -> 分割 -> 候选 -> 脚本自动提案）
python3 surface-flaw-skill/scripts/pipeline.py --input images --out runs

# 2) 宿主 agent 读 runs/candidates/questions.json 与 view sheet，
#    对每个候选写 runs/candidates/judgments.json（不增不漏）

# 3) 收口：分档、标注图、参考分
python3 surface-flaw-skill/scripts/finalize.py --input images \
  --candidates runs/candidates/candidates.json \
  --judgments runs/candidates/judgments.json \
  --segment runs/segment/segment.json --out runs/final
```

- **Windows**：`python3` 换成 `py -3` 或 `.venv\Scripts\python.exe`；JSON 允许带 BOM。
- **装到 Agent**：把 `surface-flaw-skill/` 复制或软链到宿主 skills 目录（如
  `<project>/.claude/skills/surface-flaw-skill/`），工作目录切到含 `images/` 的位置。
- 完整契约（参数、判定口径、失败处理、已知限制）见 `surface-flaw-skill/SKILL.md`。

## 输出

- `runs/final/final.json`：全组结果 + `run_meta`
- `runs/final/<group>/report.json`：`object` / `defects[]` / `rejected[]` / `pending[]` / `summary` / `views[]` / `derived_score`
- `runs/final/<group>/annotated/*.jpg`：缺陷框与被拒候选的可视化

`defects[]` 里每个记录带 `bbox`（原图像素）、`measure`（面积/长度/宽度/`size_ratio`）、`tier`
（`confirmed` / `below_threshold` / `unjudgeable`）、`confidence`、`evidence_views`。

## 结果摘要（30 组 135 视角，冻结点真值 181 点）

| 指标 | 数值 |
|---|---|
| 候选数 | 662（base 548 + 自动提案 114） |
| 点召回 | **75/181 = 41.44%** |
| 整条漏检视角 | 20 |
| 干净视角有候选 | 65（由宿主逐条裁决，最终 `rejected[]` 记录理由） |

方法与逐桶/失败模式见 `results/metrics.md`。Skill 的 `Limits` 章节写明了未验证项与残余风险，不做无依据的承诺。

## 已知限制（摘要）

- 召回集中在中等尺度以上；**小件**（D<200，p10/p26）与**低对比锯片**（p08/p09）仍有整条漏检。
- 无物理标定，只报像素与比例，不报 mm。
- `under_threshold` 与 `unjudgeable` 不等于"无缺陷"，报告如实分档。
- 判定由宿主 agent 完成，本包不内置模型、不联网。
