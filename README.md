# surface-flaw-skill

多视角产品照片的表面缺陷检测 Skill（面试题交付物）：识别线状痕迹（划痕、擦痕、裂纹）
与局部缺损（崩缺、材料缺失、凹坑），按组输出可量化报告与标注图。

## 入口

交付的 Skill 是 **`surface-flaw-skill/`** 目录，入口文件 `surface-flaw-skill/SKILL.md`
（Agent Skills 规范，`name: surface-flaw-skill`）。仓库根目录的其余文件是开发文档、
真值与审计脚本，运行 Skill 时不需要。

## 快速开始

```bash
# 1) 依赖：Python 3.12+，装 requirements.txt（numpy / opencv-python-headless /
#    scikit-image / scipy / pillow）
python3 -m pip install -r requirements.txt

# 2) 工作目录需同时含 images/ 与 surface-flaw-skill/
#    images/item-pXX/view-YY.png，一组一个文件夹（张数不限）

# 3) 读图自检：生成拼图 -> 看图写 answer.json -> 校验（非 0 退出即停止）
python3 surface-flaw-skill/scripts/probe.py generate --out runs/probe
python3 surface-flaw-skill/scripts/probe.py check --out runs/probe

# 4) 确定性 CV 阶段：清单 -> 分割 -> 候选 -> 脚本自动提案
python3 surface-flaw-skill/scripts/pipeline.py --input images --out runs

# 5) 宿主 agent 读 runs/candidates/questions.json 与 view sheet，
#    对每个候选写 runs/candidates/judgments.json（不增不漏）

# 6) 收口：分档、标注图、参考分
python3 surface-flaw-skill/scripts/finalize.py --input images \
  --candidates runs/candidates/candidates.json \
  --judgments runs/candidates/judgments.json \
  --segment runs/segment/segment.json --out runs/final
```

- **Windows**：把 `python3` 换成 `py -3` 或 `.venv\Scripts\python.exe`（机器上没有
  `python3` 这个命令）；Skill 读 JSON 时接受带 BOM 的文件，PowerShell 写出的
  `answer.json` / `judgments.json` 可直接用。
- **装到本地 Agent**：把 `surface-flaw-skill/` 整个目录复制或软链到宿主的 skills
  目录（如 `<project>/.claude/skills/surface-flaw-skill/`），工作目录切到含 `images/`
  的位置，脚本路径按实际安装位置调整。
- 完整契约（参数、判定口径、失败处理、已知限制）见 `surface-flaw-skill/SKILL.md`。

## 不含什么

`images/`（题目素材，约 129MB）与 `runs/`（运行产物）按 `.gitignore` 不入库；
`truth/` 只含标注与审计脚本，可复算但需要本地图片。

## 文档

| 文件 | 内容 |
|---|---|
| `面试题.md` | 题目原文 |
| `范围合同.md` | 本阶段目标、不做清单、预算与退出条件 |
| `范围合同-召回阶段.md` | 召回阶段的授权范围、4 个实验与验收线（当前生效） |
| `交接.md` | 当前状态、决策、残余风险、未验证项 |
| `阶段性成果.md` | 设计、调研与判定标准主文档 |
| `实验记录.md` | 逐次实验过程与结论 |
| `truth/` | 135 视角真值、盲评页、召回/校准/评分脚本 |
