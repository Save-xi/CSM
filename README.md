# CSM 数学建模工作区

本仓库用于长期保存数学建模训练、竞赛题目、研究笔记、求解代码、论文源稿和最终交付成果。不同题目按独立目录组织，避免多个项目的依赖、数据和输出相互混杂。

## 当前内容

- `1/`：2024 年全国大学生数学建模竞赛 B 题原题、深度研究报告及优秀论文对比笔记。
- `b_problem_project/`：B 题“生产过程中的决策问题”完整 Python 项目，包含四问求解、统一绘图、仿真验证、自动化测试、中文论文源稿和最终 PDF。

当前 B 题项目的详细模型、环境配置和运行命令见 [`b_problem_project/README.md`](b_problem_project/README.md)。

## 新项目组织约定

后续每个建模题目单独建立一个目录，建议至少包含：

```text
project_name/
├─ config/        # 参数与实验配置
├─ src/           # 模型和算法代码
├─ tests/         # 回归与一致性测试
├─ paper/         # 论文源稿
├─ outputs/pdf/   # 最终论文或报告
├─ pyproject.toml
└─ README.md
```

版本库保留不可替代的原始资料、源码、配置、测试、论文源稿和最终成果；缓存、临时渲染文件、程序可重复生成的数据/表格/图片以及重复压缩包不提交。

## 当前项目运行

```powershell
cd b_problem_project
conda activate msm
python -m pip install -e ".[dev]"
python -m b_problem.cli --project-root .
```

分别运行四问时，将入口替换为 `b_problem.problem_1` 至 `b_problem.problem_4`。
