# 2024 数模国赛 B 题：生产过程中的决策问题

这是一个完整、可复现、以论文交付为目标的 Python 项目。主线是：

> 随时有效统计推断 → 状态保持的闭环优化 → 后验场景检验 → 实现一致性验证

最终论文位于 [`outputs/pdf/2024.pdf`](outputs/pdf/2024.pdf)，LaTeX 源稿位于 [`paper/main.tex`](paper/main.tex)。仓库只保留源码、测试和最终论文；数据、表格与图件均由统一流水线按需重建。

## 已完成结果

- 问题 1：双证据过程（e-process）序贯抽样；工程上限取 700。在选定证据过程方案族、5%/15% 效率设计点和功效约束下，最小共同截尾点为 689；按上限 700 计算时，两设计点的 ASN 为 138.72/244.57。
- 问题 2：16 状态吸收马尔可夫奖励模型，完整枚举 64 个策略。六种情形的代表性最优位串为：
  `100101, 110100, 101101, 111100, 010110, 000000`。
- 问题 3：装配树 Pareto 动态规划 + 65,536 策略全枚举交叉核对。在题设参数和当前 16 位静态策略集合内，唯一最优位串为 `11111111|111|111|0|1`，单位合格交付利润 60.2222 元。
- 问题 4：Jeffreys-Beta 后验 + 512 个 Sobol 场景；在每项抽检 200 件的透明校准设定下，问题 2、3 的名义最优策略均保持不变，问题 3 策略的场景最优频率为 502/512。
- 验证：14 项自动化测试通过；问题 2 六种情形和问题 3 均完成 10 万次独立仿真。该结果验证数学递推与程序实现的一致性，不替代现实数据验证。

## 按问题分别运行

核心求解代码已按数学建模论文的四个问题重构为：

- `src/b_problem/problem_1.py`：抽样检验；
- `src/b_problem/problem_2.py`：两零件闭环决策；
- `src/b_problem/problem_3.py`：多工序装配树；
- `src/b_problem/problem_4.py`：Beta 后验场景重算。

四个文件均可独立运行，只计算本问并在 `outputs/data/` 写入对应的
`problem1_summary.json` 至 `problem4_summary.json`：

```powershell
conda activate msm
python -m b_problem.problem_1 --project-root .
python -m b_problem.problem_2 --project-root .
python -m b_problem.problem_3 --project-root .
python -m b_problem.problem_4 --project-root .
```

安装为可编辑项目后，也可以直接使用 `problem_1`、`problem_2`、
`problem_3`、`problem_4` 四个命令。变量名和公式符号保留英文，代码注释、
文档字符串、异常信息和控制台提示均使用中文。

## 运行环境

已按用户指定使用 Conda 环境 `msm`：

```powershell
conda activate msm
python -m pip install -e ".[dev]"
python -m b_problem.cli --project-root .
python -m pytest
```

重新生成全部论文数据、表格和图件并编译论文：

```powershell
conda activate msm
python -m b_problem.cli --project-root .
Set-Location paper
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
Copy-Item main.pdf ../outputs/pdf/2024.pdf -Force
```

统一流水线会自动创建 `outputs/data/`、`outputs/tables/` 和
`outputs/figures/`。这些均为可重复生成的中间结果，不作为精简交付内容保留。

## 项目结构

```text
b_problem_project/
├─ config/problem.yaml              # 全部题设参数、随机种子、后验配置
├─ src/b_problem/
│  ├─ problem_1.py                  # 问题 1：证据过程、固定二项、OC/ASN
│  ├─ problem_2.py                  # 问题 2：16 状态马尔可夫奖励模型
│  ├─ problem_3.py                  # 问题 3：树形 DP、全枚举、场景评估
│  ├─ problem_4.py                  # 问题 4：Beta 后验与 Sobol 场景优化
│  ├─ data.py                       # 公共数据结构与配置读取
│  ├─ simulation.py                 # 公共仿真验证
│  ├─ plotting.py                   # 公共论文绘图
│  ├─ pipeline.py                   # 一键复算四问并生成论文材料
│  └─ cli.py                        # 一键运行入口
├─ tests/                           # 14 项回归与一致性测试
├─ paper/main.tex                   # 完整中文论文源稿
└─ outputs/
   └─ pdf/2024.pdf                  # 唯一保留的最终论文
```

## 关键建模口径

1. 利润按“最终完成一份合格客户订单”计算，售价只计一次；替换品制造成本递归累计。
2. 拆解不损伤零件，物理次品属性不会因为拆解而重置。
3. 通过完全检测的零件保留确定合格信息，不做无信息价值的重复检测。
4. 闭环中若未检次品可能被永久复用，则该策略的期望成本为无穷，判为非适当策略。
5. 问题 4 没有给实际样本量和次品数。数值稿采用每个参数抽检 200 件、观测比例等于题设比例的透明校准场景；拿到真实数据后替换 `n,d` 即可。

## 运行后生成的输出

- `outputs/tables/problem1_*`：抽样边界、OC/ASN、固定方案与容忍带敏感性。
- `outputs/tables/problem2_*`：64 策略结果、六种最优决策、成本分解与仿真。
- `outputs/tables/problem3_*`：65,536 策略排序、最优成本分解和仿真。
- `outputs/tables/problem4_*`：后验参数、后验策略、利润分位数和有限场景最优频率。
- `outputs/data/results_summary.json`：论文核心数字的统一汇总。

上述目录和文件均可由 `python -m b_problem.cli --project-root .` 重新生成。

固定随机种子为 `20240902`。解析优化不依赖随机种子；随机数仅用于仿真验证和扰动 Sobol 后验场景。
