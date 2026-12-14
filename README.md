# ai-learning-log

记录我从零开始补 AI 基础的过程：每天的练习代码、学习笔记、以及阶段性产出。

## 这份仓库是什么

一个 AI 本科生的学习轨迹，不是教程仓库。每天一次 commit，失败和卡住的地方也记在笔记里（见下面「我卡在哪」）。

目标：把数组运算、表格数据处理、微积分直觉、自动微分、PyTorch 训练闭环、Transformer 这一条链走通，最终产出三个可复现的小项目。

**关于 AI 的使用（说明白）**：练习代码由我自己写。笔记里的概念解释、报错排查和 review 借助 AI 完成；`08-llm/` 下有两个**示例脚本**（`step1_tokenizer_demo.py`、`step2_gpt2_tokenizer.py`）由 AI 生成、我运行核对（两个文件首行有标注），其余（`my_tokenizer*.py`、`notes_bpe.py`）是我自己敲的。

## 目录

| 路径 | 内容 |
|---|---|
| `01-array-basics/` | NumPy：形状、索引、切片、布尔掩码、统计 |
| `02-array-advanced/` | 视图与复制、广播、向量化、聚合与 axis |
| `03-pandas/` | 表格数据：筛选、groupby、CSV 读写、缺失值 |
| `04-calculus/` | 导数、数值求导、梯度下降、学习率 |
| `05-micrograd/` | 手写自动微分与反向传播（`Value` 类、闭包、拓扑排序） |
| `06-pytorch/` | PyTorch 对照、训练闭环、`zero_grad` 与 `optim.step` 等价性 |
| `07-mlp-classify/` | 二维分类：线性 vs MLP、决策边界、掩码分区、过拟合、正则化、早停 |
| `08-llm/` | LLM 概念动手：BPE 分词器（从零训练 / 无损化 / 压缩率对比） |
| `reading/` | 读码材料：别人仓库的文件副本（micrograd `engine.py`、pytorch/examples `mnist/main.py`） |
| `topics/` | **专题笔记**：一个主题一篇，可独立阅读 |
| `notes/` | 每日详细笔记（公式、实测数字、踩过的坑） |
| `logs/` | 月度日志与阶段进度 |
| `plan/` | 学习计划与 X Program 课题门槛分析 |

## 专题笔记（`topics/`）

| 文件 | 内容 |
|---|---|
| [`topics/神经网络的理解.md`](topics/神经网络的理解.md) | 两层解释（小白 + 专业）：数据/损失/梯度/反向传播/训练闭环 |
| [`topics/非线性的必要性.md`](topics/非线性的必要性.md) | 分段线性逼近、封闭性、ReLU 与深度、激活函数选择 |
| [`topics/training-loop.md`](topics/training-loop.md) | 一个训练循环从正向到收敛的完整链条 |
| [`topics/宽度与特征.md`](topics/宽度与特征.md) | 宽度买到什么：16 条直线、81 个区域、掩码与分区 |
| [`topics/对于神经网络的进一步理解.md`](topics/对于神经网络的进一步理解.md) | 深度买到什么：区域数 81→340→924、零集弯曲度、数据覆盖与外推 |
| [`topics/LLM数据流.md`](topics/LLM数据流.md) | 从一句话到一个 loss：七步数据流、术语对照、五个踩过的误解（$n$ vs $V$、head 的形状、$V$ 才是被搬运的） |

## 怎么读这个仓库

- 想直接看结论 → `topics/`（5 篇专题，可独立阅读）
- 想看过程和数据 → `notes/`（一天一篇，公式、实测数字、踩过的坑都在里面）
- 想跑代码 → 编号目录里的脚本，点 ▶ 或 `uv run python <路径>` 即可
- 想看进度 → `logs/PROGRESS.md`

## 环境与运行

```bash
# 环境：Python 3.14 + 单一 venv（uv 管理）
uv venv .venv --python 3.14
uv pip install numpy pandas matplotlib opencv-python torch tokenizers

# 运行任一脚本（两种都行）
uv run python 07-mlp-classify/step3_mlp.py
.\.venv\Scripts\python.exe 07-mlp-classify/step3_mlp.py
```

- 只有一个环境：`.venv`（3.14），所有脚本共用；VS Code 里直接点 ▶ 也可以
- `tokenizers` 相关脚本要下 `gpt2` 词表，本机走镜像：脚本里设 `HF_ENDPOINT=https://hf-mirror.com`
- PowerShell 侧禁用了 venv 自动激活（系统禁止运行未签名的 `.ps1`），不影响运行

## 进度

| 周 | 内容 | 状态 |
|---|---|---|
| W1 | micrograd 收尾（`__sub__`/`__pow__`/`__radd__`/`tanh`） | ✅ 11-18 |
| W2 | PyTorch 对拍 + 环境统一 | ✅ 11-19 |
| W3 | 训练闭环 + 二维分类 + loss 曲线 | ✅ 12-03 补齐 |
| **W4–W5（当前）** | **只读不写：读别人代码 + 每天 3 行笔记** | 🚧 12-09 起 |
| W6–W7 | 过拟合、混淆矩阵、P/R/F1、正则化、早停 | ✅ 12-08 |
| W9 | LLM 概念（tokenizer/embedding/attention/softmax/交叉熵） | ✅ 概念完成，动手做分词器 |
| W10–W15 | 微调、复现、打包 | ⬜ |

详细进度见 [`logs/PROGRESS.md`](logs/PROGRESS.md)，每日记录见 [`notes/`](notes/)。
