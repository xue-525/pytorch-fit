# pytorch-fit

用 PyTorch 实现的**可微拟合（fit）原型**，核心目标是：在保证拟合精度的前提下，探索和对比多种策略来**加速拟合程序**（尤其是高维/带系统误差参数的拟合）。

## 1. 主要目的与加速策略

### 1.1 主要目的：加速拟合程序

本项目把“谱拟合/参数估计”写成 PyTorch 计算图（`model.py`），从而可以用不同优化器（SGD / L-BFGS）以及 iMinuit 的传统拟合路线进行对比：

- **速度**：每个策略的迭代开销、收敛步数、总耗时
- **稳定性**：是否容易发散/卡住、是否对超参敏感
- **精度**：最终参数、损失、以及 EDM 收敛判据（可选）

### 1.2 不同拟合策略

#### A) 传统 iMinuit（参考基准）
- **入口**：`minuit_helper.py`
- **特点**：
  - 基于 Minuit/MIGRAD 的经典拟合流程，工程成熟
  - 通常对低维/中维问题表现很好

#### B) 基于 PyTorch 的 L-BFGS（拟牛顿法）
- **入口**：`torch_helper.py::fit()`（当前实现为 L-BFGS）
- **特点**：
  - 对平滑目标函数通常**收敛更快**（外迭代次数较少）
  - 但每次 `step()` 内部可能做多次函数评估/线搜索，因此 `forward/backward` 次数可能明显大于外迭代次数

#### C) 基于 PyTorch 的 SGD（随机梯度下降）
- **入口**：历史版本/对比实验中使用（见 `test_edm_convergence.py`、Notebook 记录）
- **特点**：
  - 单步便宜，适合大规模/噪声梯度场景
  - 通常需要更多迭代步数与调参（学习率/调度器等）

### 1.3 计算层面的加速：缓存 exp 计算（可选）

`model.py` 中高斯期望谱包含 `exp()`（数值计算热点）。本项目实现了基于 `functools.lru_cache` 的缓存接口：

- **位置**：`model.py::compute_exp_with_cache()`，并在 `Gaus.forward()` 中调用
- **目标**：当拟合过程中出现“相同参数重复计算”时，减少重复 `exp()` 计算开销
- **注意**：需要保持 autograd 梯度正确性；在需要梯度时通常仍需按计算图重新计算（缓存主要用于无梯度/重复评估等场景）

## 2. 代码结构（每个文件的意义与作用）

### 2.1 核心代码

- **`model.py`**：
  - `Gaus`：高斯谱模型（带归一化 `N`、均值 `mu`、宽度 `sigma`，以及按 bin 的系统项 `alpha`/`b2b`）
  - `Loss`：损失函数（当前实现为 \(\chi^2\) 形式 + pull 项）
  - `compute_exp_with_cache()`：对 `exp()` 计算做 LRU 缓存（可选加速点）

- **`torch_helper.py`**：
  - `fit()`：用 PyTorch 优化器做拟合（当前为 **L-BFGS** 实现），记录迭代历史（loss/time/lr/EDM）
  - `compute_hessian()`：用 autograd 计算 Hessian（主要用于 EDM 的 `exact/hybrid` 方案，成本较高）

- **`edm_convergence.py`**：
  - `EDMConvergence`：EDM（Estimated Distance to Minimum）计算与收敛判据
  - `integrate_edm_with_sgd()`：示例/参考：如何把 EDM 判据接入基于梯度的优化流程

- **`minuit_helper.py`**：
  - iMinuit 拟合封装（作为传统策略/对照基准）

- **`data.py`**：
  - `generate_data()`：生成（或 Asimov）伪数据，用于验证拟合收敛与对比不同策略

### 2.2 实验与对比脚本 / Notebook

- **`test_edm_convergence.py`**：
  - 对比不同 EDM 计算方法（approximate / exact / hybrid）
  - 对比不同优化/学习率策略（脚本中包含实验流程）

- **`test.ipynb` / `kee.ipynb` / `many_param.ipynb`**：
  - 交互式实验记录：调参、画图、对比不同方法收敛曲线等

### 2.3 输出图与样式

- **`*.png`**：
  - 运行脚本/Notebook 生成的结果图（loss/edm/learning rate 随迭代变化等）
- **`Paper.mplstyle`**：
  - matplotlib 作图风格文件（用于统一论文/报告风格）

### 2.4 其他

- **`log/`**：
  - 运行日志输出目录（若存在）
- **`edm_convergence_backup.py`**：
  - 历史备份文件（可用于对照/回滚）

## 快速开始（最小示例）

在 Python 中直接调用 PyTorch 版本拟合：

```python
import torch
from data import generate_data
from torch_helper import fit

torch.set_default_dtype(torch.float64)
x, n_obs, *_ , b2b_sigma = generate_data(bins=200, seed=1)

# L-BFGS 拟合
xs, ys, ts, lrs, model, edm = fit(
    x, n_obs, b2b_sigma,
    n_iter=200,
    lr=1.0,
    use_edm=False,
)
```

如需 iMinuit 基准拟合：

```python
from minuit_helper import fit as minuit_fit
m, xs, ys, ts = minuit_fit(x, n_obs, b2b_sigma)
```
