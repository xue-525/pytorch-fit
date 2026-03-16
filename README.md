# pytorch-fit

基于 PyTorch 自动微分的高能物理数据拟合框架，将 SGD 优化器与 iMinuit 的 EDM（Estimated Distance to Minimum）收敛判据相结合，用于高斯分布的参数估计与系统误差（bin-by-bin）约束拟合。

## 项目概览

本项目实现了两种拟合策略：
1. **SGD 拟合**（`torch_helper.py`）：使用 PyTorch SGD 优化器，支持多种学习率调度策略和 EDM 收敛判断
2. **Minuit 拟合**（`minuit_helper.py`）：使用 iMinuit/Migrad 或 SciPy 后端，通过 PyTorch 自动微分提供解析梯度

两种方法共享同一套模型定义（`model.py`）和数据生成器（`data.py`）。

## 模块说明

### `data.py` — 模拟数据生成

生成带有 bin-by-bin 系统误差的高斯分布直方图数据。

**核心函数 `generate_data()`：**
- 在区间 `[L, R]` 上生成 `bins` 个 bin 的高斯分布期望计数
- `seed > 0` 时生成含统计涨落的伪实验数据（Poisson 采样 + 系统误差随机实现）
- `seed = 0` 时生成 Asimov 数据（理论期望值，无统计涨落）
- 系统误差模型：`n_obs = n_exp * (1 + b2b)`，其中 `b2b ~ N(0, b2b_sigma)`
- 返回 `(x, n_obs, N, mu, sigma, b2b, b2b_sigma)`，过滤掉零计数 bin

```python
# 生成伪实验数据
x, n_obs, N, mu, sigma, b2b, b2b_sigma = generate_data(
    num_samples=400000, mu=0, sigma=1, b2b_sigma=0.03, bins=200, seed=42
)
# 生成 Asimov 数据
x, n_obs, N, mu, sigma, b2b, b2b_sigma = generate_data(seed=0)
```

---

### `model.py` — 模型与损失函数定义

定义了高斯拟合模型和 chi-square/Poisson 损失函数。

**`Gaus` 类（`nn.Module`）：**
- 可训练参数：`N`（总事例数）、`mu`（均值）、`sigma`（标准差）、`alpha`（系统误差 nuisance 参数）
- **参数缩放机制**：每个参数除以各自的 `scale` 因子存储（如 `N_scale=6000`），使不同量级的参数在优化器中具有相近的有效学习率
- `forward()` 计算期望计数：`n_exp = N * Gaus(x; mu, sigma) * bin_width * (1 + alpha * sigma_b2b)`
- 使用 `lru_cache` 缓存 `exp` 计算以优化性能（`compute_exp_with_cache`）

**`Loss` 类（`nn.Module`）：**
- 支持两种损失函数（代码中可切换）：
  - Poisson 似然：`sum(n_exp - n_obs + n_obs * log(n_obs / n_exp))`
  - Chi-square：`sum((n_exp - n_obs)^2 / n_obs)`
- 包含 nuisance 参数的 pull term 惩罚项：`sum(alpha^2)`
- 内置调用计数器（`forward_calls`, `backward_calls`, `autograd_grad_calls`）用于性能分析

```python
poisson = Loss(x, n_obs, b2b_sigma)
loss = poisson()        # 前向计算
loss.backward()         # 反向传播
poisson.plot()          # 可视化观测谱 vs 期望谱
```

---

### `torch_helper.py` — SGD 拟合引擎

核心拟合模块，使用 PyTorch SGD 优化器进行参数估计。

**`fit()` 函数关键特性：**

1. **学习率调度**（`use_scheduler=True`）：
   - `plateau`：ReduceLROnPlateau，loss 停滞时自动降低 lr
   - `exponential`：指数衰减
   - `cosine`：余弦退火
   - `step`：固定步数衰减

2. **EDM 收敛判断**（`use_edm=True`）：
   - `approximate`：对角 Hessian 近似（Adam 风格二阶矩估计），速度快
   - `exact`：计算完整 Hessian 矩阵，精度高但计算开销大
   - `hybrid`：两者加权组合（0.7 * exact + 0.3 * approx）
   - 每 10 次迭代检查一次，结合损失历史的 EDM 估计（0.8 * primary + 0.2 * loss_history）

3. **`compute_hessian()` 函数**：通过 `torch.autograd.grad` 逐行计算完整 Hessian 矩阵，用于精确 EDM 计算

```python
x_hist, y_hist, t_hist, lr_hist, model, edm_hist = fit(
    x, n_obs, b2b_sigma,
    n_iter=100000, lr=1e-2,
    use_edm=True, edm_tolerance=1e-7, edm_method='approximate',
    use_scheduler=True, scheduler_type='plateau'
)
```

---

### `minuit_helper.py` — iMinuit 拟合引擎

将 PyTorch 自动微分与 iMinuit 结合的拟合接口。

**`Helper` 类：**
- `__call__(args)`：接收参数向量，更新模型，返回 chi2 值（供 Minuit 调用）
- `grad(args)`：计算解析梯度（通过 `loss.backward()` + 自定义 `grad()` 方法），供 Minuit 使用解析导数加速收敛
- 内部记录每次函数调用和梯度调用的历史（迭代次数、时间、损失值）

**`fit()` 函数：**
- 使用 `Minuit(helper, initial_guess, grad=True)` 进行拟合
- `strategy=2`（最精确）
- 支持 Migrad 和 SciPy CG 两种后端

```python
m, x_hist, y_hist, t_hist = fit(x, n_obs, b2b_sigma, use_scipy=False)
print(m.values)  # 拟合结果
print(m.errors)  # 参数误差
```

---

### `edm_convergence.py` — EDM 收敛判据实现

实现了 iMinuit 风格的 EDM 收敛判断，适配 SGD 优化器。

**核心类：**

- **`DiagEDMTracker`**：对角 Hessian 近似跟踪器
  - 使用 Adam 风格的指数移动平均估计梯度二阶矩：`v = beta2 * v + (1 - beta2) * g^2`
  - EDM 近似：`EDM ≈ 0.5 * sum(g_i^2 / (v_hat_i + eps))`

- **`EDMConvergence`**：EDM 收敛判断主类
  - `compute_edm(gradient, hessian)`：精确计算 `EDM = 0.5 * g^T * H^{-1} * g`（Cholesky 分解求逆）
  - `compute_edm_approximate(gradient, parameters, lr)`：对角近似，带回退机制
  - `compute_edm_from_loss_history(loss_history)`：基于损失二阶差分估计 `EDM ≈ |Δf|^2 / (2|Δ²f|)`
  - `check_convergence(edm)`：iMinuit 标准判据 `EDM < tolerance * 2 * UP`

- **`MinuitEDM`**：iMinuit EDM 计算逻辑的 Python 参考实现

**收敛阈值参考（chi-square 拟合，UP=1.0）：**
| 精度等级 | 阈值 |
|---------|------|
| 标准收敛 | EDM < 2e-4 |
| 高精度 | EDM < 2e-5 |
| 极高精度 | EDM < 2e-6 |

---

### `test_edm_convergence.py` — 测试与基准比较

对比测试脚本，包含：

- **`compare_edm_methods()`**：对比 approximate/exact/hybrid 三种 EDM 方法的收敛速度、耗时和参数精度
- **`compare_learning_rate_methods()`**：对比固定学习率 vs ReduceLROnPlateau vs CosineAnnealing 的拟合效果
- **`demonstrate_edm_physics()`**：输出 EDM 的数学定义和物理意义说明
- 自动生成可视化图表：loss 曲线、EDM 曲线、学习率变化、参数误差对比

---

### `Paper.mplstyle` — Matplotlib 绘图样式

论文级别的 matplotlib 样式配置：Times New Roman 字体、24pt 字号、刻度朝内、图例无边框。

---

### Jupyter Notebooks

- **`kee.ipynb`**：交互式拟合实验笔记本
- **`many_param.ipynb`**：多参数拟合测试（大量 bin-by-bin 参数）
- **`test.ipynb`**：综合测试笔记本

## 依赖

```
torch
numpy
scipy
iminuit
loguru
matplotlib
```

## 快速开始

```python
from data import generate_data
from torch_helper import fit as sgd_fit
from minuit_helper import fit as minuit_fit

# 生成数据
x, n_obs, N, mu, sigma, b2b, b2b_sigma = generate_data(bins=200, seed=42)

# SGD 拟合（带 EDM 收敛判断）
x_hist, y_hist, t_hist, lr_hist, model, edm_hist = sgd_fit(
    x, n_obs, b2b_sigma,
    n_iter=100000, lr=1e-2,
    use_edm=True, edm_tolerance=1e-7
)

# Minuit 拟合（Migrad）
m, x_hist, y_hist, t_hist = minuit_fit(x, n_obs, b2b_sigma)
```

## 项目结构

```
pytorch-fit/
├── data.py                     # 模拟数据生成（高斯 + bin-by-bin 系统误差）
├── model.py                    # Gaus 模型 + Loss 损失函数（nn.Module）
├── torch_helper.py             # SGD 拟合引擎（EDM + 学习率调度）
├── minuit_helper.py            # iMinuit 拟合引擎（解析梯度）
├── edm_convergence.py          # EDM 收敛判据实现
├── test_edm_convergence.py     # 方法对比测试与可视化
├── Paper.mplstyle              # 论文绘图样式
├── kee.ipynb                   # 交互式实验笔记本
├── many_param.ipynb            # 多参数拟合测试
├── test.ipynb                  # 综合测试笔记本
└── README.md                   # 本文件
```
