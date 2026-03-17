# L-BFGS vs SGD 优化算法对比

## 1. SGD (Stochastic Gradient Descent)

### 基本思想

沿负梯度方向迭代更新参数，是最简单的一阶优化方法。

### 数学公式

$$
\theta_{t+1} = \theta_t - \eta \nabla f(\theta_t)
$$

其中：
- $\theta_t$ ：第 $t$ 步的参数
- $\eta$ ：学习率（步长）
- $\nabla f(\theta_t)$ ：损失函数在 $\theta_t$ 处的梯度

### 带动量的 SGD (Momentum)

$$
v_{t+1} = \mu v_t + \nabla f(\theta_t)
$$

$$
\theta_{t+1} = \theta_t - \eta v_{t+1}
$$

其中 $\mu \in [0, 1)$ 为动量系数，$v_t$ 为速度（历史梯度的指数加权平均）。

---

## 2. L-BFGS (Limited-memory Broyden-Fletcher-Goldfarb-Shanno)

### 基本思想

L-BFGS 是一种拟牛顿法（quasi-Newton method）。牛顿法利用二阶导数（Hessian 矩阵）信息来确定更优的搜索方向，L-BFGS 通过存储最近 $m$ 步的梯度差来**隐式近似** Hessian 逆矩阵，避免了直接计算和存储完整 Hessian。

### 牛顿法回顾

标准牛顿法的更新公式：

$$
\theta_{t+1} = \theta_t - H_t^{-1} \nabla f(\theta_t)
$$

其中 $H_t = \nabla^2 f(\theta_t)$ 为 Hessian 矩阵。搜索方向 $d_t = -H_t^{-1} \nabla f(\theta_t)$ 是在当前点对函数做二阶 Taylor 展开后求极小值得到的方向。

**问题**：计算和存储 $n \times n$ 的 Hessian 矩阵代价为 $O(n^2)$，求逆为 $O(n^3)$，对高维问题不可行。

### BFGS 拟牛顿法

用矩阵 $B_t \approx H_t^{-1}$ 来近似 Hessian 逆矩阵。定义：

$$
s_t = \theta_{t+1} - \theta_t, \quad y_t = \nabla f(\theta_{t+1}) - \nabla f(\theta_t)
$$

BFGS 更新公式（满足割线条件 $B_{t+1} y_t = s_t$）：

$$
B_{t+1} = \left(I - \rho_t s_t y_t^T\right) B_t \left(I - \rho_t y_t s_t^T\right) + \rho_t s_t s_t^T
$$

其中 $\rho_t = \frac{1}{y_t^T s_t}$。

**问题**：仍需存储 $n \times n$ 的矩阵 $B_t$。

### L-BFGS 的改进

L-BFGS 不显式存储 $B_t$，而是只保存最近 $m$ 步的 $\{s_i, y_i\}$ 对（通常 $m = 5 \sim 20$），通过 **two-loop recursion** 算法隐式计算 $B_t \nabla f(\theta_t)$：

**Two-Loop Recursion 算法**：

```
输入：当前梯度 g = ∇f(θ_t)，最近 m 步的 {s_i, y_i}

# 第一个循环（从新到旧）
q = g
for i = t-1, t-2, ..., t-m:
    α_i = ρ_i * s_i^T * q
    q = q - α_i * y_i

# 初始 Hessian 近似
r = H_0 * q    （通常取 H_0 = (y_{t-1}^T s_{t-1}) / (y_{t-1}^T y_{t-1}) * I）

# 第二个循环（从旧到新）
for i = t-m, t-m+1, ..., t-1:
    β = ρ_i * y_i^T * r
    r = r + s_i * (α_i - β)

输出：搜索方向 d = -r
```

存储量从 $O(n^2)$ 降为 $O(mn)$，计算量从 $O(n^2)$ 降为 $O(mn)$。

### 线搜索 (Line Search)

L-BFGS 在确定方向 $d_t$ 后，还需沿该方向做线搜索确定步长 $\alpha_t$：

$$
\theta_{t+1} = \theta_t + \alpha_t d_t
$$

通常使用 Wolfe 条件选择 $\alpha_t$：

1. **充分下降条件 (Armijo)**：$f(\theta_t + \alpha d_t) \le f(\theta_t) + c_1 \alpha \nabla f(\theta_t)^T d_t$
2. **曲率条件**：$\nabla f(\theta_t + \alpha d_t)^T d_t \ge c_2 \nabla f(\theta_t)^T d_t$

其中 $0 < c_1 < c_2 < 1$。

---

## 3. 核心区别对比

| 特性 | SGD | L-BFGS |
|---|---|---|
| **阶数** | 一阶（只用梯度） | 拟二阶（近似 Hessian 逆） |
| **搜索方向** | $d = -\nabla f$ | $d = -B_t \nabla f$（经曲率修正） |
| **步长选择** | 固定学习率或调度器 | 线搜索（Wolfe 条件） |
| **收敛速度** | 线性收敛 $O(1/t)$ | 超线性收敛 |
| **每步代价** | $O(n)$ | $O(mn)$（$m$ 为历史步数） |
| **内存** | $O(n)$ | $O(mn)$ |
| **超参数** | 学习率 $\eta$、动量 $\mu$ 等 | 历史步数 $m$、线搜索参数 |
| **适用场景** | 大规模数据、深度学习 | 中小规模、精确优化（如物理拟合） |

---

## 4. 几何直觉

**SGD** 像一个只看地面坡度的登山者——只知道"哪边最陡"就往哪走，步长固定。在窄长山谷（条件数大的问题）中会反复震荡。

**L-BFGS** 像一个能感知地形曲率的登山者——不仅知道坡度，还能估计山谷的形状和宽窄，从而自适应地调整步长和方向。在同样的窄长山谷中可以直接沿谷底前进。

数学上，对于二次函数 $f(\theta) = \frac{1}{2}\theta^T A \theta$：
- SGD 的收敛速率取决于 $A$ 的条件数 $\kappa = \lambda_{\max}/\lambda_{\min}$：$O\left(\frac{\kappa - 1}{\kappa + 1}\right)^t$
- 牛顿法（L-BFGS 的理想情况）一步即可精确到达极小值

---

## 5. 在本项目（pytorch-fit）中的选择

本项目是高能物理中的谱拟合问题，参数量较少（N、mu、sigma + bin-by-bin 系统误差），损失函数光滑且可全量计算（非随机）。这种场景下：

- **L-BFGS** 更适合：收敛快、精度高、不需要调学习率
- **SGD** 需要仔细调参（学习率、动量），收敛慢，但实现简单，适合用于对比和教学
