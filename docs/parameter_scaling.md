# Gaus 模型参数缩放的数学原理

## 1. 问题背景：SGD 中的参数量级不匹配

在 `Gaus` 模型中，物理参数的典型量级差异巨大：

| 参数 | 物理含义 | 典型值 | 量级 |
|------|---------|--------|------|
| N | 总事例数 | ~395000 | 10⁵ |
| mu | 高斯均值 | ~0.01 | 10⁻² |
| sigma | 高斯标准差 | ~1.008 | 10⁰ |
| alpha | nuisance 参数 | ~0 | 10⁻² |

SGD 的更新规则为：

$$\theta_{n+1} = \theta_n - \eta \cdot \frac{\partial \mathcal{L}}{\partial \theta}$$

其中 $\eta$ 是统一的学习率。问题在于：**同一个学习率 $\eta$ 对不同量级的参数产生的相对更新幅度完全不同**。

## 2. 一个具体的小例子：$z = x^2 + 4y^2$

在深入 Gaus 模型之前，先用一个简单的二次函数来直观理解参数缩放的作用。

### 2.1 问题：不缩放时 SGD 的困境

考虑最小化：

$$z = x^2 + 4y^2$$

最小值在 $(x, y) = (0, 0)$，$z_{\min} = 0$。

梯度为：

$$\nabla z = (2x, \; 8y)$$

Hessian 矩阵为：

$$H = \begin{pmatrix} 2 & 0 \\ 0 & 8 \end{pmatrix}, \quad \kappa(H) = \frac{8}{2} = 4$$

条件数 $\kappa = 4$，说明 $y$ 方向的曲率是 $x$ 方向的 4 倍。等高线是**椭圆**（$y$ 方向窄、$x$ 方向宽）。

从初始点 $(x_0, y_0) = (4, 1)$ 出发，学习率 $\eta = 0.1$，SGD 更新公式为：

$$x_{n+1} = x_n - \eta \cdot \frac{\partial z}{\partial x} = x_n - \eta \cdot 2x_n$$

$$y_{n+1} = y_n - \eta \cdot \frac{\partial z}{\partial y} = y_n - \eta \cdot 8y_n$$

注意每一步的梯度都是在**当前参数值**处重新计算的。以 $x$ 方向为例：

- 第 1 步：$x_0 = 4$，梯度 $= 2 \times 4 = 8$，更新 $x_1 = 4 - 0.1 \times 8 = 3.2$
- 第 2 步：$x_1 = 3.2$，梯度 $= 2 \times 3.2 = 6.4$，更新 $x_2 = 3.2 - 0.1 \times 6.4 = 2.56$
- 第 3 步：$x_2 = 2.56$，梯度 $= 2 \times 2.56 = 5.12$，更新 $x_3 = 2.56 - 0.1 \times 5.12 = 2.048$

$x$ 越小 → 梯度 $2x$ 越小 → 步长越小 → 收敛越来越慢（因为曲率只有 2，"刹车力度"弱）。

对比 $y$ 方向，梯度是 $8y$（曲率为 8，是 $x$ 的 4 倍），同样 $\eta = 0.1$，每步"刹车力度"大得多：

- 第 1 步：$y_0 = 1$，梯度 $= 8 \times 1 = 8$，更新 $y_1 = 1 - 0.1 \times 8 = 0.2$
- 第 2 步：$y_1 = 0.2$，梯度 $= 8 \times 0.2 = 1.6$，更新 $y_2 = 0.2 - 0.1 \times 1.6 = 0.04$
- 第 3 步：$y_2 = 0.04$，梯度 $= 8 \times 0.04 = 0.32$，更新 $y_3 = 0.04 - 0.1 \times 0.32 = 0.008$

汇总成表格：

| 步数 | $x$ | $y$ | $\Delta x$ | $\Delta y$ | $z$ |
|------|-----|-----|------------|------------|-----|
| 0 | 4.000 | 1.000 | — | — | 20.000 |
| 1 | 4 - 0.1×8 = **3.200** | 1 - 0.1×8 = **0.200** | -0.800 | -0.800 | 10.400 |
| 2 | 3.200 - 0.1×6.4 = **2.560** | 0.200 - 0.1×1.6 = **0.040** | -0.640 | -0.160 | 6.560 |
| 3 | **2.048** | **0.008** | -0.512 | -0.032 | 4.194 |

观察：**$y$ 在 3 步内从 1.0 降到 0.008（几乎收敛），而 $x$ 从 4.0 才降到 2.048（还差得远）**。

根本原因：$y$ 方向曲率（8）大，梯度下降快；$x$ 方向曲率（2）小，梯度下降慢。两个方向共用同一个 $\eta$，无法兼顾。如果为了加速 $x$ 而增大 $\eta$，$y$ 方向又会因步长过大而振荡发散。

### 2.2 解法：对 $x$ 做缩放

引入缩放 $x = \tilde{x} \cdot s$，取 $s = 2$（使两个方向的曲率相等）：

$$z = (\tilde{x} \cdot 2)^2 + 4y^2 = 4\tilde{x}^2 + 4y^2$$

新的 Hessian：

$$\tilde{H} = \begin{pmatrix} 8 & 0 \\ 0 & 8 \end{pmatrix}, \quad \kappa(\tilde{H}) = \frac{8}{8} = 1$$

条件数变为 **1**！等高线从椭圆变为**正圆**。

新的梯度：$\nabla_{\tilde{x}, y} z = (8\tilde{x}, \; 8y)$

从 $(\tilde{x}_0, y_0) = (4/2, 1) = (2, 1)$ 出发，$\eta = 0.1$：

| 步数 | $\tilde{x}$ | $y$ | $x = 2\tilde{x}$ | $z$ |
|------|-------------|-----|-------------------|-----|
| 0 | 2.000 | 1.000 | 4.000 | 20.000 |
| 1 | 2 - 0.1×16 = **0.400** | 1 - 0.1×8 = **0.200** | 0.800 | 0.800 |
| 2 | **0.080** | **0.040** | 0.160 | 0.032 |
| 3 | **0.016** | **0.008** | 0.032 | 0.001 |

**两个方向同步收敛**！3 步后 $z = 0.001$，而不缩放时 $z = 4.194$。

### 2.3 背后的数学：缩放 = 给不同参数不同的等效学习率

缩放 $x = \tilde{x} \cdot s$ 后，SGD 对物理参数 $x$ 的更新为：

$$x_{n+1} = x_n - \eta \cdot s^2 \cdot \frac{\partial z}{\partial x}$$

即 $x$ 的**等效学习率**为 $\eta \cdot s^2 = 0.1 \times 4 = 0.4$，而 $y$ 的学习率仍为 $0.1$。

曲率小的方向（$x$，Hessian 对角元素 = 2）获得更大的步长；曲率大的方向（$y$，Hessian 对角元素 = 8）保持较小的步长。两个方向的"步长/曲率"比值趋于一致。

### 2.4 最优缩放因子的选取

当 $s^2 = H_{yy} / H_{xx} = 8/2 = 4$，即 $s = 2$ 时，缩放后条件数 $\kappa = 1$，收敛最快。

一般规律：**最优缩放因子 $s_i \propto 1/\sqrt{H_{ii}}$**，即与 Hessian 对角元素的平方根成反比。

这正是 Gaus 模型中 `scale` 选取的依据——用参数的统计误差（$\propto 1/\sqrt{H_{ii}}$）作为缩放因子。

---

## 3. 回到 Gaus 模型：同样的道理

### 3.1 Gaus 模型的"椭圆"问题

Gaus 模型的参数 $(N, \mu, \sigma)$ 就像上面例子中的 $(x, y)$，只是量级差异更极端：

| 参数 | 典型值 | Hessian 对角元素 $H_{ii}$（量级） | 统计误差 $\propto 1/\sqrt{H_{ii}}$ |
|------|--------|-----------------------------------|------------------------------------|
| N | ~400000 | ~$1/N$ ≈ $10^{-6}$ | ~$\sqrt{N}$ ≈ 632 |
| mu | ~0.01 | ~$N/\sigma^2$ ≈ $10^{5}$ | ~$\sigma/\sqrt{N}$ ≈ 0.0016 |
| sigma | ~1.0 | ~$2N/\sigma^2$ ≈ $10^{5}$ | ~$\sigma/\sqrt{2N}$ ≈ 0.0011 |

条件数 $\kappa \sim 10^{11}$！等高线是一个极端狭长的椭圆，SGD 几乎不可能直接收敛。

### 3.2 缩放使"椭圆"变"圆"

代码中的缩放因子正是基于统计误差选取的：

```
N_scale     = 6000    （量级 ~ √N，使 N 方向步长增大）
mu_scale    = 0.0033  （量级 ~ σ/√N，使 mu 方向步长减小）
sigma_scale = 0.0023  （量级 ~ σ/√N，使 sigma 方向步长减小）
```

与上面 $z = x^2 + 4y^2$ 的例子完全类比：为曲率小的方向（$N$）放大步长，为曲率大的方向（$\mu, \sigma$）缩小步长，使各方向同步收敛。

## 4. 核心问题：梯度量级与参数量级的耦合

考虑损失函数 $\mathcal{L}$ 对各参数的梯度。由链式法则，梯度的量级与参数在模型中出现的方式密切相关。

以高斯模型 $n_{\exp} = N \cdot \frac{1}{\sqrt{2\pi}\sigma} e^{-\frac{(x-\mu)^2}{2\sigma^2}} \cdot w$ 为例：

$$\frac{\partial \mathcal{L}}{\partial N} \sim \mathcal{O}\left(\frac{1}{N}\right) \cdot \frac{\partial \mathcal{L}}{\partial n_{\exp}} \cdot n_{\exp}$$

$$\frac{\partial \mathcal{L}}{\partial \mu} \sim \mathcal{O}\left(\frac{x-\mu}{\sigma^2}\right) \cdot \frac{\partial \mathcal{L}}{\partial n_{\exp}} \cdot n_{\exp}$$

由于 $N \sim 10^5$ 而 $\mu \sim 10^{-2}$，对 $N$ 的梯度远小于对 $\mu$ 的梯度。使用同一个 $\eta$：

- 对 $N$ 的更新步长 $\eta \cdot |\partial\mathcal{L}/\partial N|$ 相对于 $N$ 本身（~10⁵）微不足道
- 对 $\mu$ 的更新步长 $\eta \cdot |\partial\mathcal{L}/\partial\mu|$ 相对于 $\mu$ 本身（~10⁻²）可能过大

这导致：$N$ 收敛极慢，$\mu$ 剧烈振荡，拟合难以同时收敛。

## 5. 解决方案：参数重参数化（Reparameterization）

### 3.1 变量替换

引入无量纲的内部参数 $\tilde{\theta}$，通过线性缩放映射到物理参数 $\theta$：

$$\theta = \tilde{\theta} \cdot s$$

其中 $s$ 是缩放因子（scale）。对应代码：

```python
# 存储时：物理参数 / scale → 内部参数（量级 ~O(1)）
self.N     = nn.Parameter(torch.tensor(N_primary) / N_scale)       # 395000 / 6000 ≈ 65.8
self.mu    = nn.Parameter(torch.tensor(mu_primary) / mu_scale)     # 0.01 / 0.0033 ≈ 3.03
self.sigma = nn.Parameter(torch.tensor(sigma_primary) / sigma_scale) # 1.008 / 0.0023 ≈ 438

# 使用时：内部参数 * scale → 物理参数
N     = self.N * self.N_scale
mu    = self.mu * self.mu_scale
sigma = self.sigma * self.sigma_scale
```

### 3.2 缩放后的梯度变换

由链式法则，损失对内部参数的梯度为：

$$\frac{\partial \mathcal{L}}{\partial \tilde{\theta}} = \frac{\partial \mathcal{L}}{\partial \theta} \cdot \frac{\partial \theta}{\partial \tilde{\theta}} = \frac{\partial \mathcal{L}}{\partial \theta} \cdot s$$

SGD 对内部参数的更新：

$$\tilde{\theta}_{n+1} = \tilde{\theta}_n - \eta \cdot \frac{\partial \mathcal{L}}{\partial \tilde{\theta}}$$

转换回物理参数的更新：

$$\theta_{n+1} = \tilde{\theta}_{n+1} \cdot s = \theta_n - \eta \cdot s \cdot \frac{\partial \mathcal{L}}{\partial \tilde{\theta}} = \theta_n - \eta \cdot s^2 \cdot \frac{\partial \mathcal{L}}{\partial \theta}$$

因此，**每个物理参数的等效学习率为 $\eta_{\text{eff}} = \eta \cdot s^2$**。

### 3.3 等效效果

| 参数 | scale $s$ | 等效学习率 $\eta_{\text{eff}}$ |
|------|-----------|-------------------------------|
| N | 6000 | $\eta \times 3.6 \times 10^7$ |
| mu | 0.0033 | $\eta \times 1.09 \times 10^{-5}$ |
| sigma | 0.0023 | $\eta \times 5.29 \times 10^{-6}$ |
| alpha | sigma_b2b (~0.03) | $\eta \times 9 \times 10^{-4}$ |

这等价于为每个参数分配了**不同的有效学习率**，大参数（$N$）获得更大的步长，小参数（$\mu, \sigma$）获得更小的步长，使各参数的收敛速度趋于均衡。

## 6. 数学本质：预条件化（Preconditioning）

### 6.1 与预条件梯度下降的关系

参数缩放本质上是对优化问题施加了一个**对角预条件矩阵** $P$：

$$\tilde{\theta} = P^{-1} \theta, \quad P = \text{diag}(s_N, s_\mu, s_\sigma, s_{\alpha_1}, \dots)$$

内部参数空间中的 SGD 更新等价于物理参数空间中的预条件梯度下降：

$$\theta_{n+1} = \theta_n - \eta \cdot P^2 \cdot \nabla_\theta \mathcal{L}$$

### 6.2 与 Hessian 矩阵的关系

理想情况下，最优的预条件矩阵应当近似 Hessian 的逆矩阵 $H^{-1}$（这正是 Newton 法的思路）：

$$\theta_{n+1} = \theta_n - H^{-1} \nabla_\theta \mathcal{L}$$

参数缩放是对 $H^{-1}$ 的**对角近似**。当 $s^2$ 选取为 $H$ 对角元素的倒数时，缩放最优。

在本项目中，scale 的选取来源于物理直觉：

- `N_scale = 6000` ≈ $\sqrt{N} \approx \sqrt{400000} \approx 632$（Poisson 统计误差的量级），但取了更大的值以加速 $N$ 的收敛
- `mu_scale = 0.0033`、`sigma_scale = 0.0023` ≈ $\sigma/\sqrt{N}$ 量级，对应 $\mu$ 和 $\sigma$ 的统计误差
- `b2b_scale = sigma_b2b` 即系统误差的先验宽度，使 $\alpha$ 在先验约束下的自然变化范围为 $\mathcal{O}(1)$

### 6.3 几何解释：拉伸损失函数的等高线

在无缩放的参数空间中，损失函数的等高线呈高度椭长的椭圆形（因为不同参数的曲率差异巨大）。SGD 在这种"峡谷"地形中会剧烈振荡。

缩放操作相当于对坐标轴进行伸缩变换，使等高线在内部参数空间中更接近圆形：

$$\kappa(\tilde{H}) \ll \kappa(H)$$

其中 $\kappa$ 是条件数（最大特征值与最小特征值之比）。条件数越接近 1，SGD 收敛越快、越稳定。

## 7. 与 `grad()` 方法的一致性

`grad()` 方法将内部参数的梯度转换回物理参数的梯度：

```python
def grad(self):
    return torch.cat([
        torch.tensor([
            self.N.grad / self.N_scale,       # ∂L/∂θ̃_N / s_N = ∂L/∂N
            self.mu.grad / self.mu_scale,     # ∂L/∂θ̃_μ / s_μ = ∂L/∂μ
            self.sigma.grad / self.sigma_scale,
        ]),
        self.alpha.grad / self.b2b_scale,
    ])
```

由 $\frac{\partial \mathcal{L}}{\partial \tilde{\theta}} = s \cdot \frac{\partial \mathcal{L}}{\partial \theta}$，所以：

$$\frac{\partial \mathcal{L}}{\partial \theta} = \frac{1}{s} \cdot \frac{\partial \mathcal{L}}{\partial \tilde{\theta}}$$

这正是代码中 `self.N.grad / self.N_scale` 的含义。该方法在 `minuit_helper.py` 中被调用，为 iMinuit 提供物理参数空间中的正确梯度。

## 8. 与 iMinuit 内部机制的对比

iMinuit 的 Migrad 算法内部维护一个完整的**协方差矩阵估计**（近似 $H^{-1}$），在迭代过程中逐步更新（DFP/BFGS 公式）。这自动解决了参数量级不匹配的问题。

本项目的 SGD 没有协方差矩阵，因此通过手动参数缩放来模拟对角预条件的效果。这是一种简单但有效的折中方案。

## 9. 总结

| 概念 | 对应关系 |
|------|---------|
| 参数缩放 $\theta = \tilde{\theta} \cdot s$ | 线性重参数化 |
| 等效学习率 $\eta_{\text{eff}} = \eta \cdot s^2$ | 参数级别的自适应步长 |
| 缩放矩阵 $P = \text{diag}(s_i)$ | 对角预条件矩阵 |
| 目标 | 降低 Hessian 条件数 $\kappa$，加速收敛 |
| scale 的选取 | 基于参数统计误差的物理直觉（≈ $H^{-1/2}$ 的对角近似） |
