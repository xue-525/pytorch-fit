# Hessian 矩阵的计算方法

## 1. 什么是 Hessian 矩阵

Hessian 矩阵是函数的**二阶偏导数矩阵**。对于函数 $f(\theta_1, \theta_2, \dots, \theta_n)$：

$$H = \begin{pmatrix} \frac{\partial^2 f}{\partial \theta_1^2} & \frac{\partial^2 f}{\partial \theta_1 \partial \theta_2} & \cdots \\ \frac{\partial^2 f}{\partial \theta_2 \partial \theta_1} & \frac{\partial^2 f}{\partial \theta_2^2} & \cdots \\ \vdots & \vdots & \ddots \end{pmatrix}$$

它描述了函数在每个方向上的**曲率**。Hessian 在优化中有两个核心用途：

1. **Newton 法**：$\theta_{n+1} = \theta_n - H^{-1} \nabla f$，利用曲率信息一步逼近极值
2. **EDM 计算**：$\text{EDM} = \frac{1}{2} g^T H^{-1} g$，估计当前点到最小值的距离

---

## 2. 什么是 EDM，以及 EDM 与 $\chi^2$ 的关系

### 2.1 EDM 的定义

EDM（Estimated Distance to Minimum）定义为：

$$\text{EDM} = \frac{1}{2} \, g^T \, H^{-1} \, g$$

其中 $g = \nabla f(\theta)$ 是梯度向量，$H$ 是 Hessian 矩阵。

这个公式看起来凭空出现，但它有一个非常自然的推导过程。

### 2.2 推导：为什么 EDM 等于到最小值的函数值差

在最小值 $\theta^*$ 附近，任何足够光滑的函数都可以做**二阶 Taylor 展开**：

$$f(\theta) \approx f(\theta^*) + \underbrace{\nabla f(\theta^*)^T}_{= \, 0}(\theta - \theta^*) + \frac{1}{2}(\theta - \theta^*)^T \, H \, (\theta - \theta^*)$$

因为 $\theta^*$ 是极值点，一阶项 $\nabla f(\theta^*) = 0$，所以：

$$f(\theta) - f(\theta^*) = \frac{1}{2}(\theta - \theta^*)^T \, H \, (\theta - \theta^*) \tag{1}$$

同样，在当前点 $\theta$ 处的梯度为：

$$g = \nabla f(\theta) = H \, (\theta - \theta^*) \tag{2}$$

从 (2) 式解出偏离量：

$$\theta - \theta^* = H^{-1} \, g \tag{3}$$

将 (3) 代入 (1)：

$$f(\theta) - f(\theta^*) = \frac{1}{2}(H^{-1} g)^T \, H \, (H^{-1} g) = \frac{1}{2} \, g^T \, H^{-T} \, H \, H^{-1} \, g$$

由于 Hessian 矩阵是对称的（$H^T = H$），所以 $H^{-T} = H^{-1}$，$H^{-1} H = I$：

$$\boxed{f(\theta) - f(\theta^*) = \frac{1}{2} \, g^T \, H^{-1} \, g = \text{EDM}}$$

**结论：EDM 就是当前函数值与最小值之差的二次近似**。对于严格的二次函数，这个等式精确成立。

### 2.3 用 $z = x^2 + 4y^2$ 验证

最小值在 $(0, 0)$，$z_{\min} = 0$。

在点 $(x, y) = (1, 0.5)$：

- 函数值差：$\Delta z = z(1, 0.5) - z(0, 0) = 1 + 1 = 2$
- 梯度：$g = (2, 4)^T$
- Hessian 逆：$H^{-1} = \begin{pmatrix} 1/2 & 0 \\ 0 & 1/8 \end{pmatrix}$
- EDM：$\frac{1}{2} g^T H^{-1} g = \frac{1}{2}(2 \times \frac{1}{2} \times 2 + 4 \times \frac{1}{8} \times 4) = \frac{1}{2}(2 + 2) = 2$

$$\text{EDM} = 2 = \Delta z \quad \checkmark$$

精确相等，因为 $z = x^2 + 4y^2$ 本身就是二次函数。

### 2.4 EDM 与 $\Delta\chi^2$ 的关系

在高能物理中，拟合通常最小化 $\chi^2$ 函数：

$$\chi^2(\theta) = \sum_i \frac{(n_i^{\text{obs}} - n_i^{\exp}(\theta))^2}{n_i^{\text{obs}}}$$

$\chi^2$ 在最小值附近也是一个二次函数（在参数空间中），所以上面的推导完全适用：

$$\boxed{\text{EDM} = \chi^2(\theta) - \chi^2(\theta^*) = \Delta\chi^2}$$

即 **EDM 就是 $\Delta\chi^2$**。

### 2.5 iMinuit 的收敛判据与 $\Delta\chi^2$ 的物理含义

iMinuit 的收敛条件为：

$$\text{EDM} < \text{tolerance} \times 2 \times \text{UP}$$

其中：

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| tolerance | 用户设定的容差 | $10^{-4}$（iMinuit 默认） |
| UP | 定义"1 $\sigma$ 误差"对应的 $\Delta\chi^2$ 值 | $\chi^2$ 拟合：UP = 1.0；NLL 拟合：UP = 0.5 |

为什么判据中出现 UP？因为 UP 定义了参数误差的尺度：

- **$\chi^2$ 拟合**：参数偏离最优值 $1\sigma$ 时，$\Delta\chi^2 = 1$（即 UP = 1.0）
- **负对数似然（NLL）拟合**：参数偏离 $1\sigma$ 时，$\Delta\text{NLL} = 0.5$（即 UP = 0.5）

收敛条件 $\text{EDM} < \text{tolerance} \times 2 \times \text{UP}$ 的含义是：

$$\Delta\chi^2 < 2 \times 10^{-4}$$

即**当前参数值与最优值的 $\chi^2$ 差异已经小到远远不影响参数误差的估计**。

### 2.6 直观理解

用 $z = x^2 + 4y^2$ 类比：

```
z (chi²)
│
│   ╲         ╱       ← Δz = UP = 1 定义了"1σ误差"的范围
│    ╲       ╱            此时参数偏离约 ±1（x方向）或 ±0.5（y方向）
│     ╲     ╱
│      ╲   ╱
│       ╲ ╱           ← Δz = EDM = 2×10⁻⁴，极其接近底部
│        ▽ z_min          参数偏离仅 ~0.01（远小于 1σ）
└───────────────── θ
```

- UP = 1 处，参数已经偏离了一个标准差，这是有意义的偏差
- EDM = $2 \times 10^{-4}$ 处，参数偏离不到 UP 的万分之一，可以认为已经精确到达最小值

### 2.7 推导总结

整个逻辑链条：

$$\text{Taylor 展开} \xrightarrow{f(\theta) \approx f(\theta^*) + \frac{1}{2}(\theta-\theta^*)^T H (\theta-\theta^*)} \text{EDM} = \frac{1}{2} g^T H^{-1} g = \Delta f = \Delta\chi^2$$

$$\text{收敛判据：} \quad \Delta\chi^2 = \text{EDM} < \text{tolerance} \times 2 \times \text{UP}$$

| 拟合类型 | UP | 默认收敛阈值 | 含义 |
| --- | --- | --- | --- |
| $\chi^2$ 拟合 | 1.0 | $\Delta\chi^2 < 2 \times 10^{-4}$ | 距最小值的 $\chi^2$ 差不到 $1\sigma$ 的万分之一 |
| NLL 拟合 | 0.5 | $\Delta\text{NLL} < 1 \times 10^{-4}$ | 距最小值的 NLL 差不到 $1\sigma$ 的万分之一 |

---

## 3. 手算示例：$z = x^2 + 4y^2$

### 3.1 一阶导数（梯度）

$$\nabla z = \begin{pmatrix} \frac{\partial z}{\partial x} \\ \frac{\partial z}{\partial y} \end{pmatrix} = \begin{pmatrix} 2x \\ 8y \end{pmatrix}$$

### 3.2 二阶导数（Hessian）

对梯度的每个分量再求一次偏导：

$$H_{11} = \frac{\partial}{\partial x}(2x) = 2, \quad H_{12} = \frac{\partial}{\partial y}(2x) = 0$$

$$H_{21} = \frac{\partial}{\partial x}(8y) = 0, \quad H_{22} = \frac{\partial}{\partial y}(8y) = 8$$

$$H = \begin{pmatrix} 2 & 0 \\ 0 & 8 \end{pmatrix}$$

**物理含义**：$y$ 方向的曲率（8）是 $x$ 方向曲率（2）的 4 倍，即 $y$ 方向的"碗壁"更陡。

### 3.3 用 Hessian 计算 EDM

利用上面求得的 Hessian，在点 $(x, y) = (1, 0.5)$ 处计算 EDM（详细推导见第 2 节）：

$$g = (2, 4)^T, \quad H^{-1} = \begin{pmatrix} 1/2 & 0 \\ 0 & 1/8 \end{pmatrix}$$

$$H^{-1} g = \begin{pmatrix} 1 \\ 0.5 \end{pmatrix}, \quad g^T H^{-1} g = 2 \times 1 + 4 \times 0.5 = 4$$

$$\text{EDM} = \frac{1}{2} \times 4 = 2 = z(1, 0.5) - z(0, 0) = \Delta\chi^2 \quad \checkmark$$

---

## 4. 方法一：精确 Hessian（`compute_hessian`，对应 `torch_helper.py`）

### 4.1 原理

利用 PyTorch 自动微分的 **两次求导** 来计算完整的 $n \times n$ Hessian 矩阵：

```
第 1 步：loss → autograd.grad → 一阶梯度 g = (g_1, g_2, ..., g_n)   （保留计算图）
第 2 步：对每个 g_i → autograd.grad → 二阶导数 (∂g_i/∂θ_1, ∂g_i/∂θ_2, ..., ∂g_i/∂θ_n)
                                        这就是 Hessian 的第 i 行
```

### 4.2 用 $z = x^2 + 4y^2$ 演示

```python
import torch

x = torch.tensor(1.0, requires_grad=True)
y = torch.tensor(0.5, requires_grad=True)

# 前向计算
z = x**2 + 4*y**2   # z = 1 + 1 = 2

# ========== 第 1 步：计算一阶梯度 ==========
# create_graph=True 保留计算图，使梯度本身可以再次求导
grads = torch.autograd.grad(z, [x, y], create_graph=True, retain_graph=True)
g_x, g_y = grads    # g_x = 2x = 2,  g_y = 8y = 4

# ========== 第 2 步：对每个梯度分量再求导 → Hessian 的每一行 ==========
# Hessian 第 0 行：对 g_x = 2x 分别求 ∂/∂x 和 ∂/∂y
H_00 = torch.autograd.grad(g_x, x, retain_graph=True)[0]  # ∂(2x)/∂x = 2
H_01 = torch.autograd.grad(g_x, y, retain_graph=True)[0]  # ∂(2x)/∂y = 0

# Hessian 第 1 行：对 g_y = 8y 分别求 ∂/∂x 和 ∂/∂y
H_10 = torch.autograd.grad(g_y, x, retain_graph=True)[0]  # ∂(8y)/∂x = 0
H_11 = torch.autograd.grad(g_y, y, retain_graph=True)[0]  # ∂(8y)/∂y = 8

# 结果
H = torch.tensor([[H_00, H_01],
                   [H_10, H_11]])
# H = [[2, 0],
#       [0, 8]]   ← 与手算一致
```

### 4.3 对应项目代码 `compute_hessian()`

```python
def compute_hessian(loss_fn):
    params = list(loss_fn.parameters())                    # 获取所有参数 [x, y]
    n_params = sum(p.numel() for p in params)              # 参数总数 = 2

    loss = loss_fn()                                       # 前向：z = x² + 4y²

    # ===== 第 1 步：一阶梯度（保留计算图）=====
    first_grads = torch.autograd.grad(
        outputs=loss, inputs=params,
        create_graph=True,    # ← 关键：保留计算图，使 g_x, g_y 仍然是计算图的一部分
        retain_graph=True     # ← 保留前向图，后续还要对它求导
    )
    first_grad_flat = torch.cat([g.flatten() for g in first_grads])
    # first_grad_flat = [2x, 8y] = [2.0, 4.0]

    hessian = torch.zeros(n_params, n_params)

    # ===== 第 2 步：逐行计算 Hessian =====
    for i in range(n_params):                              # i = 0, 1
        second_grads = torch.autograd.grad(
            outputs=first_grad_flat[i],                    # i=0: 对 g_x=2x 求导; i=1: 对 g_y=8y 求导
            inputs=params,                                 # 对 [x, y] 求导
            retain_graph=True,
            allow_unused=True,                             # 允许某些参数未被使用（偏导为0）
        )
        # i=0: second_grads = (∂(2x)/∂x, ∂(2x)/∂y) = (2, 0)  → Hessian 第 0 行
        # i=1: second_grads = (∂(8y)/∂x, ∂(8y)/∂y) = (0, 8)  → Hessian 第 1 行

        start_idx = 0
        for param, second_grad in zip(params, second_grads):
            if second_grad is not None:
                param_size = param.numel()
                hessian[i, start_idx : start_idx + param_size] = second_grad.flatten()
                start_idx += param_size

    return hessian
    # 最终结果：H = [[2, 0], [0, 8]]
```

### 4.4 `create_graph=True` 的含义

普通的 `loss.backward()` 或 `autograd.grad(..., create_graph=False)` 计算完梯度后就**丢弃计算图**。梯度值变成了纯数字，无法再对它求导。

设置 `create_graph=True` 后，梯度 $g_x = 2x$ 不是一个纯数字，而是一个**保留了与 $x$ 关系的计算图节点**。因此可以对 $g_x$ 再调用 `autograd.grad`，得到 $\frac{\partial g_x}{\partial x} = 2$。

```
z = x² + 4y²
     ↓  autograd.grad (create_graph=True)
g_x = 2x   ← 仍然是计算图的一部分，知道自己是 "2 * x"
     ↓  autograd.grad
H_00 = 2   ← 纯数字
```

### 4.5 计算复杂度

对于 $n$ 个参数：
- 第 1 步（一阶梯度）：1 次 `autograd.grad` 调用
- 第 2 步（逐行求二阶导）：$n$ 次 `autograd.grad` 调用

总共 $n + 1$ 次自动微分调用，得到 $n \times n$ 的完整矩阵。

在 Gaus 模型中，$n = 3 + \text{bins}$（N, mu, sigma + 每个 bin 的 alpha）。当 bins = 200 时，$n = 203$，需要 204 次 `autograd.grad` 调用——**计算开销很大**。

---

## 5. 方法二：对角 Hessian 近似（`DiagEDMTracker`，对应 `edm_convergence.py`）

### 5.1 核心思想：只估计对角线

完整 Hessian 是 $n \times n$ 矩阵，但 EDM 公式 $\frac{1}{2} g^T H^{-1} g$ 中，如果 $H$ 是对角矩阵，则：

$$\text{EDM} = \frac{1}{2} \sum_{i=1}^{n} \frac{g_i^2}{H_{ii}}$$

只需要知道 $n$ 个对角元素 $H_{ii}$ 即可，不需要 $n^2$ 个元素。

### 5.2 为什么 $\hat{v}_i$ 扮演的是 $H_{ii}$ 而不是 $H_{ii}^{-1}$

先回忆精确 EDM 公式：

$$\text{EDM} = \frac{1}{2} g^T H^{-1} g = \frac{1}{2} \sum_i \frac{g_i^2}{H_{ii}}$$

注意分母是 $H_{ii}$（不是 $H_{ii}^{-1}$）。代码中的对角近似 EDM 是：

$$\text{EDM} \approx \frac{1}{2} \sum_i \frac{g_i^2}{\hat{v}_i}$$

对比两个公式，$\hat{v}_i$ 出现在**分母**的位置，与 $H_{ii}$ 的位置完全对应。所以 **$\hat{v}_i$ 近似的是 $H_{ii}$**（Hessian 的对角元素），而不是 $H_{ii}^{-1}$。

用 $z = x^2 + 4y^2$ 具体说明：

$$H = \begin{pmatrix} 2 & 0 \\ 0 & 8 \end{pmatrix}, \quad H^{-1} = \begin{pmatrix} 1/2 & 0 \\ 0 & 1/8 \end{pmatrix}$$

精确 EDM 在点 $(1, 0.5)$，$g = (2, 4)$：

$$\text{EDM} = \frac{1}{2}\left(\frac{2^2}{2} + \frac{4^2}{8}\right) = \frac{1}{2}(2 + 2) = 2$$

分母是 $H_{11} = 2$ 和 $H_{22} = 8$，不是 $1/2$ 和 $1/8$。所以我们需要 $\hat{v}$ 去近似 $H_{ii}$（即 2 和 8），这样代入 $g_i^2 / \hat{v}_i$ 才能得到正确的 EDM。

### 5.3 如何估计对角元素 $H_{ii}$

关键观察：在最小值附近，损失函数近似为二次函数：

$$f(\theta) \approx f_{\min} + \frac{1}{2} \sum_i H_{ii} (\theta_i - \theta_i^*)^2$$

对 $\theta_i$ 求导：$g_i = H_{ii} (\theta_i - \theta_i^*)$，因此：

$$H_{ii} \approx \frac{g_i}{\theta_i - \theta_i^*}$$

但我们不知道 $\theta_i^*$（否则就不用优化了）。`DiagEDMTracker` 采用 Adam 优化器的思路：**用梯度平方的指数移动平均来估计 $H_{ii}$**。

### 5.4 用 $z = x^2 + 4y^2$ 演示

假设 SGD 从 $(4, 1)$ 出发，$\eta = 0.1$，$\beta_2 = 0.999$：

**迭代 1**：$(x, y) = (4, 1)$，$g = (8, 8)$

```
v = 0.999 × 0 + 0.001 × (8², 8²) = (0.064, 0.064)
v_hat = v / (1 - 0.999¹) = (0.064, 0.064) / 0.001 = (64, 64)
EDM = 0.5 × (8²/64 + 8²/64) = 0.5 × (1 + 1) = 1.0
```

此时 $\hat{v}$ 还不准，因为只有一个样本。

**迭代 2**：SGD 更新后 $(x, y) = (3.2, 0.2)$，$g = (6.4, 1.6)$

```
v = 0.999 × (0.064, 0.064) + 0.001 × (6.4², 1.6²) = (0.1048, 0.0664)
v_hat = v / (1 - 0.999²) = (0.1048, 0.0664) / 0.001999 = (52.4, 33.2)
EDM = 0.5 × (6.4²/52.4 + 1.6²/33.2) = 0.5 × (0.782 + 0.077) = 0.430
```

**经过多次迭代**后，$\hat{v}$ 逐渐稳定：
- $\hat{v}_x$ 趋向于反映 $x$ 方向的"典型梯度平方"
- $\hat{v}_y$ 趋向于反映 $y$ 方向的"典型梯度平方"

这样 $g_i^2 / \hat{v}_i$ 就近似了 $g_i^2 / H_{ii}$（在统计意义上）。

### 5.5 对应项目代码 `DiagEDMTracker`

```python
class DiagEDMTracker:
    def __init__(self, param_shape, beta2=0.999, eps=1e-8):
        self.v = torch.zeros(param_shape)    # 二阶矩估计，初始化为 0
        self.beta2 = beta2                    # 指数衰减率
        self.eps = eps                        # 防止除零
        self.t = 0                            # 迭代计数器

    def update(self, grad):
        self.t += 1
        # ===== 指数移动平均更新 =====
        # v_t = β₂ × v_{t-1} + (1 - β₂) × g²
        # 例：v = 0.999 × v_old + 0.001 × [8², 8²]
        self.v = self.beta2 * self.v + (1 - self.beta2) * (grad**2)

        # ===== 偏差校正 =====
        # 初始阶段 v 偏小（因为从 0 开始累积），除以 (1 - β₂ᵗ) 补偿
        # t=1 时：v_hat = v / 0.001（放大 1000 倍）
        # t=1000 时：v_hat ≈ v（校正因子趋近 1）
        v_hat = self.v / (1 - self.beta2**self.t)
        return v_hat

    def compute_edm(self, grad, v_hat):
        # ===== 对角近似 EDM =====
        # EDM ≈ 0.5 × Σ(g_i² / v_hat_i)
        # 类比精确公式：EDM = 0.5 × g^T × H^{-1} × g
        # 其中 v_hat_i 扮演了 H_{ii} 的角色
        return 0.5 * torch.sum(grad**2 / (v_hat + self.eps)).item()
```

### 5.6 为什么梯度平方的移动平均能近似 $H_{ii}$

对于二次函数 $f = \frac{1}{2} \theta^T H \theta$，梯度为 $g = H\theta$。

在 SGD 轨迹上，参数 $\theta$ 在最小值附近波动，梯度 $g_i = H_{ii} \theta_i$ 也在波动。

$$\mathbb{E}[g_i^2] = H_{ii}^2 \cdot \mathbb{E}[\theta_i^2]$$

而参数的波动幅度与学习率和曲率有关：$\mathbb{E}[\theta_i^2] \propto \eta / H_{ii}$，因此：

$$\mathbb{E}[g_i^2] \propto H_{ii}^2 \cdot \frac{\eta}{H_{ii}} = \eta \cdot H_{ii}$$

即 $\hat{v}_i \approx \mathbb{E}[g_i^2] \propto H_{ii}$。

所以 $g_i^2 / \hat{v}_i \propto g_i^2 / H_{ii}$，正是 EDM 公式中需要的量。

### 5.7 $\beta_2$ 的含义与为什么取 0.999

#### $\beta_2$ 是什么

$\beta_2$ 是指数移动平均（EMA）的**衰减率**，控制 $\hat{v}$ 对历史信息的"记忆长度"。更新公式为：

$$v_t = \beta_2 \cdot v_{t-1} + (1 - \beta_2) \cdot g_t^2$$

展开递推：

$$v_t = (1 - \beta_2) \sum_{k=0}^{t-1} \beta_2^k \cdot g_{t-k}^2$$

每一步历史梯度 $g_{t-k}^2$ 的权重为 $(1 - \beta_2) \cdot \beta_2^k$，距离当前越远（$k$ 越大），权重指数衰减。

**有效窗口长度**为 $\frac{1}{1 - \beta_2}$：

| $\beta_2$ | 有效窗口 | 含义 |
| --- | --- | --- |
| 0.9 | 10 步 | 主要看最近 10 步的梯度 |
| 0.99 | 100 步 | 主要看最近 100 步的梯度 |
| **0.999** | **1000 步** | **主要看最近 1000 步的梯度** |
| 0.9999 | 10000 步 | 主要看最近 10000 步的梯度 |

#### 为什么取 0.999

$\beta_2 = 0.999$（有效窗口 = 1000 步）是在**稳定性**和**响应速度**之间的权衡：

**如果 $\beta_2$ 太小**（比如 0.9，窗口 = 10 步）：
- $\hat{v}$ 波动大，因为只看最近 10 步的梯度，受随机涨落影响严重
- EDM 估计不稳定，可能提前误判收敛

**如果 $\beta_2$ 太大**（比如 0.9999，窗口 = 10000 步）：
- $\hat{v}$ 过于迟钝，反映的是很久以前的梯度信息
- 当参数已经接近最小值时，$\hat{v}$ 还停留在远离最小值时的大梯度水平
- EDM 被低估，可能延迟收敛判断

**$\beta_2 = 0.999$（窗口 = 1000 步）是 Adam 论文的默认值**，实践中被证明在大多数优化问题上效果良好。对于本项目典型的迭代次数（$10^3 \sim 10^5$），1000 步的窗口既能积累足够的统计量使 $\hat{v}$ 稳定，又能在参数收敛后及时更新。

#### 用 $z = x^2 + 4y^2$ 直观理解

$x$ 方向的 $H_{xx} = 2$，$y$ 方向的 $H_{yy} = 8$。我们希望 $\hat{v}$ 能够区分这两个不同的曲率。

- $\beta_2 = 0.9$（窗口 = 10 步）：只看最近 10 步，可能这 10 步 $x$ 碰巧变化大，$y$ 碰巧变化小，$\hat{v}$ 给出误导性的估计
- $\beta_2 = 0.999$（窗口 = 1000 步）：综合了 1000 步的信息，$\hat{v}_x$ 和 $\hat{v}_y$ 能稳定地反映出 $H_{xx} = 2$ 和 $H_{yy} = 8$ 的 4 倍差异

#### 偏差校正的必要性

$v_0 = 0$ 初始化导致前期 $v_t$ 偏小。以 $\beta_2 = 0.999$ 为例：

$$v_1 = 0.001 \cdot g_1^2 \quad \text{（真实均值的 1/1000）}$$

偏差校正 $\hat{v}_t = v_t / (1 - \beta_2^t)$ 补偿了这个问题：

| 迭代 $t$ | $1 - \beta_2^t$ | 校正倍数 | 效果 |
| --- | --- | --- | --- |
| 1 | 0.001 | ×1000 | 大幅放大，补偿初始偏差 |
| 10 | 0.01 | ×100 | 中等放大 |
| 100 | 0.095 | ×10.5 | 轻微放大 |
| 1000 | 0.632 | ×1.58 | 接近不校正 |
| 5000 | 0.993 | ×1.007 | 几乎无校正（$v$ 已经稳定） |

前 1000 步（= 有效窗口长度）内校正很重要；之后 $\beta_2^t \to 0$，校正因子趋近 1。

### 5.8 计算复杂度

- 每次迭代：只需 $\mathcal{O}(n)$ 次乘法和加法（逐元素操作）
- 不需要额外的 `autograd.grad` 调用
- 不需要存储 $n \times n$ 矩阵，只存储长度为 $n$ 的向量

---

## 6. 两种方法的对比

### 6.1 以 $z = x^2 + 4y^2$ 在点 $(1, 0.5)$ 为例

| | 精确方法 | 对角近似方法 |
| --- | --- | --- |
| 得到的 Hessian | $\begin{pmatrix} 2 & 0 \\ 0 & 8 \end{pmatrix}$（完整矩阵） | $\hat{v} \approx (v_x, v_y)$（只有对角） |
| EDM 计算 | $\frac{1}{2} g^T H^{-1} g = 2.0$ | $\frac{1}{2} \sum g_i^2/\hat{v}_i \approx 2.0$（需要足够迭代） |
| 计算量 | $n+1$ 次 autograd（这里 3 次） | $n$ 次乘法（这里 2 次） |
| 额外内存 | $n \times n$ 矩阵（这里 2×2） | $n$ 向量（这里长度 2） |
| 精确性 | 精确（包含交叉项） | 近似（忽略交叉项，需要迭代预热） |

### 6.2 一般情况对比

| 特性 | 精确方法 (`compute_hessian`) | 对角近似 (`DiagEDMTracker`) |
| --- | --- | --- |
| 计算复杂度 | $\mathcal{O}(n^2)$ 次自动微分 | $\mathcal{O}(n)$ 逐元素运算 |
| 内存复杂度 | $\mathcal{O}(n^2)$ | $\mathcal{O}(n)$ |
| 精确性 | 精确 | 近似（忽略非对角元素） |
| 适用规模 | $n < 1000$ | 任意 $n$ |
| 是否需要预热 | 不需要，单次计算 | 需要，前几十次迭代不准 |
| 能否捕捉参数相关性 | 能（非对角元素） | 不能 |
| 项目中的使用 | `edm_method='exact'` | `edm_method='approximate'` |

### 6.3 什么时候对角近似会失败

当 Hessian 的**非对角元素**很大时，对角近似不准确。例如：

$$z = x^2 + 4y^2 + 3xy$$

$$H = \begin{pmatrix} 2 & 3 \\ 3 & 8 \end{pmatrix}$$

精确 EDM 需要考虑 $x, y$ 之间的相关性（非对角元素 3），对角近似会忽略这一点。

在 Gaus 模型中，$N, \mu, \sigma$ 之间的相关性通常不太强（物理上比较独立），因此对角近似效果较好。

---

## 7. 总结：从 $z = x^2 + 4y^2$ 到 Gaus 模型

```
z = x² + 4y²                          Gaus 模型损失函数 L(N, μ, σ, α₁...αₙ)
├── 参数：x, y (2个)                   ├── 参数：N, μ, σ, α₁...αₙ (203个)
├── Hessian：2×2 矩阵                  ├── Hessian：203×203 矩阵
│   [[2, 0],                           │   计算开销：204 次 autograd.grad
│    [0, 8]]                            │
├── 精确 EDM：                          ├── 精确 EDM：
│   3 次 autograd.grad                  │   204 次 autograd.grad（慢）
│   0.5 × g^T × H^{-1} × g            │   同公式，但矩阵求逆开销大
│                                       │
├── 对角近似 EDM：                      ├── 对角近似 EDM：
│   v_hat ≈ (H_xx, H_yy)              │   v_hat ≈ (H_NN, H_μμ, H_σσ, ...)
│   2 次乘法                            │   203 次乘法（快）
│   0.5 × Σ g_i²/v_hat_i              │   同公式
```

核心思想不变：Hessian 描述曲率 → 曲率决定最优步长 → EDM 利用曲率估计到最小值的距离。精确方法算完整矩阵，近似方法只算对角线，用速度换精度。
