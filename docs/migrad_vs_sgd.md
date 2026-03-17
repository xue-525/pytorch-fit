# Migrad 与 SGD 的对比分析

## 1. 核心区别：一句话总结

- **SGD**：用固定标量学习率 $\eta$ 沿梯度方向走，不关心曲率
- **Migrad**：用不断更新的协方差矩阵 $V \approx H^{-1}$ 乘以梯度来决定步长和方向，自动适应曲率

---

## 2. SGD 的更新规则

$$\theta_{n+1} = \theta_n - \eta \cdot g_n$$

其中 $g_n = \nabla f(\theta_n)$ 是当前梯度，$\eta$ 是标量学习率。

**特点**：
- 步长 = $\eta \times$ 梯度大小，所有参数共用同一个 $\eta$
- 方向 = 负梯度方向（最速下降方向）
- 不利用任何二阶信息（曲率）

用 $z = x^2 + 4y^2$ 在点 $(4, 1)$ 举例（$\eta = 0.1$）：

$$g = (2 \times 4, \; 8 \times 1) = (8, \; 8)$$

$$\Delta\theta = -0.1 \times (8, 8) = (-0.8, -0.8)$$

$x$ 和 $y$ 走了相同的步长 0.8，但 $y$ 方向只需要走 1.0 就到最小值，$x$ 方向需要走 4.0。步长分配不合理。

---

## 3. Migrad 的更新规则（变度量法）

Migrad 使用的是 **变度量法**（Variable Metric Method），也叫 **拟 Newton 法**。更新规则为：

$$\theta_{n+1} = \theta_n - \alpha_n \cdot V_n \cdot g_n$$

其中：
- $V_n$：第 $n$ 步的**协方差矩阵估计**（近似 $H^{-1}$），是一个 $p \times p$ 矩阵
- $g_n$：当前梯度
- $\alpha_n$：沿搜索方向的**线搜索**步长（不是固定的，每步都通过一维搜索确定）

与 SGD 的关键区别在于 $V_n \cdot g_n$——矩阵乘以向量，而不是标量乘以向量。

### 3.1 用 $z = x^2 + 4y^2$ 对比

假设 $V$ 已经收敛到 $H^{-1}$：

$$V = H^{-1} = \begin{pmatrix} 1/2 & 0 \\ 0 & 1/8 \end{pmatrix}$$

在点 $(4, 1)$，梯度 $g = (8, 8)$：

$$V \cdot g = \begin{pmatrix} 1/2 & 0 \\ 0 & 1/8 \end{pmatrix} \begin{pmatrix} 8 \\ 8 \end{pmatrix} = \begin{pmatrix} 4 \\ 1 \end{pmatrix}$$

取 $\alpha = 1$（线搜索的理想结果）：

$$\theta_1 = (4, 1) - 1 \times (4, 1) = (0, 0)$$

**一步到达最小值！** 因为 $V = H^{-1}$ 精确地补偿了不同方向的曲率差异：$x$ 方向曲率小（$H_{xx} = 2$），给更大的步长（$V_{xx} = 1/2$）；$y$ 方向曲率大（$H_{yy} = 8$），给更小的步长（$V_{yy} = 1/8$）。

### 3.2 Migrad 的完整迭代流程

```
初始化：θ₀ = 初始参数, V₀ = 初始协方差矩阵估计（通常是单位矩阵或基于初始步长的对角矩阵）

循环：
    1. 计算梯度      g_n = ∇f(θ_n)
    2. 确定搜索方向   d_n = -V_n · g_n
    3. 线搜索        α_n = argmin_α f(θ_n + α · d_n)    ← SGD 没有这一步
    4. 更新参数      θ_{n+1} = θ_n + α_n · d_n
    5. 计算新梯度     g_{n+1} = ∇f(θ_{n+1})
    6. 更新 V        V_{n+1} = DFP公式(V_n, δθ, δg)     ← SGD 没有这一步
    7. 检查收敛      EDM < tolerance × 2 × UP ?

其中：δθ = θ_{n+1} - θ_n,  δg = g_{n+1} - g_n
```

SGD 只有步骤 1 和 4（且 4 中用 $\eta \cdot g$ 代替 $\alpha \cdot V \cdot g$）。Migrad 比 SGD 多了三个关键操作：**线搜索**（步骤 3）、**协方差矩阵更新**（步骤 6）、**EDM 收敛判断**（步骤 7）。

---

## 4. Migrad 如何收敛：协方差矩阵 $V$ 的演化

### 4.1 DFP 更新公式

Migrad 使用 Davidon-Fletcher-Powell（DFP）公式更新协方差矩阵：

$$V_{n+1} = V_n + \frac{\delta\theta \; \delta\theta^T}{\delta\theta^T \; \delta g} - \frac{V_n \; \delta g \; \delta g^T \; V_n}{\delta g^T \; V_n \; \delta g}$$

其中 $\delta\theta = \theta_{n+1} - \theta_n$，$\delta g = g_{n+1} - g_n$。

**这个公式的作用**：每一步利用 $(\delta\theta, \delta g)$ 这一对信息，"修正" $V$ 使之更接近真实的 $H^{-1}$。

### 4.2 用 $z = x^2 + 4y^2$ 演示 $V$ 的演化

初始 $V_0 = I$（单位矩阵，即假设所有方向曲率相同）：

$$V_0 = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$$

**第 1 步**：从 $\theta_0 = (4, 1)$ 出发

搜索方向：$d_0 = -V_0 \cdot g_0 = -I \cdot (8, 8) = (-8, -8)$

线搜索：沿 $(-8, -8)$ 方向找 $\alpha$ 使 $f$ 最小

$$f(\theta_0 + \alpha \cdot d_0) = (4 - 8\alpha)^2 + 4(1 - 8\alpha)^2$$

$$= 64\alpha^2 - 64\alpha + 16 + 256\alpha^2 - 64\alpha + 4$$

$$= 320\alpha^2 - 128\alpha + 20$$

$$\frac{d}{d\alpha} = 640\alpha - 128 = 0 \implies \alpha = 0.2$$

更新参数：

$$\theta_1 = (4, 1) + 0.2 \times (-8, -8) = (2.4, -0.6)$$

计算 DFP 更新所需的量：

$$\delta\theta = \theta_1 - \theta_0 = (-1.6, -1.6)$$

$$g_1 = (2 \times 2.4, \; 8 \times (-0.6)) = (4.8, -4.8)$$

$$\delta g = g_1 - g_0 = (4.8 - 8, \; -4.8 - 8) = (-3.2, -12.8)$$

DFP 更新（计算各项）：

$$\delta\theta^T \delta g = (-1.6)(-3.2) + (-1.6)(-12.8) = 5.12 + 20.48 = 25.6$$

$$\frac{\delta\theta \; \delta\theta^T}{\delta\theta^T \delta g} = \frac{1}{25.6}\begin{pmatrix} 2.56 & 2.56 \\ 2.56 & 2.56 \end{pmatrix} = \begin{pmatrix} 0.1 & 0.1 \\ 0.1 & 0.1 \end{pmatrix}$$

$$V_0 \; \delta g = \begin{pmatrix} -3.2 \\ -12.8 \end{pmatrix}, \quad \delta g^T V_0 \delta g = (-3.2)^2 + (-12.8)^2 = 10.24 + 163.84 = 174.08$$

$$\frac{V_0 \delta g \; \delta g^T V_0}{\delta g^T V_0 \delta g} = \frac{1}{174.08}\begin{pmatrix} 10.24 & 40.96 \\ 40.96 & 163.84 \end{pmatrix} = \begin{pmatrix} 0.0588 & 0.2353 \\ 0.2353 & 0.9412 \end{pmatrix}$$

$$V_1 = V_0 + \begin{pmatrix} 0.1 & 0.1 \\ 0.1 & 0.1 \end{pmatrix} - \begin{pmatrix} 0.0588 & 0.2353 \\ 0.2353 & 0.9412 \end{pmatrix} = \begin{pmatrix} 1.0412 & -0.1353 \\ -0.1353 & 0.1588 \end{pmatrix}$$

对比真实的 $H^{-1}$：

$$H^{-1} = \begin{pmatrix} 0.5 & 0 \\ 0 & 0.125 \end{pmatrix}$$

仅经过 1 步，$V_1$ 已经在向 $H^{-1}$ 靠近：$V_{22}$ 从 1.0 降到了 0.159（真实值 0.125）。再经过几步迭代，$V$ 会趋向精确的 $H^{-1}$。

**对于纯二次函数，$n$ 个参数最多需要 $n$ 步就能让 $V$ 精确等于 $H^{-1}$**（理论保证）。

### 4.3 收敛阶段分析

Migrad 的收敛可以分为两个阶段：

```
阶段 1：V 还不准确（前几步）
├── V ≈ I，搜索方向 ≈ 负梯度方向（类似最速下降法）
├── 但有线搜索保底，每步都能保证 f 下降
└── 每步通过 DFP 公式不断修正 V

阶段 2：V ≈ H⁻¹（接近收敛时）
├── 搜索方向 ≈ Newton 方向，具有二次收敛速度
├── 少数几步就能到达极高精度
└── V 本身就是协方差矩阵的估计，可直接给出参数误差
```

这就是为什么 Migrad 通常只需要几十到几百次迭代，而 SGD 可能需要上万次。

---

## 5. 线搜索：Migrad 比 SGD 多的一步

### 5.1 为什么 SGD 不做线搜索

SGD 的步长完全由 $\eta$ 决定。如果 $\eta$ 太大，函数值可能上升；如果太小，收敛很慢。

Migrad 在确定搜索方向 $d = -V \cdot g$ 后，会沿这个方向做**一维优化**，找到使 $f(\theta + \alpha \cdot d)$ 最小的 $\alpha$。这保证了：

1. **每步函数值严格下降**（SGD 不保证，尤其是学习率大时）
2. **自动确定步长大小**（不需要手动调 $\eta$）

### 5.2 线搜索的开销

线搜索需要额外的函数求值（通常 2-5 次），这是 Migrad 每步比 SGD 慢的主要原因。但由于总迭代步数远少于 SGD，总开销通常更小。

### 5.3 用 $z = x^2 + 4y^2$ 说明线搜索的作用

在上面的例子中，搜索方向 $d_0 = (-8, -8)$：

| $\alpha$ | $\theta$ | $z$ |
| --- | --- | --- |
| 0 | (4, 1) | 20 |
| 0.1 | (3.2, 0.2) | 10.4 |
| **0.2** | **(2.4, -0.6)** | **7.2** ← 最优 |
| 0.3 | (1.6, -1.4) | 10.4 |
| 0.5 | (0, -3) | 36 |

线搜索精确找到 $\alpha = 0.2$，避免了 $\alpha$ 过大导致的函数值回升。SGD 用固定 $\eta = 0.1$ 只走到 $z = 10.4$，而 Migrad 用 $\alpha = 0.2$ 走到了 $z = 7.2$。

---

## 6. 逐项对比总结

| 特性 | SGD | Migrad |
| --- | --- | --- |
| 步长公式 | $\eta \cdot g$（标量 × 向量） | $\alpha \cdot V \cdot g$（标量 × 矩阵 × 向量） |
| 步长确定 | 固定 $\eta$（或调度器） | 线搜索自动确定 $\alpha$ |
| 曲率信息 | 无 | $V \approx H^{-1}$（完整矩阵） |
| 参数缩放 | 需要手动设定 scale | 不需要，$V$ 自动适应 |
| 参数相关性 | 忽略 | $V$ 的非对角元素自动捕捉 |
| 收敛速度 | 线性收敛 | 超线性收敛（接近二次） |
| 每步开销 | $\mathcal{O}(n)$ | $\mathcal{O}(n^2)$（$V$ 的存储和更新） |
| 总迭代次数 | 通常 $10^3 \sim 10^5$ | 通常 $10^1 \sim 10^2$ |
| 适用场景 | 参数多（$n > 10^4$）、stochastic | 参数少（$n < 10^3$）、deterministic |

---

## 7. Migrad 的方法能否借鉴到 SGD 上

### 7.1 直接搬过来：L-BFGS

最直接的借鉴就是 **L-BFGS**（Limited-memory BFGS），PyTorch 已经内置：

```python
optimizer = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=20, line_search_fn='strong_wolfe')
```

L-BFGS 与 Migrad 的思路几乎一样：
- 用历史的 $(\delta\theta, \delta g)$ 对来隐式构建 $V \approx H^{-1}$
- 包含线搜索
- 超线性收敛

**区别**：L-BFGS 不存完整的 $n \times n$ 矩阵，而是只保留最近 $m$ 步的 $(\delta\theta, \delta g)$（通常 $m = 5 \sim 20$），内存开销从 $\mathcal{O}(n^2)$ 降到 $\mathcal{O}(mn)$。

**对本项目的适用性**：bins = 200 时参数量 $n = 203$，完全在 L-BFGS 的能力范围内。预期效果接近 Migrad。

### 7.2 部分借鉴：对角预条件化

如果不想用 L-BFGS，可以只借鉴 Migrad 的**对角部分**——这正是本项目中 `scale` 机制在做的事：

| Migrad 的做法 | SGD 的借鉴 |
| --- | --- |
| $V \approx H^{-1}$（完整矩阵） | `scale` $\approx \text{diag}(H^{-1})$（只取对角） |
| DFP 公式动态更新 $V$ | `scale` 固定不变（手动设定） |

改进方向：让 `scale` 也动态更新，这就是 **Adam 优化器**的思路。

### 7.3 更好的借鉴：Adam 优化器

Adam 可以看作 SGD + Migrad 对角部分的融合：

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t \quad \text{（一阶矩：动量）}$$

$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \quad \text{（二阶矩：近似对角 Hessian）}$$

$$\theta_{t+1} = \theta_t - \eta \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

对比三种方法：

| | 步长公式 | 曲率信息 |
| --- | --- | --- |
| SGD | $\eta \cdot g$ | 无 |
| Adam | $\eta \cdot g / \sqrt{v}$ | 对角 $H$（自动学习） |
| Migrad | $\alpha \cdot V \cdot g$ | 完整 $H^{-1}$（DFP 更新） |

Adam 用 $1/\sqrt{v_i}$ 自动为每个参数分配不同的有效学习率，相当于**自动学习的 `scale`**，不需要手动设定 `N_scale`、`mu_scale` 等。

在本项目中使用 Adam：

```python
optimizer = torch.optim.Adam(poisson.parameters(), lr=1e-3)
```

预期效果：
- 不再需要手动设定 `scale`（Adam 自动学习）
- 收敛速度介于 SGD 和 Migrad 之间
- 仍然是 $\mathcal{O}(n)$ 每步开销

### 7.4 各方案对比（以本项目 Gaus 拟合为背景）

```
                    收敛速度        每步开销     需要手动 scale     实现难度
                    ─────────     ─────────    ──────────────    ────────
SGD（当前）          慢（线性）      O(n)         需要              已实现
SGD + scale（当前）  中等            O(n)         需要              已实现
Adam                 较快            O(n)         不需要            改 1 行
L-BFGS               快（超线性）    O(mn)        不需要            改几行
Migrad（iMinuit）     快（超线性）    O(n²)        不需要            已实现
```

### 7.5 为什么本项目选择 SGD 而不直接用 Migrad

从纯效率角度看，Migrad 对本项目的 200 参数规模完全够用。但本项目的目的之一是**探索 SGD 在物理拟合中的可行性**，包括：

1. SGD 基于 PyTorch 自动微分，可以无缝扩展到更复杂的模型（深度学习模型、生成模型等），而 Minuit 需要手动定义函数接口
2. SGD 的 $\mathcal{O}(n)$ 每步开销在参数量极大时（$n > 10^4$）优势明显
3. SGD 自然支持 GPU 加速，Minuit 不支持
4. 通过引入 EDM 收敛判据，可以让 SGD 拥有与 Minuit 相同的收敛判断标准

---

## 8. 具体改进建议

### 建议 1：用 Adam 替换 SGD（最小改动，去掉手动 scale）

```python
# torch_helper.py 中，只需改一行：
# 原来：optimizer = torch.optim.SGD(poisson.parameters(), lr=lr)
# 改为：
optimizer = torch.optim.Adam(poisson.parameters(), lr=1e-3)
```

同时可以去掉 `model.py` 中 `Gaus` 类的 `N_scale, mu_scale, sigma_scale`，让 Adam 自动处理参数缩放。

### 建议 2：用 L-BFGS（最接近 Migrad 的效果）

```python
optimizer = torch.optim.LBFGS(
    poisson.parameters(),
    lr=1,
    max_iter=20,
    history_size=10,
    line_search_fn='strong_wolfe'
)

# 注意：L-BFGS 的使用方式与 SGD 不同，需要闭包
for i in range(n_iter):
    def closure():
        optimizer.zero_grad()
        loss = poisson()
        loss.backward()
        return loss
    loss = optimizer.step(closure)
```

### 建议 3：混合策略（SGD 预热 + L-BFGS 精修）

```python
# 阶段 1：SGD 快速接近最小值附近（不需要精确）
optimizer_sgd = torch.optim.SGD(poisson.parameters(), lr=1e-2)
for i in range(1000):
    optimizer_sgd.zero_grad()
    loss = poisson()
    loss.backward()
    optimizer_sgd.step()

# 阶段 2：L-BFGS 精确收敛到最小值
optimizer_lbfgs = torch.optim.LBFGS(poisson.parameters(), line_search_fn='strong_wolfe')
for i in range(100):
    def closure():
        optimizer_lbfgs.zero_grad()
        loss = poisson()
        loss.backward()
        return loss
    optimizer_lbfgs.step(closure)
```

这种混合策略类似于 iMinuit 的 `strategy=2`：先做粗略搜索，再做精确收敛。
