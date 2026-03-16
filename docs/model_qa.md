# model.py 中 Gaus 与 Loss 类的两个关键问题

## 问题 1：alpha 的缩放不是多此一举吗？

### 代码回顾

```python
# __init__ 中：
self.alpha = nn.Parameter(torch.zeros_like(sigma_b2b) / sigma_b2b)  # = 0

# forward 中：
b2b = self.alpha * self.b2b_scale   # b2b_scale = sigma_b2b
```

看起来 `alpha = 0 / sigma_b2b = 0`，然后 `b2b = 0 * sigma_b2b = 0`，初始值确实是 0。但这**不是多此一举**，因为 `alpha` 在优化过程中会被更新，不会一直是 0。

### 关键：alpha 和 b2b 是两个不同的量

| 量 | 含义 | 典型范围 | 单位 |
| --- | --- | --- | --- |
| `alpha` | 系统误差偏离了几个标准差（内部参数） | $\sim \mathcal{O}(1)$ | 无量纲（"几个 $\sigma$"） |
| `b2b` = `alpha * sigma_b2b` | 实际的系统误差偏移量（物理参数） | $\sim \mathcal{O}(0.03)$ | 与计数同单位 |

`alpha` 不是物理量，而是**以标准差为单位的偏移量**。例如 `alpha = 1.5` 表示"系统误差偏离了 1.5 个标准差"。

### 这样做有三个理由

**理由 1：Loss 中的 pull term 有简洁的统计含义**

```python
# Loss.forward() 中：
pull = self.gaus.alpha**2
```

如果直接用物理量 `b2b`，pull term 需要写成 `(b2b / sigma_b2b)**2`，更复杂。

用 `alpha` 后，`alpha**2` 直接就是 $\chi^2$ 贡献——它度量的是"这个 bin 的系统误差偏离了先验中心几个 $\sigma$"。这是高能物理中约束拟合的标准写法：

$$\mathcal{L} = \chi^2_{\text{stat}} + \sum_i \alpha_i^2$$

每个 $\alpha_i^2$ 就是一个标准正态先验 $\alpha_i \sim N(0, 1)$ 的负对数似然。

**理由 2：参数缩放使优化器更高效**

与 N, mu, sigma 的缩放完全类比。`sigma_b2b` 扮演的角色就是 `b2b_scale`：

| 参数 | 物理值 | scale | 内部参数 = 物理值 / scale |
| --- | --- | --- | --- |
| N | ~395000 | 6000 | ~65.8 |
| mu | ~0.01 | 0.0033 | ~3.03 |
| sigma | ~1.008 | 0.0023 | ~438 |
| **b2b** | **~0（±0.03）** | **sigma_b2b = 0.03** | **alpha ~0（±1）** |

所有内部参数的变化范围都在 $\mathcal{O}(1)$，SGD 用统一的学习率就能同时更新所有参数。

**理由 3：初始化写法是为了泛化**

`torch.zeros_like(sigma_b2b) / sigma_b2b` 而不是直接写 `torch.zeros(...)`，是为了：
- 自动匹配 `sigma_b2b` 的形状（向量长度 = bin 数）
- 自动匹配数据类型和设备
- 如果未来初始值不是 0（比如从前一次拟合的结果开始），只需改成 `torch.tensor(b2b_init) / sigma_b2b`

### 用具体数字走一遍

假设某个 bin 的 `sigma_b2b = 0.03`，优化过程中 alpha 被更新为 1.5：

```
alpha = 1.5                           （偏离了 1.5 个标准差）
b2b = alpha * sigma_b2b = 1.5 × 0.03 = 0.045  （实际偏移量 4.5%）
pull = alpha² = 2.25                  （χ² 惩罚）
n_exp_corrected = n_exp * (1 + 0.045) （期望计数增加 4.5%）
```

如果不做缩放，直接让优化器调 `b2b = 0.045`：
- 优化器需要在 $\mathcal{O}(0.03)$ 的精度上调参，同时 N 在 $\mathcal{O}(10^5)$ 上调参
- pull term 要写成 `(b2b / sigma_b2b)**2 = (0.045/0.03)² = 2.25`，多一次除法
- 不同 bin 的 `sigma_b2b` 可能不同，参数范围不统一

---

## 问题 2：缩放后求导为什么要除以 scale

### 代码回顾

```python
def grad(self):
    return torch.cat([
        torch.tensor([
            self.N.grad / self.N_scale,
            self.mu.grad / self.mu_scale,
            self.sigma.grad / self.sigma_scale,
        ]),
        self.alpha.grad / self.b2b_scale,
    ])
```

PyTorch 计算的 `self.N.grad` 是 $\partial\mathcal{L}/\partial\tilde{N}$（对**内部参数**的导数），但 Minuit 需要 $\partial\mathcal{L}/\partial N$（对**物理参数**的导数）。为什么除以 scale 就能转换？

### 数学推导

设物理参数为 $\theta$，内部参数为 $\tilde{\theta}$，缩放关系为：

$$\theta = \tilde{\theta} \cdot s$$

其中 $s$ 是 scale 因子。损失函数 $\mathcal{L}$ 最终依赖的是物理参数 $\theta$，但 PyTorch 的计算图中参数是 $\tilde{\theta}$。

由**链式法则**：

$$\frac{\partial \mathcal{L}}{\partial \tilde{\theta}} = \frac{\partial \mathcal{L}}{\partial \theta} \cdot \frac{\partial \theta}{\partial \tilde{\theta}}$$

因为 $\theta = \tilde{\theta} \cdot s$，所以：

$$\frac{\partial \theta}{\partial \tilde{\theta}} = s$$

代入得：

$$\frac{\partial \mathcal{L}}{\partial \tilde{\theta}} = \frac{\partial \mathcal{L}}{\partial \theta} \cdot s$$

解出物理参数的梯度：

$$\boxed{\frac{\partial \mathcal{L}}{\partial \theta} = \frac{1}{s} \cdot \frac{\partial \mathcal{L}}{\partial \tilde{\theta}}}$$

这就是代码中 `self.N.grad / self.N_scale` 的数学含义。

### 逐个参数验证

以 $N$ 为例，$N = \tilde{N} \cdot s_N$，其中 $s_N = 6000$：

$$\frac{\partial \mathcal{L}}{\partial N} = \frac{1}{s_N} \cdot \frac{\partial \mathcal{L}}{\partial \tilde{N}} = \frac{\texttt{self.N.grad}}{6000}$$

以 $\alpha$ 为例，$b2b = \alpha \cdot \sigma_{b2b}$，即 $\alpha$ 是内部参数，$b2b$ 是物理参数，$s = \sigma_{b2b}$：

$$\frac{\partial \mathcal{L}}{\partial b2b} = \frac{1}{\sigma_{b2b}} \cdot \frac{\partial \mathcal{L}}{\partial \alpha} = \frac{\texttt{self.alpha.grad}}{\texttt{self.b2b\_scale}}$$

### 用 $z = x^2 + 4y^2$ 的具体数字验证

设 $x = \tilde{x} \cdot 2$（scale $s = 2$），当前 $\tilde{x} = 2$，即物理 $x = 4$。

$$z = x^2 + 4y^2 = (\tilde{x} \cdot 2)^2 + 4y^2 = 4\tilde{x}^2 + 4y^2$$

PyTorch 计算的是对内部参数的导数：

$$\frac{\partial z}{\partial \tilde{x}} = 8\tilde{x} = 8 \times 2 = 16$$

物理参数的导数：

$$\frac{\partial z}{\partial x} = 2x = 2 \times 4 = 8$$

用公式转换验证：

$$\frac{\partial z}{\partial x} = \frac{1}{s} \cdot \frac{\partial z}{\partial \tilde{x}} = \frac{16}{2} = 8 \quad \checkmark$$

### 为什么 SGD 不需要这个转换，而 Minuit 需要

**SGD** 在内部参数空间 $\tilde{\theta}$ 中工作，直接用 `self.N.grad`（即 $\partial\mathcal{L}/\partial\tilde{N}$）来更新 $\tilde{N}$。缩放的效果已经隐含在梯度中——$\partial\mathcal{L}/\partial\tilde{\theta} = s \cdot \partial\mathcal{L}/\partial\theta$，相当于给物理参数分配了等效学习率 $\eta \cdot s^2$。SGD 不需要知道物理梯度。

**Minuit** 在物理参数空间 $\theta$ 中工作。它把物理参数值传给 `update()`，期望 `grad()` 返回物理参数的梯度 $\partial\mathcal{L}/\partial\theta$。所以必须做 `/scale` 的转换。

```
SGD 路径：
  optimizer 更新 θ̃  →  forward 用 θ̃ × s 计算  →  backward 得到 ∂L/∂θ̃  →  直接用于更新 θ̃
  （不需要转换，缩放效果隐含在 ∂L/∂θ̃ 中）

Minuit 路径：
  Minuit 给出 θ  →  update() 写入 θ̃ = θ/s  →  forward 计算  →  backward 得到 ∂L/∂θ̃
                                                                      ↓
                                                              grad() 返回 ∂L/∂θ̃ / s = ∂L/∂θ
                                                                      ↓
                                                              Minuit 用 ∂L/∂θ 更新 θ
```
