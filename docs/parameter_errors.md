# iMinuit 参数误差估计

iMinuit 提供两种参数误差估计方法：**Hessian（对称误差）** 和 **MINOS（非对称误差）**。

---

## 1. Hessian 方法（对称误差）

### 原理

在最小值点 $\hat{\theta}$ 处，对负对数似然函数（或 $\chi^2/2$）做二阶 Taylor 展开：

$$
-\ln L(\theta) \approx -\ln L(\hat{\theta}) + \frac{1}{2} (\theta - \hat{\theta})^T \, H \, (\theta - \hat{\theta})
$$

其中 Hessian 矩阵的元素为：

$$
H_{ij} = \frac{\partial^2 (-\ln L)}{\partial \theta_i \, \partial \theta_j} \bigg|_{\theta = \hat{\theta}}
$$

协方差矩阵是 Hessian 矩阵的逆：

$$
V = H^{-1}
$$

参数 $\theta_i$ 的标准误差为：

$$
\sigma_i = \sqrt{V_{ii}}
$$

参数之间的相关系数为：

$$
\rho_{ij} = \frac{V_{ij}}{\sqrt{V_{ii} \, V_{jj}}}
$$

### iMinuit 调用

```python
m = Minuit(cost_function, **initial_params)
m.migrad()   # 最小化，同时计算 Hessian
m.hesse()    # 可选：用更精确的方法重新计算 Hessian

print(m.values)  # 最佳拟合值
print(m.errors)  # 对称误差 sigma_i
print(m.covariance)  # 协方差矩阵 V
```

### 适用场景

- 负对数似然在最小值附近近似为二次函数（抛物线形状）
- 参数远离物理边界
- 数据量足够大，渐近正态近似成立

### 局限性

- 假设似然函数是对称的抛物线，真实情况可能不对称
- 参数接近边界时（如接近 0 的正定参数），二次近似失效
- 只给出一个对称误差 $\pm \sigma$，无法反映不对称性

---

## 2. MINOS 方法（非对称误差）

### 原理

MINOS 使用 **profile likelihood** 方法。对于感兴趣的参数 $\theta_i$，固定其值为 $\theta_i = \theta_i^{\text{test}}$，对其余所有参数重新最小化：

$$
-\ln L_{\text{profile}}(\theta_i^{\text{test}}) = \min_{\theta_{j \neq i}} \left[ -\ln L(\theta_i^{\text{test}}, \theta_{j \neq i}) \right]
$$

然后寻找使得下式成立的 $\theta_i$ 值：

$$
\Delta(-\ln L) = -\ln L_{\text{profile}}(\theta_i^{\text{test}}) - (-\ln L(\hat{\theta})) = \frac{1}{2}
$$

$\Delta(-\ln L) = 1/2$ 对应 $1\sigma$（68.3% CL）置信区间。这来自 Wilks 定理：在大样本极限下，$-2\Delta\ln L$ 服从 $\chi^2(1)$ 分布，而 $\chi^2(1)$ 的 68.3% 分位数为 1.0，因此 $\Delta(-\ln L) = 0.5$。

对于 $\chi^2$ 拟合，$\text{FCN} = \chi^2$，对应条件变为 $\Delta\chi^2 = 1$（因为 $-\ln L = \chi^2/2$）。

这将给出非对称的置信区间：

$$
\theta_i \in [\hat{\theta}_i + \sigma_i^{-}, \, \hat{\theta}_i + \sigma_i^{+}]
$$

其中 $\sigma_i^{-} < 0$（下误差），$\sigma_i^{+} > 0$（上误差），一般 $|\sigma_i^{-}| \neq \sigma_i^{+}$。

### iMinuit 调用

```python
m = Minuit(cost_function, **initial_params)
m.migrad()
m.minos()    # 计算所有参数的 MINOS 误差

# 或只对特定参数
m.minos("param_name")

# 访问结果
me = m.merrors["param_name"]
print(me.lower)  # sigma^-（负值）
print(me.upper)  # sigma^+（正值）
```

### 适用场景

- 似然函数不对称（如泊松计数的低统计量区域）
- 参数接近物理边界
- 需要精确的置信区间而非近似
- 参数之间存在强相关

### 注意事项

- 计算量比 Hessian 大得多：每个参数需要多次重新最小化
- 需要先成功运行 `migrad()`
- 如果 MINOS 给出的误差与 Hessian 误差差异很大，说明二次近似不好，应使用 MINOS 结果

---

## 3. 两种方法的比较

| 特性 | Hessian | MINOS |
|------|---------|-------|
| 误差类型 | 对称 $\pm \sigma$ | 非对称 $\sigma^-, \sigma^+$ |
| 数学基础 | 二阶 Taylor 展开 | Profile likelihood |
| 计算速度 | 快（一次矩阵求逆） | 慢（每个参数多次最小化） |
| 对非抛物线似然 | 近似，可能不准确 | 精确 |
| 参数相关性处理 | 通过协方差矩阵 | 自动包含（profile 过程中其余参数浮动） |
| 输出 | 协方差矩阵 + 相关矩阵 | 每个参数的上下误差 |

---

## 4. 数学例子

### 例子：泊松计数的非对称误差

观测到 $n = 4$ 个事件，模型期望为 $\mu$。负对数似然为：

$$
-\ln L(\mu) = \mu - n \ln \mu + \ln(n!)
$$

**最佳估计**：$\hat{\mu} = n = 4$

**Hessian 方法**：

$$
\frac{d^2(-\ln L)}{d\mu^2} = \frac{n}{\mu^2} \bigg|_{\mu=4} = \frac{4}{16} = \frac{1}{4}
$$

$$
\sigma = \sqrt{H^{-1}} = \sqrt{4} = 2
$$

结果：$\mu = 4 \pm 2$（对称）

**MINOS 方法**：

求解 $-\ln L(\mu) - (-\ln L(4)) = \frac{1}{2}$：

$$
\mu - 4\ln\mu - (4 - 4\ln 4) = \frac{1}{2}
$$

$$
\mu - 4\ln\mu - 4 + 4\ln 4 = \frac{1}{2}
$$

数值求解得到两个根：

- 下界：$\mu^{-} \approx 2.34$，即 $\sigma^{-} \approx -1.66$
- 上界：$\mu^{+} \approx 6.16$，即 $\sigma^{+} \approx +2.16$

结果：$\mu = 4^{+2.16}_{-1.66}$（非对称）

**对比**：Hessian 给出的对称误差 $\pm 2$ 是两个不对称误差的某种平均。当计数较小时（如这里 $n=4$），泊松分布明显不对称，MINOS 的结果更准确。随着 $n$ 增大，泊松分布趋向正态，两种方法的结果趋于一致。

---

## 5. errordef 参数

iMinuit 中的 `errordef` 参数决定了 $\Delta\text{FCN}$ 对应 $1\sigma$ 的阈值：

| 场景 | FCN 定义 | `errordef` |
|------|----------|------------|
| 负对数似然 | $\text{FCN} = -\ln L$ | `errordef = 0.5` |
| $\chi^2$ 拟合 | $\text{FCN} = \chi^2$ | `errordef = 1.0` |
| 最小二乘（iminuit cost） | $\text{FCN} = \sum r_i^2$ | `errordef = 1.0` |

使用 iminuit 内置的 cost 函数时（如 `UnbinnedNLL`, `BinnedNLL`, `LeastSquares`），`errordef` 会自动设置。手动构建 FCN 时需要自行指定：

```python
# 手动指定 errordef
m = Minuit(my_nll, ...)
m.errordef = Minuit.LIKELIHOOD  # = 0.5
# 或
m.errordef = Minuit.LEAST_SQUARES  # = 1.0
```
