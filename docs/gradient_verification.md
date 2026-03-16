# 梯度验证代码的数学解释与 Bug 分析

## 模型

每个 bin $i$ 的期望计数为：

$$n_{\text{exp},i} = N \cdot \frac{1}{\sqrt{2\pi}\sigma} \exp\left(-\frac{(x_i - \mu)^2}{2\sigma^2}\right) \cdot w \cdot (1 + b2b_i)$$

其中 $b2b_i = \alpha_i \cdot \sigma_{b2b,i}$ 是 bin-by-bin 的系统误差。

## 损失函数

$$L = \sum_i \left[ \frac{(n_{\text{exp},i} - n_{\text{obs},i})^2}{n_{\text{obs},i}} + \alpha_i^2 \right]$$

第一项是 Pearson $\chi^2$，第二项是对系统误差的约束（pull term）。

## 对 $b2b_i$ 的梯度推导

记 $g_i = \frac{n_{\text{exp},i}}{1 + b2b_i}$（不含系统误差的裸期望值），则：

$$\frac{\partial n_{\text{exp},i}}{\partial b2b_i} = g_i = \frac{n_{\text{exp},i}}{1 + b2b_i}$$

$$\frac{\partial L}{\partial b2b_i} = \underbrace{\frac{2(n_{\text{exp},i} - n_{\text{obs},i})}{n_{\text{obs},i}} \cdot \frac{n_{\text{exp},i}}{1 + b2b_i}}_{\text{grad\_main}} + \underbrace{\frac{2\, b2b_i}{\sigma_{b2b,i}^2}}_{\text{grad\_pull}}$$

代码中的手算公式与此一致，数学是正确的。

## 代码中的 Bug

以下这行有问题：

```python
gaus = Gaus(x, b2b, b2b_sigma)
```

`Gaus` 的构造函数签名是 `Gaus(x, sigma_b2b, N_scale=6000, ...)`，所以实际传入的是：

- `sigma_b2b = b2b`（实际的 b2b 值，而非其标准差）
- `N_scale = b2b_sigma`（一个 ~0.03 的小数，而非 6000）

这导致这个独立 Gaus 的 `N_scale`、`b2b_scale` 全错，算出的 `n_exp` 也不对。

**修复：** 改为

```python
gaus = Gaus(x, b2b_sigma)
```

这样 `sigma_b2b` 正确传入，其余参数用默认值。
