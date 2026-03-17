# PyTorch 自动求导教程

PyTorch 提供了强大的自动微分机制（autograd），可以自动计算张量的梯度。本文通过一个简单的数学例子介绍三种常用的求导方式。

## 数学例子

$$z = x^2 + y^2$$

当 $x=2, y=3$ 时：

$$\frac{\partial z}{\partial x} = 2x = 4, \quad \frac{\partial z}{\partial y} = 2y = 6$$

---

## 1. `requires_grad` + `backward()`

最常用的方式。对标量结果调用 `.backward()`，梯度自动累积到每个叶子张量的 `.grad` 属性中。

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)

z = x**2 + y**2
z.backward()

print(x.grad)  # tensor(4.)
print(y.grad)  # tensor(6.)
```

**要点：**
- 创建张量时设置 `requires_grad=True`，PyTorch 才会记录计算图
- `backward()` 只能对标量调用；若 z 不是标量，需传入与 z 同形状的 `gradient` 参数
- 梯度会**累加**，多次 `backward()` 前需要手动 `x.grad.zero_()` 清零

### 非标量的情况

如果 z 是向量，需要传入权重向量：

```python
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
z = x**2

# 传入与 z 同形状的向量（通常用全 1 向量求各分量的梯度）
z.backward(torch.ones_like(z))

print(x.grad)  # tensor([2., 4., 6.])
```

---

## 2. `torch.autograd.grad()`

函数式接口，不修改 `.grad` 属性，而是直接返回梯度张量。适合需要高阶导数或不想污染 `.grad` 的场景。

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)

z = x**2 + y**2

# 返回值是一个 tuple
dz_dx, dz_dy = torch.autograd.grad(z, [x, y])

print(dz_dx)  # tensor(4.)
print(dz_dy)  # tensor(6.)
```

**要点：**
- 第一个参数是输出，第二个参数是要求导的变量（列表）
- 默认会释放计算图；若需要多次求导，设 `create_graph=True`

### 计算二阶导数

```python
x = torch.tensor(2.0, requires_grad=True)
z = x**3  # dz/dx = 3x^2, d²z/dx² = 6x

# 一阶导数，保留计算图
dz_dx, = torch.autograd.grad(z, x, create_graph=True)
print(dz_dx)  # tensor(12.)  即 3*4=12

# 二阶导数
d2z_dx2, = torch.autograd.grad(dz_dx, x)
print(d2z_dx2)  # tensor(12.)  即 6*2=12
```

---

## 3. `torch.autograd.functional` 工具

PyTorch 还提供了 `jacobian` 和 `hessian` 等高级函数。

### Jacobian 矩阵

```python
from torch.autograd.functional import jacobian

def f(x, y):
    return torch.stack([x**2 + y, x * y**2])

# 输入点
x = torch.tensor(2.0)
y = torch.tensor(3.0)

J_x, J_y = jacobian(f, (x, y))
print(J_x)  # tensor([4., 9.])  -> [2x, y^2]
print(J_y)  # tensor([1., 12.]) -> [1, 2xy]
```

### Hessian 矩阵

```python
from torch.autograd.functional import hessian

def g(inputs):
    x, y = inputs[0], inputs[1]
    return x**2 + y**2

inputs = torch.tensor([2.0, 3.0])
H = hessian(g, inputs)
print(H)
# tensor([[2., 0.],
#         [0., 2.]])
```

---

## 常见陷阱

| 问题 | 原因 | 解决方法 |
|------|------|----------|
| `x.grad` 为 `None` | 忘记设 `requires_grad=True` | 创建张量时加上该参数 |
| 梯度值不对（越来越大） | 梯度累加 | 每次 `backward()` 前调用 `optimizer.zero_grad()` 或 `x.grad.zero_()` |
| 二次 `backward()` 报错 | 计算图已释放 | 第一次调用时设 `retain_graph=True` |
| `grad` 对非叶子节点为 `None` | 中间变量默认不保留梯度 | 调用 `tensor.retain_grad()` |

---

## 总结

| 方法 | 特点 | 适用场景 |
|------|------|----------|
| `tensor.backward()` | 就地计算，梯度存在 `.grad` | 常规训练循环 |
| `torch.autograd.grad()` | 函数式，返回梯度元组 | 高阶导数、自定义训练逻辑 |
| `jacobian()` / `hessian()` | 一次性计算完整矩阵 | 分析、科学计算 |
