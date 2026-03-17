# SGD 分支 vs L-BFGS 分支：代码对比

本文档对比项目中 `SGD` 和 `lbfgs` 两个分支的代码差异，重点分析两种优化策略在实现上的区别。

两个分支共享同一套模型定义（`model.py`）和数据生成器（`data.py`），**核心差异集中在 `torch_helper.py` 的 `fit()` 函数**。

---

## 1. 优化器创建

### SGD 分支

```python
optimizer = torch.optim.SGD(poisson.parameters(), lr=lr)  # 默认 lr=1e-2
```

仅需一个超参数：学习率 `lr`。

### L-BFGS 分支

```python
lbfgs_params = {
    'lr': lr,                              # 默认 1.0（远大于 SGD）
    'max_iter': lbfgs_max_iter,            # 每次 step() 内的最大迭代数，默认 20
    'max_eval': lbfgs_max_eval,            # 最大函数评估次数，默认 max_iter * 1.25
    'tolerance_grad': lbfgs_tolerance_grad,  # 梯度容差，默认 1e-7
    'tolerance_change': lbfgs_tolerance_change,  # 函数值变化容差，默认 1e-9
    'history_size': lbfgs_history_size,    # 存储的历史步数 m，默认 100
    'line_search_fn': lbfgs_line_search_fn,  # 线搜索方法，可选 'strong_wolfe'
}
optimizer = torch.optim.LBFGS(poisson.parameters(), **lbfgs_params)
```

L-BFGS 需要配置更多参数，但这些参数通常使用默认值即可，**不需要像 SGD 那样仔细调学习率**。

**数学解释**：
- SGD 的学习率直接决定每步更新量：$\theta_{t+1} = \theta_t - \eta \nabla f$，$\eta$ 过大会发散，过小会收敛慢
- L-BFGS 的 `lr` 只是线搜索的初始步长，实际步长由 Wolfe 条件自动确定，因此对 `lr` 不敏感

---

## 2. 训练循环结构

这是两个分支**最核心的区别**。

### SGD 分支：前向 → 反向 → 更新

```python
for i in range(n_iter):
    optimizer.zero_grad()
    loss = poisson()          # 前向传播
    loss.backward()           # 反向传播
    # ... EDM 检查 ...
    optimizer.step()          # 参数更新：θ = θ - lr * grad
```

每次迭代恰好调用 **1 次** `forward()` 和 **1 次** `backward()`。

### L-BFGS 分支：闭包（closure）模式

```python
def closure():
    """L-BFGS 优化器的闭包函数"""
    optimizer.zero_grad()
    loss = poisson()
    loss.backward()
    return loss

for i in range(n_iter):
    loss = optimizer.step(closure)  # step() 内部会多次调用 closure
    with torch.no_grad():
        current_loss = poisson().item()  # 额外评估当前损失
```

**关键差异**：`optimizer.step(closure)` 内部会在**线搜索过程中多次调用 `closure()`**，即每次外迭代可能执行多次 `forward()` + `backward()`。

**数学解释**：
- SGD 的更新方向固定为负梯度，步长固定为 $\eta$，所以只需算一次梯度
- L-BFGS 在确定搜索方向 $d_t = -B_t \nabla f$ 后，需要沿该方向做**线搜索**来确定最优步长 $\alpha_t$，每次试探都需要重新计算函数值和梯度

---

## 3. 学习率策略

### SGD 分支：支持 4 种学习率调度器

```python
if use_scheduler:
    if scheduler_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, ...)
    elif scheduler_type == "exponential":
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, ...)
    elif scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, ...)
    elif scheduler_type == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, ...)
```

SGD 的收敛速度严重依赖学习率的选择。调度器通过动态调整 `lr` 来平衡"前期快速下降"和"后期精细收敛"：

| 调度器 | 策略 | 数学表达 |
|---|---|---|
| plateau | loss 停滞时降低 lr | $\eta \leftarrow \eta \times \text{factor}$（当 loss 不再下降） |
| exponential | 每步指数衰减 | $\eta_t = \eta_0 \times \gamma^t$ |
| cosine | 余弦退火 | $\eta_t = \eta_{\min} + \frac{1}{2}(\eta_0 - \eta_{\min})(1 + \cos\frac{t\pi}{T})$ |
| step | 固定步数衰减 | 每 $S$ 步：$\eta \leftarrow \eta \times \gamma$ |

### L-BFGS 分支：无需调度器

```python
# L-BFGS不支持学习率调度器，因为它是自适应的
```

L-BFGS **自动通过曲率信息调整有效步长**，不需要外部调度器。隐式的 Hessian 逆近似 $B_t$ 在每步更新中自然适应了损失函数的局部曲率。

---

## 4. 收敛判断

### SGD 分支

```python
# EDM 检查频率：每 10 次迭代
if i % 10 == 0:
    converged, status = edm_checker.check_convergence(current_edm)
    if i % 100 == 0 or converged:
        logger.info(...)

# 备用简单判断
if not use_edm and len(y) >= 2 and np.abs(y[-1] - y[-2]) < 1e-7:
    break
```

SGD 收敛慢，所以每 10 步才检查一次 EDM，每 100 步输出一次日志。

### L-BFGS 分支

```python
# 1. 损失变化检查（L-BFGS 特有）
if prev_loss is not None:
    loss_change = abs(current_loss - prev_loss)
    if loss_change < lbfgs_tolerance_change:
        logger.info(f"L-BFGS收敛于第 {i} 次迭代: 损失变化 {loss_change:.2e}")
        break

# 2. EDM 检查频率：每次迭代都检查
converged, status = edm_checker.check_convergence(current_edm)
if i % 5 == 0 or converged:
    logger.info(...)

# 3. 备用简单判断（更严格的容差）
if loss_change < max(lbfgs_tolerance_change, 1e-9):
    break
```

L-BFGS 收敛快（通常几十次外迭代），所以**每次迭代都检查**收敛条件，并且增加了 loss 变化量的额外判断。

---

## 5. 函数调用计数

L-BFGS 分支增加了对"外迭代次数"与"实际函数评估次数"的区分：

```python
# L-BFGS 分支的日志
logger.info(
    f"外迭代次数: {len(x)}, "
    f"Chi2 evaluations (forward): {poisson.forward_calls}, "
    f"Backward calls: {poisson.backward_calls}"
)
logger.info(
    f"注意: L-BFGS每次外迭代可能进行多次函数评估（由max_iter={lbfgs_max_iter}控制）"
)
```

典型情况：
- SGD：100 次迭代 = 100 次 forward + 100 次 backward
- L-BFGS：10 次外迭代 ≈ 50~200 次 forward + 50~200 次 backward（取决于线搜索）

---

## 6. 其他文件差异

| 差异项 | SGD 分支 | L-BFGS 分支 |
|---|---|---|
| `test_edm_convergence.py` | `seed=0`（Asimov 数据），`lr=1e-2`，`edm_tolerance=1e-8` | `seed=1`（伪实验数据），`lr=1.0`，`lbfgs_line_search_fn='strong_wolfe'` |
| `docs/` 目录 | 包含 6 个文档（autograd_tutorial, hessian_computation, migrad_vs_sgd 等） | 这些文档被移除 |
| `README.md` | 详细描述 SGD + 调度器 + EDM 的使用方法 | 重写为"加速拟合策略对比"的框架描述 |
| `many_param.ipynb` | SGD 拟合示例 | L-BFGS 拟合示例 |

---

## 7. 总结对比表

| 维度 | SGD 分支 | L-BFGS 分支 |
|---|---|---|
| **优化器** | `torch.optim.SGD` | `torch.optim.LBFGS` |
| **默认学习率** | `1e-2` | `1.0` |
| **学习率调度** | 4 种调度器可选 | 不需要（自适应） |
| **训练循环** | `backward()` → `step()` | `step(closure)`（闭包模式） |
| **每步 forward/backward** | 恰好 1 次 | 多次（线搜索） |
| **收敛速度** | 慢（需上千次迭代） | 快（通常几十次外迭代） |
| **EDM 检查频率** | 每 10 步 | 每步 |
| **超参数敏感度** | 高（lr 选择关键） | 低（默认值通常足够） |
| **代码复杂度** | 较高（调度器逻辑） | 较低（但需理解 closure） |
| **适用场景** | 大批量数据、在线学习 | 中小规模精确优化（如本项目的谱拟合） |
