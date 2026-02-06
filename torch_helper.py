import time
from iminuit import Minuit
import numpy as np
import torch
from model import Loss
from loguru import logger
from edm_convergence import EDMConvergence


def compute_hessian(loss_fn):
    """
    计算损失函数的Hessian矩阵

    Parameters
    ----------
    loss_fn : callable
        损失函数对象，需要支持parameters()方法

    Returns
    -------
    torch.Tensor
        Hessian矩阵，形状为(n_params, n_params)

    Notes
    -----
    使用PyTorch的自动微分功能计算二阶导数矩阵。
    对于大型模型，此操作可能计算成本较高。
    """
    # 获取所有参数
    params = list(loss_fn.parameters())
    n_params = sum(p.numel() for p in params)

    # 重新计算损失和梯度以确保计算图正确
    loss = loss_fn()

    # 计算一阶导数
    first_grads = torch.autograd.grad(
        outputs=loss, inputs=params, create_graph=True, retain_graph=True
    )
    # 记录一次 autograd.grad 调用
    if hasattr(loss_fn, "autograd_grad_calls"):
        loss_fn.autograd_grad_calls += 1

    # 将一阶导数展平
    first_grad_flat = torch.cat([g.flatten() for g in first_grads])

    # 初始化Hessian矩阵
    hessian = torch.zeros(
        n_params, n_params, device=first_grad_flat.device, dtype=first_grad_flat.dtype
    )

    # 计算Hessian矩阵的每一行
    for i in range(n_params):
        # 对第i个梯度分量求二阶导数
        second_grads = torch.autograd.grad(
            outputs=first_grad_flat[i],
            inputs=params,
            retain_graph=True,
            allow_unused=True,
        )
        # 记录一次 autograd.grad 调用
        if hasattr(loss_fn, "autograd_grad_calls"):
            loss_fn.autograd_grad_calls += 1

        # 将二阶导数展平并存储到Hessian矩阵中
        start_idx = 0
        for param, second_grad in zip(params, second_grads):
            if second_grad is not None:
                param_size = param.numel()
                hessian[i, start_idx : start_idx + param_size] = second_grad.flatten()
                start_idx += param_size

    return hessian


def fit(
    x,
    n_obs,
    b2b_sigma,
    n_iter=100,
    lr=1.0,
    use_edm=False,
    edm_tolerance=1e-7,
    edm_method="approximate",
    lbfgs_max_iter=20,
    lbfgs_max_eval=None,
    lbfgs_tolerance_grad=1e-7,
    lbfgs_tolerance_change=1e-9,
    lbfgs_history_size=100,
    lbfgs_line_search_fn=None,
):
    """
    使用L-BFGS进行拟合，可选择使用EDM收敛判断

    Parameters
    ----------
    x : array-like
        输入数据
    n_obs : array-like
        观测数据
    b2b_sigma : float
        误差参数
    n_iter : int, optional
        最大迭代次数，默认100
    lr : float, optional
        学习率，默认1.0（L-BFGS通常使用较大的学习率）
    use_edm : bool, optional
        是否使用EDM收敛判断，默认False
    edm_tolerance : float, optional
        EDM收敛阈值，默认1e-4（与iMinuit相同）
    edm_method : str, optional
        EDM计算方法，可选值：
        - 'approximate': 使用近似方法（快速，适合大型模型）
        - 'exact': 使用精确Hessian方法（准确，但计算成本高）
        - 'hybrid': 结合两种方法
        默认'approximate'
    lbfgs_max_iter : int, optional
        每次迭代的最大函数评估次数，默认20
    lbfgs_max_eval : int, optional
        每次迭代的最大梯度评估次数，默认max_iter * 1.25
    lbfgs_tolerance_grad : float, optional
        梯度容差，默认1e-5（较宽松，避免过度迭代）
    lbfgs_tolerance_change : float, optional
        函数值/参数变化容差，默认1e-7（较宽松，避免过度迭代）
    lbfgs_history_size : int, optional
        存储的历史大小，默认100
    lbfgs_line_search_fn : str, optional
        线搜索函数，可选None或'strong_wolfe'，默认None

    Returns
    -------
    tuple
        包含以下元素的元组：
        - x : list, 迭代步数历史
        - y : list, 损失函数值历史
        - t : list, 时间历史
        - lr : list, 学习率历史（L-BFGS中为固定值）
        - poisson : Loss, 损失函数对象
        - edm_values : list, EDM值历史

    Notes
    -----
    L-BFGS (Limited-memory Broyden-Fletcher-Goldfarb-Shanno) 是一种拟牛顿优化算法，
    通常比SGD收敛更快，特别适合光滑的优化问题。
    
    EDM (Estimated Distance to Minimum) 是iMinuit中用于判断拟合收敛的指标。
    - approximate方法：假设Hessian为对角矩阵，计算快速
    - exact方法：计算真实Hessian矩阵，更准确但计算成本高
    - hybrid方法：结合两种方法的优势
    
    L-BFGS不支持学习率调度器，因为它是自适应的优化算法。
    """
    poisson = Loss(x, n_obs, b2b_sigma)
    
    # 设置L-BFGS优化器参数
    lbfgs_params = {
        'lr': lr,
        'max_iter': lbfgs_max_iter,
        'max_eval': lbfgs_max_eval if lbfgs_max_eval is not None else int(lbfgs_max_iter * 1.25),
        'tolerance_grad': lbfgs_tolerance_grad,
        'tolerance_change': lbfgs_tolerance_change,
        'history_size': lbfgs_history_size,
        'line_search_fn': lbfgs_line_search_fn,
    }
    
    optimizer = torch.optim.LBFGS(poisson.parameters(), **lbfgs_params)
    logger.info(f"使用L-BFGS优化器，参数: {lbfgs_params}")

    # L-BFGS不支持学习率调度器，因为它是自适应的

    x = []
    y = []
    t = []
    lr = []
    edm_values = []  # 记录每次迭代的EDM值

    # 初始化EDM收敛检查器
    if use_edm:
        edm_checker = EDMConvergence(
            tolerance=edm_tolerance, up=1.0
        )  # up=1.0 for chi-square
        edm_history = []

    t0 = time.time()
    
    # 用于跟踪上一次的损失值，用于L-BFGS收敛判断
    prev_loss = None
    
    # L-BFGS需要一个闭包函数来计算损失和梯度
    def closure():
        """L-BFGS优化器的闭包函数"""
        optimizer.zero_grad()
        loss = poisson()
        loss.backward()
        # 记录一次 backward 调用
        if hasattr(poisson, "backward_calls"):
            poisson.backward_calls += 1
        return loss

    for i in range(n_iter):
        # L-BFGS的step()方法需要一个闭包函数
        # 注意：step()可能会多次调用closure()进行线搜索
        loss = optimizer.step(closure)
        
        # 获取当前的损失值
        with torch.no_grad():
            current_loss = poisson().item()
        
        # 检查L-BFGS的内置收敛条件
        # L-BFGS会在内部检查梯度容差和函数值变化容差
        # 如果step()返回的loss没有变化或变化很小，可能已经收敛
        if prev_loss is not None:
            loss_change = abs(current_loss - prev_loss)
            if loss_change < lbfgs_tolerance_change:
                logger.info(
                    f"L-BFGS收敛于第 {i} 次迭代: "
                    f"损失变化 {loss_change:.2e} < {lbfgs_tolerance_change:.2e}"
                )
                # 记录最后一次迭代的数据
                x.append(i)
                t.append(time.time() - t0)
                y.append(current_loss)
                lr.append(optimizer.param_groups[0]["lr"])
                edm_values.append(None)
                break
        
        prev_loss = current_loss
        
        # EDM收敛检查（类似iMinuit的方式）
        current_edm = None
        if use_edm and i > 0:  # 从第1次迭代开始计算EDM
            # 需要重新计算梯度用于EDM计算
            optimizer.zero_grad()
            loss_for_edm = poisson()
            loss_for_edm.backward()
            
            # 收集所有参数的梯度
            gradients = []
            params = []
            for p in poisson.parameters():
                if p.grad is not None:
                    gradients.append(p.grad.data.flatten())
                    params.append(p.data.flatten())

            if gradients:
                gradient_vector = torch.cat(gradients)
                param_vector = torch.cat(params)
                current_lr = optimizer.param_groups[0]["lr"]

                # 根据选择的方法计算EDM
                if edm_method == "approximate":
                    # 使用近似方法计算EDM
                    edm_primary = edm_checker.compute_edm_approximate(
                        gradient_vector, param_vector, current_lr
                    )

                elif edm_method == "exact":
                    # 使用精确Hessian方法计算EDM
                    try:
                        hessian = compute_hessian(poisson)
                        edm_primary = edm_checker.compute_edm(
                            gradient_vector, hessian=hessian
                        )
                    except Exception as e:
                        logger.warning(f"精确EDM计算失败，回退到近似方法: {e}")
                        edm_primary = edm_checker.compute_edm_approximate(
                            gradient_vector, param_vector, current_lr
                        )

                elif edm_method == "hybrid":
                    # 混合方法：结合近似和精确方法
                    edm_approx = edm_checker.compute_edm_approximate(
                        gradient_vector, param_vector, current_lr
                    )

                    try:
                        hessian = compute_hessian(poisson)
                        edm_exact = edm_checker.compute_edm(
                            gradient_vector, hessian=hessian
                        )
                        # 给精确方法更高权重
                        edm_primary = 0.7 * edm_exact + 0.3 * edm_approx
                    except Exception as e:
                        logger.warning(f"精确EDM计算失败，使用近似方法: {e}")
                        edm_primary = edm_approx

                else:
                    raise ValueError(
                        f"不支持的EDM方法: {edm_method}. "
                        f"支持的方法: 'approximate', 'exact', 'hybrid'"
                    )

                # 使用损失历史来改进EDM估计（所有方法都适用）
                if len(y) >= 3:
                    edm_from_loss = edm_checker.compute_edm_from_loss_history(y[-3:])
                    # 综合主要方法和损失历史方法
                    current_edm = 0.8 * edm_primary + 0.2 * edm_from_loss
                else:
                    current_edm = edm_primary

                edm_history.append(current_edm)

                # 检查是否收敛（每次迭代都检查，因为L-BFGS迭代次数通常较少）
                converged, status = edm_checker.check_convergence(current_edm)

                # 定期输出状态（每5次迭代或收敛时）
                if i % 5 == 0 or converged:
                    logger.info(
                        f"Iter {i}: Loss={current_loss:.6f}, "
                        f"EDM={current_edm:.6e} (method={edm_method}), {status}"
                    )

                if converged:
                    logger.info(
                        f"✓ EDM收敛于第 {i} 次迭代 (method={edm_method}): {status}"
                    )
                    # 记录最后一次迭代的数据
                    x.append(i)
                    t.append(time.time() - t0)
                    y.append(current_loss)
                    lr.append(optimizer.param_groups[0]["lr"])
                    edm_values.append(current_edm)
                    break

        x.append(i)
        t.append(time.time() - t0)
        y.append(current_loss)
        lr.append(optimizer.param_groups[0]["lr"])

        # 记录EDM值（如果计算了的话）
        if current_edm is not None:
            edm_values.append(current_edm)
        else:
            edm_values.append(None)  # 占位符，表示未计算EDM

        # 保留原有的简单收敛判断（作为备用）
        # 对于L-BFGS，使用更严格的容差
        if not use_edm and len(y) >= 2:
            loss_change = np.abs(y[-1] - y[-2])
            if loss_change < max(lbfgs_tolerance_change, 1e-9):
                logger.info(
                    f"简单收敛判断: 损失变化 {loss_change:.2e} < {max(lbfgs_tolerance_change, 1e-9):.2e}"
                )
                break

    if use_edm and edm_history:
        logger.info(f"最终EDM: {edm_history[-1]:.6e} (method={edm_method})")

    # 统计信息输出
    try:
        logger.info(
            f"外迭代次数: {len(x)}, "
            f"Chi2 evaluations (forward): {poisson.forward_calls}, "
            f"Backward calls: {poisson.backward_calls}, "
            f"autograd.grad calls: {poisson.autograd_grad_calls}"
        )
        logger.info(
            f"注意: L-BFGS每次外迭代可能进行多次函数评估（由max_iter={lbfgs_max_iter}控制）"
        )
    except Exception:
        pass

    return x, y, t, lr, poisson, edm_values
