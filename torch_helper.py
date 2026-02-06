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
    lr=1e-2,
    use_edm=False,
    edm_tolerance=1e-7,
    edm_method="approximate",
    use_scheduler=False,
    scheduler_type="plateau",
    scheduler_params=None,
):
    """
    使用SGD进行拟合，可选择使用EDM收敛判断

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
        学习率（固定模式）或初始学习率（使用调度器时），默认1e-4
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
    use_scheduler : bool, optional
        是否使用学习率调度器动态调整学习率，默认False
    scheduler_type : str, optional
        学习率调度器类型，可选值：
        - 'plateau': ReduceLROnPlateau，基于损失平台期降低学习率
        - 'exponential': ExponentialLR，指数衰减
        - 'cosine': CosineAnnealingLR，余弦退火
        - 'step': StepLR，固定步数衰减
        默认'plateau'
    scheduler_params : dict, optional
        调度器参数，不同调度器的参数：
        - plateau: {'factor': 0.5, 'patience': 50, 'threshold': 1e-4, 'min_lr': 1e-8}
        - exponential: {'gamma': 0.99}
        - cosine: {'T_max': 100, 'eta_min': 1e-8}
        - step: {'step_size': 100, 'gamma': 0.5}
        如果为None，使用默认参数

    Returns
    -------
    tuple
        包含以下元素的元组：
        - x : list, 迭代步数历史
        - y : list, 损失函数值历史
        - t : list, 时间历史
        - lr : list, 学习率历史
        - poisson : Loss, 损失函数对象

    Notes
    -----
    EDM (Estimated Distance to Minimum) 是iMinuit中用于判断拟合收敛的指标。
    - approximate方法：假设Hessian为对角矩阵，计算快速
    - exact方法：计算真实Hessian矩阵，更准确但计算成本高
    - hybrid方法：结合两种方法的优势
    """
    poisson = Loss(x, n_obs, b2b_sigma)
    optimizer = torch.optim.SGD(poisson.parameters(), lr=lr)

    # Setup learning rate scheduler if requested
    scheduler = None
    if use_scheduler:
        # Default parameters for different schedulers
        default_params = {
            "plateau": {
                "factor": 0.5,
                "patience": 50,
                "threshold": 1e-4,
                "min_lr": 1e-8,
                "mode": "min",
                "verbose": False,
            },
            "exponential": {"gamma": 0.99},
            "cosine": {"T_max": 100, "eta_min": 1e-8},
            "step": {"step_size": 100, "gamma": 0.5},
        }

        # Use provided params or defaults
        params = (
            scheduler_params
            if scheduler_params is not None
            else default_params.get(scheduler_type, {})
        )

        # Create the appropriate scheduler
        if scheduler_type == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **params)
        elif scheduler_type == "exponential":
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, **params)
        elif scheduler_type == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, **params)
        elif scheduler_type == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **params)
        else:
            raise ValueError(f"Unknown scheduler type: {scheduler_type}")

        logger.info(
            f"Using {scheduler_type} learning rate scheduler with params: {params}"
        )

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

    for i in range(n_iter):
        optimizer.zero_grad()
        loss = poisson()
        loss.backward()
        # 记录一次 backward 调用
        if hasattr(poisson, "backward_calls"):
            poisson.backward_calls += 1

        # EDM收敛检查（类似iMinuit的方式）
        current_edm = None
        if use_edm and i > 0:  # 从第1次迭代开始计算EDM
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

                # 检查是否收敛（每10次迭代检查一次）
                if i % 10 == 0:
                    converged, status = edm_checker.check_convergence(current_edm)

                    # 定期输出状态
                    if i % 100 == 0 or converged:
                        logger.info(
                            f"Iter {i}: Loss={loss.item():.6f}, "
                            f"EDM={current_edm:.6e} (method={edm_method}), {status}"
                        )

                    if converged:
                        logger.info(
                            f"✓ EDM收敛于第 {i} 次迭代 (method={edm_method}): {status}"
                        )
                        # 记录最后一次迭代的数据
                        x.append(i)
                        t.append(time.time() - t0)
                        y.append(loss.item())
                        lr.append(optimizer.param_groups[0]["lr"])
                        edm_values.append(current_edm)
                        break

        optimizer.step()

        # Update learning rate scheduler if enabled
        if scheduler is not None:
            if scheduler_type == "plateau":
                # ReduceLROnPlateau needs the loss value
                scheduler.step(loss.item())
            else:
                # Other schedulers just need to be stepped
                scheduler.step()

        x.append(i)
        t.append(time.time() - t0)
        y.append(loss.item())
        lr.append(optimizer.param_groups[0]["lr"])

        # 记录EDM值（如果计算了的话）
        if current_edm is not None:
            edm_values.append(current_edm)
        else:
            edm_values.append(None)  # 占位符，表示未计算EDM

        # 保留原有的简单收敛判断（作为备用）
        if not use_edm and len(y) >= 2 and np.abs(y[-1] - y[-2]) < 1e-7:
            break

    if use_edm and edm_history:
        logger.info(f"最终EDM: {edm_history[-1]:.6e} (method={edm_method})")

    # 统计信息输出
    try:
        logger.info(
            f"Chi2 evaluations (forward): {poisson.forward_calls}, "
            f"Backward calls: {poisson.backward_calls}, "
            f"autograd.grad calls: {poisson.autograd_grad_calls}"
        )
    except Exception:
        pass

    return x, y, t, lr, poisson, edm_values
