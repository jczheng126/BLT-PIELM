import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import random
import copy

# 确保安装了 scikit-optimize：pip install scikit-optimize
from skopt import gp_minimize
from skopt.space import Integer


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


setup_seed(1234)


# ---------- 激活函数 ----------
class SinActivation(nn.Module):
    def forward(self, x):
        return torch.sin(x)


class CosActivation(nn.Module):
    def forward(self, x):
        return torch.cos(x)


# ---------- 数据生成（一维） ----------
class Data:
    """
    一维 PDE 的配置点生成：
      - 内部点：在 (-N, N) 上均匀随机采样
      - 边界点：左右端点各 N_b/2 个（重复点用于增加边界约束权重）
    """
    def __init__(self, domain, dtype=torch.float64):
        self.dtype = dtype
        self.xmin, self.xmax = domain

    def generate(self, N_f, N_b):
        x_res = self.xmin + (self.xmax - self.xmin) * torch.rand((N_f, 1), dtype=self.dtype)
        N_b_half = max(1, N_b // 2)
        x_bc_left = self.xmin * torch.ones((N_b_half, 1), dtype=self.dtype)
        x_bc_right = self.xmax * torch.ones((N_b_half, 1), dtype=self.dtype)
        X_bcs = torch.cat([x_bc_left, x_bc_right], dim=0)
        return x_res, X_bcs


# ---------- PIELM模型（一维） ----------
class PIELM(nn.Module):
    def __init__(self, mlp_layers, act='tanh', w_init='xavier_normal', b_init='normal'):
        super(PIELM, self).__init__()
        self.layers = mlp_layers
        self.activation = act
        self.weight_init = w_init
        self.bias_init = b_init
        self.model = nn.Sequential()
        self.net(self.layers)

    def init_weights(self, layer):
        init_methods = {
            'normal': lambda x: nn.init.normal_(x.weight, mean=0.0, std=0.1),
            'uniform': lambda x: nn.init.uniform_(x.weight, a=-1.5, b=1.5),
            'xavier_uniform': lambda x: nn.init.xavier_uniform_(x.weight),
            'xavier_normal': lambda x: nn.init.xavier_normal_(x.weight, gain=10),
            'kaiming_uniform': lambda x: nn.init.kaiming_uniform_(x.weight),
            'kaiming_normal': lambda x: nn.init.kaiming_normal_(x.weight),
            'orthogonal': lambda x: nn.init.orthogonal_(x.weight, gain=1)
        }
        init_methods[self.weight_init](layer)

    def get_activation(self):
        activations = {
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid(),
            'sin': SinActivation(),
            'cos': CosActivation()
        }
        return activations[self.activation]

    def net(self, layers):
        for i in range(len(layers) - 1):
            layer = nn.Linear(layers[i], layers[i + 1], bias=True)
            self.init_weights(layer)
            self.model.add_module(f'layer{i+1}', layer)
            self.model.add_module(f'activation{i+1}', self.get_activation())

    def get_last_hidden_layer(self, X):
        return self.model(X)

    def compute_gradients(self, X, h):
        """一维中心差分计算 u_xx"""
        x_l = X - h
        x_r = X + h
        H_l = self.get_last_hidden_layer(x_l)
        H_c = self.get_last_hidden_layer(X)
        H_r = self.get_last_hidden_layer(x_r)
        u_xx = (H_r - 2 * H_c + H_l) / (h ** 2)
        return u_xx


# ---------- 一维泊松方程 ----------
class PDE:
    """
    -u''(x) = f(x),  x in (-N, N)
    u(-N) = u(N) = 0
    """
    def __init__(self, N, dtype=torch.float64):
        self.N = N
        self.dtype = dtype

    def exact(self, X):
        x = X[:, 0:1]
        u = torch.sin(2 * torch.pi * x / self.N) + 0.3 * torch.sin(70 * torch.pi * x / self.N)
        return u

    def source(self, X):
        x = X[:, 0:1].requires_grad_(True)
        u = self.exact(x)
        u_x = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
        x.requires_grad_(False)
        return -u_xx


# ---------- 主程序 ----------
if __name__ == "__main__":
    # 固定参数
    N_f = 3000
    N_b = 2
    mlp_layers = [1, 2024]
    act = 'sin'
    w_init = 'uniform'
    b_init = 'normal'
    dtype = torch.float64
    h = 1e-3
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 贝叶斯优化参数（一维问题，单参数即可）
    N_start = 1
    N_max = 200
    n_initial_points = 10
    n_calls = 40

    # 缓存：键为 N
    cache = {}

    def objective(params):
        N = int(params[0])
        if N in cache:
            return float(cache[N][0])

        domain = (-N, N)
        print(f"\nEvaluating N = {N}, domain = {domain}")

        # 数据与 PDE 实例
        data = Data(domain, dtype)
        pde = PDE(N, dtype)

        # 配置点
        X_res, X_bcs = data.generate(N_f, N_b)
        X_res = X_res.to(device, dtype)
        X_bcs = X_bcs.to(device, dtype)

        # PIELM 模型
        model = PIELM(mlp_layers, act, w_init, b_init).to(device, dtype)

        # 系数矩阵：[-u_xx(x_res); H(x_bcs)]
        H_bcs = model.get_last_hidden_layer(X_bcs)
        u_xx = model.compute_gradients(X_res, h)
        coef_compute = torch.cat([-u_xx, H_bcs], dim=0)

        # 右端项：[f(x_res); g(x_bcs)]
        f_res = pde.source(X_res)
        f_bcs = pde.exact(X_bcs)
        f_compute = torch.cat([f_res, f_bcs], dim=0)

        # 最小二乘求解
        coef_solution = torch.linalg.lstsq(coef_compute, f_compute).solution

        # 边界残差（优化目标）
        u_pred_bc = H_bcs @ coef_solution
        res_boundary = u_pred_bc - f_bcs
        rmse_boundary = torch.sqrt(torch.mean(res_boundary ** 2)).item()

        # 内部物理残差（参考信息）
        u_xx_pred = u_xx @ coef_solution
        res_phys = -u_xx_pred - f_res
        rmse_phys = torch.sqrt(torch.mean(res_phys ** 2)).item()

        total_residual = rmse_boundary
        print(f"  Boundary RMSE = {rmse_boundary:.4e}, "
              f"Physics RMSE = {rmse_phys:.4e}")

        cache[N] = (float(total_residual),
                    copy.deepcopy(model.state_dict()),
                    coef_solution.clone(),
                    {'mlp_layers': mlp_layers, 'act': act,
                     'w_init': w_init, 'b_init': b_init})
        return float(total_residual)

    # 搜索空间（一维问题只有一个方向需要缩放）
    space = [Integer(N_start, N_max, name='N')]

    # 贝叶斯优化
    result = gp_minimize(
        objective,
        dimensions=space,
        n_calls=n_calls,
        n_initial_points=n_initial_points,
        acq_func='EI',
        random_state=114514,
        verbose=True,
    )

    # 最优结果
    best_N = int(result.x[0])
    best_residual = result.fun
    print(f"\n===== Best N = {best_N}, total residual = {best_residual:.4e} =====")

    best_residual, best_state_dict, best_coef, best_model_info = cache[best_N]

    # 重建最优模型
    best_model = PIELM(best_model_info['mlp_layers'],
                       best_model_info['act'],
                       best_model_info['w_init'],
                       best_model_info['b_init']).to(device, dtype)
    best_model.load_state_dict(best_state_dict)

    # 一维评估网格
    # 一维评估网格（注意：NumPy 用 np.float64，不能用 torch.float64）
    x_np = np.linspace(-best_N, best_N, 1001, dtype=np.float64)
    X_eval = torch.tensor(x_np.reshape(-1, 1), device=device, dtype=dtype)

    H_eval = best_model.get_last_hidden_layer(X_eval)
    u_pred = (H_eval @ best_coef).detach().cpu().numpy().flatten()

    pde_final = PDE(best_N, dtype)
    u_true = pde_final.exact(X_eval).detach().cpu().numpy().flatten()

    # 误差
    relative_l2_error = np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true)
    abs_max_error = np.max(np.abs(u_pred - u_true))
    print(f"Final relative L2 error: {relative_l2_error:.4e}")
    print(f"Final max absolute error: {abs_max_error:.4e}")

    # 绘图（横轴归一化到 [-1,1]）
    x_plot = x_np / best_N

    plt.rc('font', size=15)
    fig = plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(x_plot, u_true, 'b-', label='Exact')
    plt.plot(x_plot, u_pred, 'r--', label='Prediction')
    plt.legend(loc='upper right')
    plt.xlabel('$x$')
    plt.ylabel('$u$')
    # plt.title('Reference vs Prediction')


    # plt.subplot(1, 3, 2)
    # plt.plot(x_plot, u_pred, 'r-', label='Prediction')
    # plt.xlabel('$x$')
    # plt.ylabel('$u$')
    # plt.title('Prediction')
    # plt.legend()

    plt.subplot(1, 2, 2)
    plt.semilogy(x_plot, np.abs(u_true - u_pred) + 1e-16, 'k-')
    plt.xlabel('$x$')
    plt.ylabel('Absolute Error')
    # plt.title('Absolute Error')
    # plt.legend()

    plt.tight_layout()
    plt.show()

    # 优化过程
    plt.figure()
    plt.semilogy(result.func_vals, 'o-')
    plt.xlabel('Evaluation number')
    plt.ylabel('Total residual (RMSE)')
    plt.title('Bayesian optimization progress')
    plt.grid(True)
    plt.show()