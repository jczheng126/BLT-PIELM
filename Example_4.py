import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time
import random
import copy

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


# ---------- 数据生成（一维空间 + 时间） ----------
class Data:
    def __init__(self, domain, T_max, dtype=torch.float32):
        self.dtype = dtype
        self.xmin, self.xmax = torch.tensor(domain)
        self.tmin, self.tmax = 0.0, float(T_max)

    def generate(self, N_f, N_b):
        # 内部配点 (x, t)
        x_res = self.xmin + (self.xmax - self.xmin) * torch.rand((N_f, 1), dtype=self.dtype)
        t_res = self.tmin + (self.tmax - self.tmin) * torch.rand((N_f, 1), dtype=self.dtype)
        X_res = torch.cat([x_res, t_res], dim=1)

        # 边界点：x=xmin 和 x=xmax，时间随机
        t_bc = self.tmin + (self.tmax - self.tmin) * torch.rand((N_b, 1), dtype=self.dtype)
        x_left = self.xmin * torch.ones_like(t_bc)
        x_right = self.xmax * torch.ones_like(t_bc)
        X_bc_l = torch.cat([x_left, t_bc], dim=1)
        X_bc_r = torch.cat([x_right, t_bc], dim=1)
        X_bcs = torch.cat([X_bc_l, X_bc_r], dim=0)

        # 初始条件 t = tmin
        x_ic = self.xmin + (self.xmax - self.xmin) * torch.rand((N_b, 1), dtype=self.dtype)
        t_ic = self.tmin * torch.ones_like(x_ic)
        X_ic = torch.cat([x_ic, t_ic], dim=1)

        return X_res, X_bcs, X_ic


# ---------- PIELM 模型 ----------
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
        """X = (x, t)，用中心差分计算 u_t 与 u_xx"""
        x_l = torch.cat([X[:, 0:1] - h, X[:, 1:2]], dim=1)
        x_r = torch.cat([X[:, 0:1] + h, X[:, 1:2]], dim=1)
        t_l = torch.cat([X[:, 0:1], X[:, 1:2] - h], dim=1)
        t_r = torch.cat([X[:, 0:1], X[:, 1:2] + h], dim=1)

        H0 = self.get_last_hidden_layer(X)
        u_xx = (self.get_last_hidden_layer(x_r) - 2 * H0
                + self.get_last_hidden_layer(x_l)) / (h ** 2)
        u_t = (self.get_last_hidden_layer(t_r) - self.get_last_hidden_layer(t_l)) / (2 * h)
        return u_t, u_xx


# ---------- PDE: 一维热方程 ----------
class PDE:
    def __init__(self, domain, T_max, Nx, K, alpha, dtype=torch.float64):
        self.domain = domain
        self.T_max = float(T_max)
        self.Nx = Nx
        self.K = K
        self.alpha = alpha
        self.dtype = dtype

    def exact(self, X):
        # X = (x, t)
        x = X[:, 0:1]
        t = X[:, 1:2]
        a = self.K * torch.pi / self.Nx
        lam = 1.0 / self.T_max
        return torch.sin(a * x) * torch.exp(-lam * t)

    def source(self, X):
        # f = u_t - α u_xx
        x = X[:, 0:1].requires_grad_(True)
        t = X[:, 1:2].requires_grad_(True)
        X_xt = torch.cat([x, t], dim=1)
        u = self.exact(X_xt)
        u_t = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
        u_x = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
        x.requires_grad_(False)
        t.requires_grad_(False)
        return u_t - self.alpha * u_xx


# ---------- 主程序 ----------
if __name__ == "__main__":
    # 固定参数
    K = 100
    alpha = 0.1
    N_f = 4000
    N_b = 800          # 每条边界与初始条件的采样数
    mlp_layers = [2, 1500]
    act = 'sin'
    w_init = 'uniform'
    b_init = 'normal'
    dtype = torch.float64
    h = 1e-3
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 贝叶斯优化
    N_start = 1
    N_max = 400
    n_initial_points = 20
    n_calls = 30

    cache = {}

    def objective(params):
        Nx = int(params[0])
        Ny = int(params[1])
        key = (Nx, Ny)

        if key in cache:
            ret = cache[key][0]
            if isinstance(ret, torch.Tensor):
                ret = ret.item()
            return float(ret)

        # 一维空间 domain = (0, Nx)，时间上界 T_max = Ny
        domain = (0, Nx)
        T_max = Ny
        print(f"\nEvaluating Nx = {Nx} (space length), Ny = {Ny} (T_max), "
              f"domain = {domain}, T = [0, {T_max}]")

        data = Data(domain, T_max, dtype)
        pde = PDE(domain, T_max, Nx, K, alpha, dtype)

        X_res, X_bcs, X_ic = data.generate(N_f, N_b)
        X_res = X_res.to(device, dtype)
        X_bcs = X_bcs.to(device, dtype)
        X_ic = X_ic.to(device, dtype)

        model = PIELM(mlp_layers, act, w_init, b_init).to(device, dtype)

        # 算子残差：u_t - α u_xx
        u_t, u_xx = model.compute_gradients(X_res, h)
        op_res = u_t - alpha * u_xx
        H_bcs = model.get_last_hidden_layer(X_bcs)
        H_ic = model.get_last_hidden_layer(X_ic)
        coef_compute = torch.cat([op_res, H_bcs, H_ic], dim=0)

        f_res = pde.source(X_res)
        f_bcs = pde.exact(X_bcs)
        f_ic = pde.exact(X_ic)
        f_compute = torch.cat([f_res, f_bcs, f_ic], dim=0)

        coef_solution = torch.linalg.lstsq(coef_compute, f_compute).solution

        u_pred_bc = H_bcs @ coef_solution
        rmse_bc = torch.sqrt(torch.mean((u_pred_bc - f_bcs) ** 2)).item()
        u_pred_ic = H_ic @ coef_solution
        rmse_ic = torch.sqrt(torch.mean((u_pred_ic - f_ic) ** 2)).item()

        total_residual = rmse_bc + rmse_ic
        print(f"  BC residual = {rmse_bc:.4e}, IC residual = {rmse_ic:.4e}, "
              f"total = {total_residual:.4e}")

        cache[key] = (float(total_residual),
                      copy.deepcopy(model.state_dict()),
                      coef_solution.clone(),
                      {'mlp_layers': mlp_layers, 'act': act,
                       'w_init': w_init, 'b_init': b_init,
                       'K': K, 'alpha': alpha, 'T_max': T_max})
        return float(total_residual)

    space = [
        Integer(N_start, N_max, name='Nx'),   # 空间长度
        Integer(N_start, N_max, name='Ny'),   # 时间上界 T_max
    ]

    result = gp_minimize(
        objective, dimensions=space,
        n_calls=n_calls, n_initial_points=n_initial_points,
        acq_func='EI', random_state=114514, verbose=True,
    )

    best_Nx = int(result.x[0])
    best_Ny = int(result.x[1])
    print(f"\n===== Best Nx (space) = {best_Nx}, Best Ny (T_max) = {best_Ny}, "
          f"total residual = {result.fun:.4e} =====")

    best_residual, best_state_dict, best_coef, best_info = cache[(best_Nx, best_Ny)]
    best_model = PIELM(best_info['mlp_layers'], best_info['act'],
                       best_info['w_init'], best_info['b_init']).to(device, dtype)
    best_model.load_state_dict(best_state_dict)

    best_domain = (0, best_Nx)
    best_T = float(best_Ny)

    # 网格：x ∈ [0, Nx]，t ∈ [0, T_max]
    x_np = np.linspace(0, best_domain[1], 201)
    t_np = np.linspace(0, best_T, 201)
    xx, tt = np.meshgrid(x_np, t_np)
    x_eval = np.stack([xx.ravel(), tt.ravel()], axis=1)
    x_test = x_eval
    X_eval = torch.tensor(x_eval, device=device, dtype=dtype)

    H_eval = best_model.get_last_hidden_layer(X_eval)
    u_pred = (H_eval @ best_coef).detach().cpu().numpy()

    pde_final = PDE(best_domain, best_T, best_Nx, K, alpha, dtype)
    u_true = pde_final.exact(X_eval).detach().cpu().numpy()

    rel_l2 = np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true)
    abs_mean = np.mean(np.abs(u_true - u_pred))
    print(f"Final relative L2 error: {rel_l2:.4e}")
    print(f"Final absolute mean error: {abs_mean:.4e}")

    u_true = u_true.reshape(xx.shape)
    u_pred = u_pred.reshape(xx.shape)

    fig = plt.subplots(figsize=(12, 5))
    # plt.subplot(1, 3, 1)
    # plt.xticks(np.arange(0, 201, 50), np.arange(0, 1 + 0.01, 0.25))
    # plt.xlabel('$x$', fontsize=15)
    # plt.yticks(np.arange(0, 201, 50), np.arange(0, 1 + 0.01, 0.25)[::-1])
    # plt.ylabel('$t$', fontsize=15)
    # plt.imshow(u_true, cmap='viridis')
    # plt.colorbar()

    plt.subplot(1, 2, 1)
    plt.xticks(np.arange(0, 201, 50), np.arange(0, 1 + 0.01, 0.25))
    plt.xlabel('$x$', fontsize=15)
    plt.yticks(np.arange(0, 201, 50), np.arange(0, 1 + 0.01, 0.25)[::-1])
    plt.ylabel('$t$', fontsize=15)
    plt.imshow(u_pred, cmap='viridis')
    plt.colorbar()

    plt.subplot(1, 2, 2)
    plt.xticks(np.arange(0, 201, 50), np.arange(0, 1 + 0.01, 0.25))
    plt.xlabel('$x$', fontsize=15)
    plt.yticks(np.arange(0, 201, 50), np.arange(0, 1 + 0.01, 0.25)[::-1])
    plt.ylabel('$t$', fontsize=15)
    plt.imshow(np.abs(u_true - u_pred), cmap='viridis')
    plt.colorbar()
    plt.tight_layout()
    plt.show()

    # plt.figure()
    # plt.semilogy(result.func_vals, 'o-')
    # plt.xlabel('Evaluation number')
    # plt.ylabel('Total residual (BC + IC RMSE)')
    # plt.title('Bayesian optimization progress')
    # plt.grid(True)
    # plt.show()