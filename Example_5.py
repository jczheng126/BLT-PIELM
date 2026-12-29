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


class SinActivation(nn.Module):
    def forward(self, x):
        return torch.sin(x)


class CosActivation(nn.Module):
    def forward(self, x):
        return torch.cos(x)


class Data:
    """为瞬态热方程生成数据： (x, y, t) ∈ [xmin,xmax]×[ymin,ymax]×[0,T]"""

    def __init__(self, domain, T_max, dtype=torch.float32):
        self.dtype = dtype
        self.xmin, self.xmax, self.ymin, self.ymax = torch.tensor(domain)
        self.tmin, self.tmax = 0.0, T_max

    def generate(self, N_f, N_b, N_ic=None):
        if N_ic is None:
            N_ic = N_b

        # 内部点
        x_res = self.xmin + (self.xmax - self.xmin) * torch.rand((N_f, 1), dtype=self.dtype)
        y_res = self.ymin + (self.ymax - self.ymin) * torch.rand((N_f, 1), dtype=self.dtype)
        t_res = self.tmin + (self.tmax - self.tmin) * torch.rand((N_f, 1), dtype=self.dtype)
        X_res = torch.cat([x_res, y_res, t_res], dim=1)

        # 边界点（4 条边，随机时间）
        x_bc = self.xmin + (self.xmax - self.xmin) * torch.rand((N_b, 1), dtype=self.dtype)
        y_bc = self.ymin + (self.ymax - self.ymin) * torch.rand((N_b, 1), dtype=self.dtype)
        t_bc = self.tmin + (self.tmax - self.tmin) * torch.rand((N_b, 1), dtype=self.dtype)
        x_min = self.xmin * torch.ones_like(y_bc)
        x_max = self.xmax * torch.ones_like(y_bc)
        y_min = self.ymin * torch.ones_like(x_bc)
        y_max = self.ymax * torch.ones_like(x_bc)

        X_bc1 = torch.cat([x_bc, y_min, t_bc], dim=1)
        X_bc2 = torch.cat([x_bc, y_max, t_bc], dim=1)
        X_bc3 = torch.cat([x_min, y_bc, t_bc], dim=1)
        X_bc4 = torch.cat([x_max, y_bc, t_bc], dim=1)
        X_bcs = torch.cat([X_bc1, X_bc2, X_bc3, X_bc4], dim=0)

        # 初始条件（t=0）
        x_ic = self.xmin + (self.xmax - self.xmin) * torch.rand((N_ic, 1), dtype=self.dtype)
        y_ic = self.ymin + (self.ymax - self.ymin) * torch.rand((N_ic, 1), dtype=self.dtype)
        t_ic = self.tmin * torch.ones_like(x_ic)
        X_ic = torch.cat([x_ic, y_ic, t_ic], dim=1)

        return X_res, X_bcs, X_ic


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
            self.model.add_module(f'layer{i + 1}', layer)
            self.model.add_module(f'activation{i + 1}', self.get_activation())

    def get_last_hidden_layer(self, X):
        return self.model(X)

    def compute_gradients(self, X, h):
        # X: (x, y, t)
        x_l = torch.cat([X[:, 0:1] - h, X[:, 1:3]], dim=1)
        x_r = torch.cat([X[:, 0:1] + h, X[:, 1:3]], dim=1)
        y_l = torch.cat([X[:, 0:1], X[:, 1:2] - h, X[:, 2:3]], dim=1)
        y_r = torch.cat([X[:, 0:1], X[:, 1:2] + h, X[:, 2:3]], dim=1)
        t_l = torch.cat([X[:, 0:2], X[:, 2:3] - h], dim=1)
        t_r = torch.cat([X[:, 0:2], X[:, 2:3] + h], dim=1)

        H_0 = self.get_last_hidden_layer(X)
        u_t = (self.get_last_hidden_layer(t_r) - self.get_last_hidden_layer(t_l)) / (2 * h)
        u_xx = (self.get_last_hidden_layer(x_r) - 2 * H_0 + self.get_last_hidden_layer(x_l)) / (h ** 2)
        u_yy = (self.get_last_hidden_layer(y_r) - 2 * H_0 + self.get_last_hidden_layer(y_l)) / (h ** 2)
        return u_t, u_xx, u_yy


class PDE:
    def __init__(self, domain, T_max, Nx, Ny, K, alpha, dtype=torch.float64):
        self.domain = domain
        self.T_max = T_max
        self.Nx = Nx
        self.Ny = Ny
        self.K = K
        self.alpha = alpha
        self.dtype = dtype

    def exact(self, X):
        # X: (x, y, t)
        x = X[:, 0:1]
        y = X[:, 1:2]
        t = X[:, 2:3]
        a = 14 * self.K * torch.pi / self.Nx
        b = 2 * self.K * torch.pi / self.Ny
        c = 8 * torch.pi / self.Ny
        lam = self.alpha * (a ** 2)
        return torch.sin(a * x) * torch.cos(b * y) * torch.exp(-lam * t)

    def source(self, X):
        # f = u_t - alpha*(u_xx + u_yy)
        x = X[:, 0:1].requires_grad_(True)
        y = X[:, 1:2].requires_grad_(True)
        t = X[:, 2:3].requires_grad_(True)
        X_xyz = torch.cat([x, y, t], dim=1)
        u = self.exact(X_xyz)
        u_t = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
        u_x = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        u_y = torch.autograd.grad(u.sum(), y, create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
        u_yy = torch.autograd.grad(u_y.sum(), y, create_graph=True)[0]
        x.requires_grad_(False)
        y.requires_grad_(False)
        t.requires_grad_(False)
        return u_t - self.alpha * (u_xx + u_yy)


if __name__ == "__main__":
    K = 1
    alpha = 0.01  # 热扩散系数
    T_max = 1.0  # 时间范围 [0, T_max]
    N_f = 4000
    N_b = 1000
    N_ic = 1000
    mlp_layers = [3, 3024]  # 输入为 (x, y, t)
    act = 'sin'
    w_init = 'uniform'
    b_init = 'normal'
    dtype = torch.float64
    h = 1e-3
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    N_start = 1
    N_max = 60
    n_initial_points = 10
    n_calls = 10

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

        domain = (0, Nx, 0, Ny)
        print(f"\nEvaluating Nx = {Nx}, Ny = {Ny}, domain = {domain}")

        data = Data(domain, T_max, dtype)
        pde = PDE(domain, T_max, Nx, Ny, K, alpha, dtype)

        X_res, X_bcs, X_ic = data.generate(N_f, N_b, N_ic)
        X_res = X_res.to(device, dtype)
        X_bcs = X_bcs.to(device, dtype)
        X_ic = X_ic.to(device, dtype)

        model = PIELM(mlp_layers, act, w_init, b_init).to(device, dtype)

        # 算子：LHS = u_t - alpha*(u_xx + u_yy)
        u_t, u_xx, u_yy = model.compute_gradients(X_res, h)
        operator_res = u_t - alpha * (u_xx + u_yy)
        H_bcs = model.get_last_hidden_layer(X_bcs)
        H_ic = model.get_last_hidden_layer(X_ic)
        coef_compute = torch.cat([operator_res, H_bcs, H_ic], dim=0)

        # RHS
        f_res = pde.source(X_res)
        f_bcs = pde.exact(X_bcs)
        f_ic = pde.exact(X_ic)
        f_compute = torch.cat([f_res, f_bcs, f_ic], dim=0)

        coef_solution = torch.linalg.lstsq(coef_compute, f_compute).solution

        # 计算边界和初始残差
        u_pred_bc = H_bcs @ coef_solution
        res_boundary = u_pred_bc - f_bcs
        rmse_boundary = torch.sqrt(torch.mean(res_boundary ** 2)).item()

        u_pred_ic = H_ic @ coef_solution
        res_ic = u_pred_ic - f_ic
        rmse_ic = torch.sqrt(torch.mean(res_ic ** 2)).item()

        total_residual = rmse_boundary + rmse_ic
        print(f"  Boundary residual = {rmse_boundary:.4e}, IC residual = {rmse_ic:.4e}, total = {total_residual:.4e}")

        cache[key] = (float(total_residual),
                      copy.deepcopy(model.state_dict()),
                      coef_solution.clone(),
                      {'mlp_layers': mlp_layers, 'act': act,
                       'w_init': w_init, 'b_init': b_init,
                       'T_max': T_max, 'alpha': alpha})
        return float(total_residual)


    space = [
        Integer(N_start, N_max, name='Nx'),
        Integer(N_start, N_max, name='Ny'),
    ]

    result = gp_minimize(
        objective,
        dimensions=space,
        n_calls=n_calls,
        n_initial_points=n_initial_points,
        acq_func='EI',
        random_state=114514,
        verbose=True,
    )

    best_Nx = int(result.x[0])
    best_Ny = int(result.x[1])
    best_residual = result.fun
    print(f"\n===== Best Nx = {best_Nx}, Best Ny = {best_Ny}, total residual = {best_residual:.4e} =====")

    best_residual, best_state_dict, best_coef, best_model_info = cache[(best_Nx, best_Ny)]

    best_model = PIELM(best_model_info['mlp_layers'],
                       best_model_info['act'],
                       best_model_info['w_init'],
                       best_model_info['b_init']).to(device, dtype)
    best_model.load_state_dict(best_state_dict)

    best_domain = (0, best_Nx, 0, best_Ny)

    # 画图选中间时间 t = T_max / 2
    t_plot = 0.5
    t_plot0 = 0
    t_plot1 = 1
    xmin, xmax, ymin, ymax = best_domain
    x_np = np.linspace(xmin, xmax, 101)
    y_np = np.linspace(ymin, ymax, 101)
    xx, yy = np.meshgrid(x_np, y_np)
    t_arr = np.full_like(xx, t_plot)
    t_arr0 = np.full_like(xx, t_plot0)
    t_arr1 = np.full_like(xx, t_plot1)

    x_eval = np.stack([xx.ravel(), yy.ravel(), t_arr.ravel()], axis=1)
    X_eval = torch.tensor(x_eval, device=device, dtype=dtype)

    x_eval0 = np.stack([xx.ravel(), yy.ravel(), t_arr0.ravel()], axis=1)
    X_eval0 = torch.tensor(x_eval0, device=device, dtype=dtype)

    x_eval1 = np.stack([xx.ravel(), yy.ravel(), t_arr1.ravel()], axis=1)
    X_eval1 = torch.tensor(x_eval1, device=device, dtype=dtype)

    H_eval = best_model.get_last_hidden_layer(X_eval)
    u_pred = (H_eval @ best_coef).detach().cpu().numpy()

    H_eval0 = best_model.get_last_hidden_layer(X_eval0)
    u_pred0 = (H_eval0 @ best_coef).detach().cpu().numpy()

    H_eval1 = best_model.get_last_hidden_layer(X_eval1)
    u_pred1 = (H_eval1 @ best_coef).detach().cpu().numpy()

    pde_final = PDE(best_domain, T_max, best_Nx, best_Ny, K, alpha, dtype)
    u_true = pde_final.exact(X_eval).detach().cpu().numpy()
    u_true0 = pde_final.exact(X_eval0).detach().cpu().numpy()
    u_true1 = pde_final.exact(X_eval1).detach().cpu().numpy()

    relative_l2_error = np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true)
    # abs_mean_error = np.mean(np.abs(u_true - u_pred))
    print(f"Final relative L2 error: {relative_l2_error:.4e}")
    # print(f"Final absolute mean error: {abs_mean_error:.4e}")

    u_true = u_true.reshape(xx.shape)
    u_pred = u_pred.reshape(xx.shape)
    u_true0 = u_true0.reshape(xx.shape)
    u_pred0 = u_pred0.reshape(xx.shape)
    u_true1 = u_true1.reshape(xx.shape)
    u_pred1 = u_pred1.reshape(xx.shape)
    #
    #
    np.savetxt("u0", u_true0)
    np.savetxt("u05", u_true)
    np.savetxt("u1", u_true1)

    #
    # fig = plt.subplots(figsize=(18, 5))
    # plt.subplot(1, 3, 1)
    # plt.xlabel('$x$', fontsize=15)
    # plt.ylabel('$y$', fontsize=15)
    # plt.xticks(np.arange(0, 101, 25), np.arange(0, 1 + 0.01, 0.25))
    # plt.yticks(np.arange(0, 101, 25), np.arange(0, 1 + 0.01, 0.25))
    # plt.imshow(np.abs(u_true0 - u_pred0), cmap='viridis', extent=[xmin, xmax, ymin, ymax], origin='lower')
    # plt.colorbar()
    # # plt.title(f'Absolute error at t={t_plot0}')
    #
    # plt.subplot(1, 3, 2)
    # plt.xlabel('$x$', fontsize=15)
    # plt.ylabel('$y$', fontsize=15)
    # plt.xticks(np.arange(0, 101, 25), np.arange(0, 1 + 0.01, 0.25))
    # plt.yticks(np.arange(0, 101, 25), np.arange(0, 1 + 0.01, 0.25))
    # plt.imshow(np.abs(u_true - u_pred), cmap='viridis', extent=[xmin, xmax, ymin, ymax], origin='lower')
    # plt.colorbar()
    # # plt.title(f'Absolute error at t={t_plot}')
    #
    # plt.subplot(1, 3, 3)
    # plt.xlabel('$x$', fontsize=15)
    # plt.ylabel('$y$', fontsize=15)
    # plt.xticks(np.arange(0, 101, 25), np.arange(0, 1 + 0.01, 0.25))
    # plt.yticks(np.arange(0, 101, 25), np.arange(0, 1 + 0.01, 0.25))
    # plt.imshow(np.abs(u_true1 - u_pred1), cmap='viridis', extent=[xmin, xmax, ymin, ymax], origin='lower')
    # plt.colorbar()
    # # plt.title(f'Absolute error at t={t_plot1}')
    # # plt.tight_layout()
    # plt.show()

    # plt.figure()
    # plt.semilogy(result.func_vals, 'o-')
    # plt.xlabel('Evaluation number')
    # plt.ylabel('Total residual')
    # plt.title('Bayesian optimization progress')
    # plt.grid(True)
    # plt.show()