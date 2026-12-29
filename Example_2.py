import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time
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


# ---------- 数据生成 ----------
class Data:
    def __init__(self, domain, dtype=torch.float32):
        self.dtype = dtype
        self.xmin, self.xmax, self.ymin, self.ymax = torch.tensor(domain)

    def generate(self, N_f, N_b):
        x_res = self.xmin + (self.xmax - self.xmin) * torch.rand((N_f, 1), dtype=self.dtype)
        y_res = self.ymin + (self.ymax - self.ymin) * torch.rand((N_f, 1), dtype=self.dtype)
        X_res = torch.cat([x_res, y_res], dim=1)

        x_bc = self.xmin + (self.xmax - self.xmin) * torch.rand((N_b, 1), dtype=self.dtype)
        y_bc = self.ymin + (self.ymax - self.ymin) * torch.rand((N_b, 1), dtype=self.dtype)

        x_min = self.xmin * torch.ones_like(y_bc)
        x_max = self.xmax * torch.ones_like(y_bc)
        y_min = self.ymin * torch.ones_like(x_bc)
        y_max = self.ymax * torch.ones_like(x_bc)

        X_bc1 = torch.cat([x_bc, y_min], dim=1)
        X_bc2 = torch.cat([x_bc, y_max], dim=1)
        X_bc3 = torch.cat([x_min, y_bc], dim=1)
        X_bc4 = torch.cat([x_max, y_bc], dim=1)

        X_bcs = torch.cat([X_bc1, X_bc2, X_bc3, X_bc4], dim=0)
        return X_res, X_bcs


# ---------- PIELM模型 ----------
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
        x_l = torch.cat([X[:, 0:1] - h, X[:, 1:2]], dim=1)
        x_r = torch.cat([X[:, 0:1] + h, X[:, 1:2]], dim=1)
        y_l = torch.cat([X[:, 0:1], X[:, 1:2] - h], dim=1)
        y_r = torch.cat([X[:, 0:1], X[:, 1:2] + h], dim=1)

        u = self.get_last_hidden_layer(X)
        u_x = (self.get_last_hidden_layer(x_r) - self.get_last_hidden_layer(x_l)) / (2 * h)
        u_y = (self.get_last_hidden_layer(y_r) - self.get_last_hidden_layer(y_l)) / (2 * h)
        u_xx = (self.get_last_hidden_layer(x_r) - 2 * self.get_last_hidden_layer(X)
                + self.get_last_hidden_layer(x_l)) / (h ** 2)
        u_yy = (self.get_last_hidden_layer(y_r) - 2 * self.get_last_hidden_layer(X)
                + self.get_last_hidden_layer(y_l)) / (h ** 2)
        return u, u_x, u_y, u_xx, u_yy


# ---------- PDE定义 ----------
class PDE:
    def __init__(self, domain, Nx, Ny, K, dtype=torch.float64):
        self.domain = domain
        self.Nx = Nx
        self.Ny = Ny
        self.K = K
        self.dtype = dtype

    def exact(self, X):
        # 注意：X 是变换域坐标 (x*, y*)，x* 除以 Nx，y* 除以 Ny
        u = torch.sin(25 * self.K * torch.pi * X[:, 0:1] / self.Nx) * \
        (torch.sin(12 * self.K * torch.pi * X[:, 1:2] / self.Ny) + torch.sin(8 * torch.pi * X[:, 1:2] / self.Ny))

        return u

    def source(self, X):
        x = X[:, 0:1].requires_grad_(True)
        y = X[:, 1:2].requires_grad_(True)
        X_xy = torch.cat([x, y], dim=1)
        u = self.exact(X_xy)
        u_x = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        u_y = torch.autograd.grad(u.sum(), y, create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
        u_yy = torch.autograd.grad(u_y.sum(), y, create_graph=True)[0]
        x.requires_grad_(False)
        y.requires_grad_(False)
        return u_xx + u_yy + u


# ---------- 主程序 ----------
if __name__ == "__main__":
    # 固定参数
    K = 1
    N_f = 3000
    N_b = 1200
    mlp_layers = [2, 2000]
    act = 'sin'
    w_init = 'uniform'
    b_init = 'normal'
    dtype = torch.float64
    h = 1e-3
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 贝叶斯优化参数
    N_start = 1
    N_max = 80
    n_initial_points = 10   # 初始随机点数
    # 搜索维度由 1 增加到 2，建议把 n_calls 适度增加至 30–40
    n_calls = 20            # 总评估次数

    # 缓存结果，避免重复计算；键为 (Nx, Ny)
    cache = {}

    # 目标函数：参数为二维向量 [Nx, Ny]
    def objective(params):
        Nx = int(params[0])
        Ny = int(params[1])
        key = (Nx, Ny)

        if key in cache:
            ret = cache[key][0]
            if isinstance(ret, torch.Tensor):
                ret = ret.item()
            return float(ret)

        # 根据 Nx, Ny 确定计算域
        domain = (0, Nx, 0, Ny)
        print(f"\nEvaluating Nx = {Nx}, Ny = {Ny}, domain = {domain}")

        # 创建数据和 PDE 实例
        data = Data(domain, dtype)
        pde = PDE(domain, Nx, Ny, K, dtype)

        # 生成配置点
        X_res, X_bcs = data.generate(N_f, N_b)
        X_res = X_res.to(device, dtype)
        X_bcs = X_bcs.to(device, dtype)

        # 创建 ELM 模型
        model = PIELM(mlp_layers, act, w_init, b_init).to(device, dtype)

        # 构建系数矩阵
        H_bcs = model.get_last_hidden_layer(X_bcs)
        u, _, _, u_xx, u_yy = model.compute_gradients(X_res, h)
        Laplace_res = u_xx + u_yy + u
        coef_compute = torch.cat([Laplace_res, H_bcs], dim=0)

        # 右端项
        f_res = pde.source(X_res)
        f_bcs = pde.exact(X_bcs)
        f_compute = torch.cat([f_res, f_bcs], dim=0)

        # 求解最小二乘
        coef_solution = torch.linalg.lstsq(coef_compute, f_compute).solution

        # 计算边界残差（优化目标）
        u_pred_bc = H_bcs @ coef_solution
        res_boundary = u_pred_bc - f_bcs
        rmse_boundary = torch.sqrt(torch.mean(res_boundary ** 2)).item()

        total_residual = rmse_boundary
        print(f"  Residual = {total_residual:.4e}")

        cache[key] = (float(total_residual),
                      copy.deepcopy(model.state_dict()),
                      coef_solution.clone(),
                      {'mlp_layers': mlp_layers, 'act': act,
                       'w_init': w_init, 'b_init': b_init})
        return float(total_residual)

    # 定义搜索空间：Nx 和 Ny 各自独立
    space = [
        Integer(N_start, N_max, name='Nx'),
        Integer(N_start, N_max, name='Ny'),
    ]

    # 执行贝叶斯优化
    result = gp_minimize(
        objective,
        dimensions=space,
        n_calls=n_calls,
        n_initial_points=n_initial_points,
        acq_func='EI',
        random_state=114514,
        verbose=True,
    )

    # 输出优化结果
    best_Nx = int(result.x[0])
    best_Ny = int(result.x[1])
    best_residual = result.fun
    print(f"\n===== Best Nx = {best_Nx}, Best Ny = {best_Ny}, "
          f"total residual = {best_residual:.4e} =====")

    # 从缓存中获取最佳模型信息
    best_residual, best_state_dict, best_coef, best_model_info = cache[(best_Nx, best_Ny)]

    # 重建最佳模型
    best_model = PIELM(best_model_info['mlp_layers'],
                       best_model_info['act'],
                       best_model_info['w_init'],
                       best_model_info['b_init']).to(device, dtype)
    best_model.load_state_dict(best_state_dict)

    # 最佳 domain
    best_domain = (0, best_Nx, 0, best_Ny)

    # 生成用于绘图的网格
    xmin, xmax, ymin, ymax = best_domain
    x = np.linspace(xmin, xmax, 201, dtype)
    y = np.linspace(ymin, ymax, 201, dtype)
    xx, yy = np.meshgrid(x, y)
    x_eval = np.concatenate([xx.reshape((-1, 1)), yy.reshape((-1, 1))], axis=1)
    X_eval = torch.tensor(x_eval, device=device, dtype=dtype)

    # 预测
    H_eval = best_model.get_last_hidden_layer(X_eval)
    u_pred = (H_eval @ best_coef).detach().cpu().numpy()

    # 精确解
    pde_final = PDE(best_domain, best_Nx, best_Ny, K, dtype)
    u_true = pde_final.exact(X_eval).detach().cpu().numpy()

    # 误差
    relative_l2_error = np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true)
    abs_mean_error = np.mean(np.abs(u_true - u_pred))
    print(f"Final relative L2 error: {relative_l2_error:.4e}")
    print(f"Final absolute mean error: {abs_mean_error:.4e}")

    # 绘图（横纵坐标分别按 Nx、Ny 归一化回到原坐标）
    u_true = u_true.reshape(xx.shape)
    u_pred = u_pred.reshape(xx.shape)

    fig = plt.subplots(figsize=(12, 5))

    # plt.subplot(1, 3, 1)
    # plt.xticks(np.arange(0, 201, 50), np.arange(0, 1 + 0.01, 0.25))
    # plt.xlabel('$x$', fontsize=15)
    # plt.yticks(np.arange(0, 201, 50), np.arange(0, 1 + 0.01, 0.25)[::-1])
    # plt.ylabel('$y$', fontsize=15)
    # plt.imshow(u_true, cmap='viridis')
    # plt.colorbar()

    plt.subplot(1, 2, 1)
    plt.xticks(np.arange(0, 201, 50), np.arange(0, 1 + 0.01, 0.25))
    plt.xlabel('$x$', fontsize=15)
    plt.yticks(np.arange(0, 201, 50), np.arange(0, 1 + 0.01, 0.25)[::-1])
    plt.ylabel('$y$', fontsize=15)
    plt.imshow(u_pred, cmap='viridis')
    plt.colorbar()

    plt.subplot(1, 2, 2)
    plt.xticks(np.arange(0, 201, 50), np.arange(0, 1 + 0.01, 0.25))
    plt.xlabel('$x$', fontsize=15)
    plt.yticks(np.arange(0, 201, 50), np.arange(0, 1 + 0.01, 0.25)[::-1])
    plt.ylabel('$y$', fontsize=15)
    plt.imshow(np.abs(u_true - u_pred), cmap='viridis')
    plt.colorbar()
    plt.tight_layout()
    plt.show()
    #
    # # 绘制优化过程中的残差变化
    # plt.figure()
    # plt.semilogy(result.func_vals, 'o-')
    # plt.xlabel('Evaluation number')
    # plt.ylabel('Total residual (RMSE)')
    # plt.title('Bayesian optimization progress')
    # plt.grid(True)
    # plt.show()