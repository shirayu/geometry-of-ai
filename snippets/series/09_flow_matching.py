import torch
import torch.nn as nn


class VelocityNet(nn.Module):
    """ベクトル場 v_theta(x, t) を近似する簡易ネットワーク"""

    def __init__(self, dim=2, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim)
        )

    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=-1))


def sample_data(n):
    """2つのガウス混合（中心 (-2, 0) と (+2, 0)）からデータを生成する"""
    centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0]])
    return centers[torch.randint(0, 2, (n,))] + 0.3 * torch.randn(n, 2)


def train(model, steps=2000, batch=256, lr=1e-3):
    """直線パス x_t = (1-t) x_0 + t x_1 上で、目標 x_1 - x_0 への回帰を行う"""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        x1 = sample_data(batch)  # データ（t=1）
        x0 = torch.randn_like(x1)  # ノイズ（t=0）
        t = torch.rand(batch, 1)
        xt = (1 - t) * x0 + t * x1  # 直線パス上の点
        target = x1 - x0  # 条件付きベクトル場（tによらず一定）
        loss = ((model(xt, t) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def sample(model, n=1000, steps=50):
    """Euler法でODE dx/dt = v(x, t) を t=0 から t=1 まで積分する"""
    x = torch.randn(n, 2)
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((n, 1), i * dt)
        x = x + dt * model(x, t)
    return x


if __name__ == "__main__":
    torch.manual_seed(0)
    model = train(VelocityNet())
    samples = sample(model)
    # 生成点のx座標は ±2 付近に二つの山を作るはず
    print("mean |x|:", samples[:, 0].abs().mean().item())
    print("frac x>0:", (samples[:, 0] > 0).float().mean().item())
