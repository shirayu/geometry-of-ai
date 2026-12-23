import torch
import torch.nn.functional as F


def natural_gradient_step(params, loss_fn, data, lr=0.1, damping=1e-2):
    """対角の経験的フィッシャーで勾配を補正する更新（教育目的）

    警告: 真の自然勾配ではない。(1) 正解ラベルの勾配から求める
    経験的フィッシャーを使い、(2) 対角成分以外を無視している。

    Args:
        params: 更新するパラメータのリスト
        loss_fn: 1サンプルの負の対数尤度を返す関数
        data: サンプルのリスト
        lr: 学習率
        damping: 数値安定性のための正則化項
    """
    losses = [loss_fn(sample) for sample in data]
    # サンプルごとの勾配
    # 注: 平均した勾配を2乗しても、経験的フィッシャーにはならない
    per_sample = [torch.autograd.grad(loss, params) for loss in losses]

    with torch.no_grad():
        for p, grads in zip(params, zip(*per_sample, strict=True), strict=True):
            g = torch.stack(grads)
            fisher_diag = g.square().mean(dim=0) + damping
            p -= lr * g.mean(dim=0) / fisher_diag

    return torch.stack(losses).mean().item()


# 使用例：3クラスのSoftmax回帰
torch.manual_seed(42)
X = torch.randn(60, 2)
y = (X @ torch.tensor([[2.0, -1.0, 0.0], [0.0, 1.0, -2.0]])).argmax(dim=1)
W = torch.zeros(2, 3, requires_grad=True)


def nll(sample):
    x, label = sample
    return F.cross_entropy((x @ W).unsqueeze(0), label.unsqueeze(0))


for step in range(21):
    loss = natural_gradient_step([W], nll, list(zip(X, y, strict=True)))
    if step % 10 == 0:
        print(f"step {step}: loss={loss:.3f}")

# 注: 実用的な自然勾配の近似には、K-FAC (Martens & Grosse, 2015)
# や EKFAC (George et al., 2018) などの手法を参照されたい。
