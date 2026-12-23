import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

# データ生成: 特徴のスケールに差をつけ、ラベルは確率的に決める
torch.manual_seed(42)
X = torch.randn(500, 2) * torch.tensor([3.0, 0.3])
w_true = torch.tensor([0.5, 2.0])
y = torch.bernoulli(torch.sigmoid(X @ w_true))


def train(natural, lr, steps=100):
    """2パラメータのロジスティック回帰を学習し、損失の推移を返す"""
    w = torch.zeros(2)
    losses = [F.binary_cross_entropy_with_logits(X @ w, y).item()]  # 更新前の損失
    for _ in range(steps):
        p = torch.sigmoid(X @ w)
        grad = X.T @ (p - y) / len(y)
        if natural:
            # フィッシャー情報行列: F = E[p(1-p) x x^T]
            fisher = (X * (p * (1 - p)).unsqueeze(1)).T @ X / len(y)
            grad = torch.linalg.solve(fisher, grad)
        w = w - lr * grad
        losses.append(F.binary_cross_entropy_with_logits(X @ w, y).item())
    return losses, w


losses_gd, w_gd = train(natural=False, lr=0.1)
losses_ng, w_ng = train(natural=True, lr=0.1)
print(f"通常の勾配: loss={losses_gd[-1]:.4f}, w={w_gd.tolist()}")
print(f"自然勾配:   loss={losses_ng[-1]:.4f}, w={w_ng.tolist()}")

# 可視化
plt.figure(figsize=(10, 6))
plt.plot(losses_gd, label="Standard Gradient", linewidth=2)
plt.plot(losses_ng, label="Natural Gradient", linewidth=2)
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("Convergence: Standard vs Natural Gradient")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("gradient_comparison.png", dpi=150, bbox_inches="tight")
print("収束の比較を gradient_comparison.png に保存")
