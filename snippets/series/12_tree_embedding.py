import torch
import torch.nn as nn
import torch.optim as optim


class PoincareEmbedding(nn.Module):
    """ポアンカレ円板への埋め込み"""

    def __init__(self, num_nodes, dim, init_scale=0.001):
        super().__init__()
        # 小さな値で初期化（中心付近からスタート）
        self.embeddings = nn.Parameter(torch.randn(num_nodes, dim) * init_scale)
        self.eps = 1e-5

    def forward(self, indices):
        emb = self.embeddings[indices]
        # ポアンカレ円板内に射影
        return self._project(emb)

    def _project(self, x):
        norm = torch.norm(x, dim=-1, keepdim=True)
        max_norm = 1 - self.eps
        return torch.where(norm > max_norm, x / norm * max_norm, x)

    def distance(self, u, v):
        """ポアンカレ距離"""
        u_norm_sq = torch.clamp(torch.sum(u * u, dim=-1), max=1 - self.eps)
        v_norm_sq = torch.clamp(torch.sum(v * v, dim=-1), max=1 - self.eps)
        diff_norm_sq = torch.sum((u - v) ** 2, dim=-1)

        x = 2 * diff_norm_sq / ((1 - u_norm_sq) * (1 - v_norm_sq) + self.eps)
        return torch.log(1 + x + torch.sqrt(x * x + 2 * x + self.eps))


def train_tree_embedding(edges, num_nodes, dim=2, epochs=1000, lr=0.01, num_negatives=5):
    """木構造をポアンカレ円板に埋め込む

    Args:
        edges: エッジのリスト [(parent, child), ...]
        num_nodes: ノード数
        dim: 埋め込み次元
        epochs: エポック数
        lr: 学習率
        num_negatives: 正例1組あたりの負例の数

    Returns:
        学習済み埋め込み
    """
    model = PoincareEmbedding(num_nodes, dim)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    edges_tensor = torch.tensor(edges)
    # 親から子、子から親の両方向を正例にする
    pairs = torch.cat([edges_tensor, edges_tensor.flip(1)])

    # 自分自身と隣接ノードは負例にしない
    is_candidate = 1.0 - torch.eye(num_nodes)
    is_candidate[pairs[:, 0], pairs[:, 1]] = 0.0

    # 星形の木の中心のように、ほかの全ノードと隣接する始点は負例を選べないので除く
    pairs = pairs[is_candidate[pairs[:, 0]].sum(dim=1) > 0]
    if len(pairs) == 0:
        raise ValueError("負例にできるノードがありません。隣接しないノードの組を含む木を使ってください")

    for epoch in range(epochs):
        optimizer.zero_grad()

        # 正例：エッジで接続されたノードペア
        pos_u = model(pairs[:, 0])
        pos_v = model(pairs[:, 1])
        pos_dist = model.distance(pos_u, pos_v)

        # 負例：同じ始点と、隣接していないノードの組
        neg_indices = torch.multinomial(is_candidate[pairs[:, 0]], num_negatives, replacement=True)
        neg_v = model(neg_indices)  # [num_pairs, num_negatives, dim]
        neg_dist = model.distance(pos_u.unsqueeze(1), neg_v)

        # 損失：正例の距離を小さく、負例の距離を大きく
        margin = 1.0
        loss = torch.mean(torch.relu(pos_dist.unsqueeze(1) - neg_dist + margin))

        loss.backward()

        # 勾配クリップ（双曲空間では重要）
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        # 射影（境界内に保持）
        with torch.no_grad():
            model.embeddings.data = model._project(model.embeddings.data)

        if (epoch + 1) % 200 == 0:
            print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

    return model


# 使用例：簡単な木構造
# 0 (root)
# ├── 1
# │   ├── 3
# │   └── 4
# └── 2
#     ├── 5
#     └── 6

edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]
num_nodes = 7

torch.manual_seed(42)

model = train_tree_embedding(edges, num_nodes, dim=2, epochs=1000)

# 結果の確認
with torch.no_grad():
    embeddings = model(torch.arange(num_nodes))
    norms = torch.norm(embeddings, dim=1)
    print("\n埋め込み結果:")
    for i in range(num_nodes):
        print(f"  Node {i}: pos={embeddings[i].numpy()}, norm={norms[i]:.4f}")

# 期待される結果：
# - 根ノード(0)は中心に近い
# - 葉ノード(3,4,5,6)は中心から最も遠い
# - 深さに応じてノルムが増加
