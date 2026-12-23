import torch
import torch.nn.functional as F


def demonstrate_instability():
    """float16での数値不安定性の例"""

    # float16で表せる最小の正の値は約6e-8（非正規化数）
    # その半分より小さい値は0に丸められる（アンダーフロー）
    small_fp32 = torch.full((3,), 1e-8)  # float32では非ゼロ
    small_fp16 = small_fp32.half()  # → 0

    print(f"入力 (float16): {small_fp16}")
    print(f"ノルム: {small_fp16.norm()}")  # 0

    # eps なしで正規化すると 0/0 で NaN になる
    print(f"Unsafe (epsなし): {small_fp16 / small_fp16.norm()}")

    # 実務では「ゼロベクトルが混ざる」ケースも多い（マスクや初期化など）
    zero_fp16 = torch.zeros(3, dtype=torch.float16)
    print(f"ゼロ入力 (float16): {zero_fp16}, ノルム: {zero_fp16.norm()}")
    print(f"ゼロをepsなしで割る: {zero_fp16 / zero_fp16.norm()}")  # NaN が出る

    # 安全策：float32のまま正規化し、epsで保護してからfloat16に変換する
    normalized_safe = F.normalize(small_fp32, dim=-1, eps=1e-12).half()
    print(f"Safe (float32で正規化): {normalized_safe}")  # ノルムはほぼ1

    # すでに0に丸められた値からは、方向を復元できない（NaNは避けられる）
    print(f"丸めた後に正規化: {F.normalize(small_fp16.float(), dim=-1, eps=1e-12)}")

    # 勾配計算時にゼロ近傍で問題が起きる例
    x = torch.tensor([1e-7, 1e-7, 1e-7], requires_grad=True)
    y = x / (x.norm() + 1e-12)  # eps で保護
    y.sum().backward()
    print(f"勾配 (eps保護あり): {x.grad}")


demonstrate_instability()
