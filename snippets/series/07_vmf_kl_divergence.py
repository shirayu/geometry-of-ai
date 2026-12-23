import math

import torch


def kl_divergence_vmf(mu1, kappa1, mu2, kappa2):
    """2つのvMF分布間のKLダイバージェンス

    KL(vMF(μ1, κ1) || vMF(μ2, κ2))
        = log C(κ1) - log C(κ2) + A(κ1) * (κ1 - κ2 * μ1^T μ2)

    Bessel関数は一様漸近展開で近似する（_log_bessel_i を参照）。

    Args:
        mu1, mu2: 平均方向 [batch, dim]
        kappa1, kappa2: 集中度 [batch, 1]（正の値）

    Returns:
        kl: KLダイバージェンス [batch]（近似値）
    """
    dim = mu1.shape[-1]
    dtype = mu1.dtype

    # 大きな値どうしの差をとるため、倍精度で計算する
    mu1, kappa1, mu2, kappa2 = (t.double() for t in (mu1, kappa1, mu2, kappa2))
    cos_sim = (mu1 * mu2).sum(dim=-1, keepdim=True)

    kl = (
        _log_normalizer_vmf(kappa1, dim)
        - _log_normalizer_vmf(kappa2, dim)
        + _bessel_ratio(kappa1, dim) * (kappa1 - kappa2 * cos_sim)
    )
    return kl.squeeze(-1).to(dtype)


def _log_bessel_i(nu, kappa):
    """第一種修正Bessel関数の対数 log I_ν(κ) の近似（ν > 0）

    次数νについての一様漸近展開を、1次の補正項まで使う。
    高κの漸近近似と違い、κが次元より小さい領域でも使える。
    誤差はνが小さいほど大きいため、低次元で精度が必要な場合は
    scipy.special.ive を使うこと。
    """
    z = kappa / nu
    root = torch.sqrt(1 + z**2)
    eta = root + torch.log(z / (1 + root))
    t = 1 / root
    u1 = (3 * t - 5 * t**3) / 24
    return nu * eta - 0.5 * math.log(2 * math.pi * nu) - 0.5 * torch.log(root) + torch.log1p(u1 / nu)


def _bessel_ratio(kappa, dim):
    """A_d(κ) = I_{d/2}(κ) / I_{d/2-1}(κ)。μ^T x の期待値に等しい"""
    # 漸化式 I_{ν-1} = I_{ν+1} + (2ν/κ) I_ν を使い、近似しやすい高い次数へ移す
    nu = dim / 2
    upper = torch.exp(_log_bessel_i(nu + 1, kappa) - _log_bessel_i(nu, kappa))
    return 1 / (upper + 2 * nu / kappa)


def _log_normalizer_vmf(kappa, dim):
    """vMF分布の対数正規化定数

    log C_d(κ) = (d/2 - 1) * log κ - (d/2) * log(2π) - log I_{d/2-1}(κ)
    """
    nu = dim / 2
    # log I_{ν-1} = log I_ν - log A
    log_i = _log_bessel_i(nu, kappa) - torch.log(_bessel_ratio(kappa, dim))
    return (nu - 1) * torch.log(kappa) - nu * math.log(2 * math.pi) - log_i


# 動作確認
mu_a = torch.tensor([[1.0, 0.0, 0.0]])
mu_b = torch.tensor([[0.0, 1.0, 0.0]])
kappa_a = torch.tensor([[10.0]])
kappa_b = torch.tensor([[5.0]])

print("同じ分布どうし:", kl_divergence_vmf(mu_a, kappa_a, mu_a, kappa_a).item())
print("平均方向と集中度が異なる場合:", kl_divergence_vmf(mu_a, kappa_a, mu_b, kappa_b).item())
