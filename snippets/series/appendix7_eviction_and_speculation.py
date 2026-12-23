import numpy as np

rng = np.random.default_rng(0)

# --- 追い出し: o - o' = m (o_E - o') ---
V = rng.normal(size=(10, 4))
alpha = rng.dirichlet(np.ones(10))
evict = np.zeros(10, dtype=bool)
evict[:3] = True

m = alpha[evict].sum()
o = alpha @ V
o_kept = alpha[~evict] @ V[~evict] / (1 - m)
o_evicted = alpha[evict] @ V[evict] / m
print(np.allclose(o - o_kept, m * (o_evicted - o_kept)))  # True

# --- 投機的サンプリング: 受理・棄却を通した分布は p に一致する ---
p = np.array([0.5, 0.3, 0.2])
q = np.array([0.2, 0.3, 0.5])

accept = np.minimum(1, p / q)
accept_rate = (q * accept).sum()
residual = np.maximum(0, p - q)
output = q * accept + (1 - accept_rate) * residual / residual.sum()

tv = 0.5 * np.abs(p - q).sum()
print(np.allclose(output, p))  # True
print(f"{accept_rate:.2f} {1 - tv:.2f}")  # 0.70 0.70
