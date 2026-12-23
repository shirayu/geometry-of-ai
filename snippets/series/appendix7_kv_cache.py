import numpy as np

rng = np.random.default_rng(0)
n, d = 6, 8
x = rng.normal(size=(n, d))
W_q, W_k, W_v = (rng.normal(size=(d, d)) for _ in range(3))


def attend(q, K, V):
    s = q @ K.T / np.sqrt(d)
    w = np.exp(s - s.max())
    return (w / w.sum()) @ V


# キャッシュなし: 各ステップで過去の K, V を計算し直す
full = [attend(x[t] @ W_q, x[: t + 1] @ W_k, x[: t + 1] @ W_v) for t in range(n)]

# キャッシュあり: 新しい1行を追記するだけで、過去の行は変わらない
K_cache, V_cache = np.empty((0, d)), np.empty((0, d))
cached = []
for t in range(n):
    K_cache = np.vstack([K_cache, x[t] @ W_k])
    V_cache = np.vstack([V_cache, x[t] @ W_v])
    cached.append(attend(x[t] @ W_q, K_cache, V_cache))

print(np.allclose(full, cached))  # True
