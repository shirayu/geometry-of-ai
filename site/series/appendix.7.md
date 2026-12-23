# Appendix 7: 推論高速化の幾何学: 何を再利用し、何を捨てるのか

> [!TIP]
> 読了後に、[理解度チェック](./appendix.7/quiz)で要点を確認できる。
> このページで登場した用語は、[キーワード集](/series/keywords#appendix-7-推論高速化の幾何学-何を再利用し、何を捨てるのか)でも確認できる。

## 本Appendixの位置づけ

[第6回](06.md)ではAttentionを、Queryと各Keyの内積からValueの重みを決める操作として整理した。
学習済みモデルで文章を生成するときは、この操作をトークンを1つ出力するたびに繰り返す。
本Appendixでは、その繰り返しを速く、少ないメモリで実行する手法を扱う。

手法は「何を削るか」と「出力がどう変わるか」の2軸で整理する。
後者は、元のモデルと数学的に同じ計算をするもの、結果を近似するもの、モデルの構造そのものを変えるものに分かれる。
幾何学の道具が役立つのは主に近似の場合であり、捨てた情報が出力をどれだけ動かすかを距離で測れる。

前提となるのは[第6回](06.md)（Attention機構）の内容である。重みの量子化は[Appendix 1](appendix.1.md)、入力に応じて計算経路を選ぶ手法は[Appendix 3](appendix.3.md)で扱う。

## 注意事項

- 本文の計算量やメモリ量は、因果的（過去のトークンだけを参照する）なself-attentionを持つ自己回帰Transformerを想定した概算である。
- どこが律速になるかは、モデル、バッチサイズ、系列長、ハードウェアに依存する。実際の高速化には計測が必要である。
- 「数学的に同じ」は実数演算としての一致を指す。浮動小数点では演算順序の違いにより、出力がわずかに異なる場合がある。
- 近似手法の品質は、平均的なベンチマークと長文の特定箇所を参照するタスクとで異なりうる。

## 導入：1トークンを出すたびに何が起きるか

生成は2つの段階に分かれる。**prefill**は、入力されたプロンプト全体をまとめて処理する段階である。**decode**は、続きのトークンを1つずつ生成する段階である。

同じモデルの同じ層を通るが、計算の形は大きく異なる。

| 段階 | 一度に扱うQueryの数 | Attentionの形 | 律速になりやすい資源 |
| --- | --- | --- | --- |
| prefill | 多数（プロンプト長） | 行列と行列の積 | 演算性能 |
| decode | 系列あたり1個 | ベクトルと行列の積 | メモリ帯域 |

decodeでメモリ帯域が問題になる理由は、読み出す量に対して計算が少ないことにある。
過去の $n$ トークン分のKeyとValueを読み出しても、それを使う相手はQueryベクトル1本である。
ヘッドを共有しない場合、読み出した1個の数値は積和1回に使われた後、次のステップで再び読み出される（[Pope et al., 2023](#ref-pope2023)）。

```txt
prefill: Q (n × d) と K^T (d × n)   → 読み出した K を n 個の Query で使い回せる
decode : q (1 × d) と K^T (d × n)   → 読み出した K を 1 個の Query でしか使えない
```

## KVキャッシュ: 計算を再利用する

因果的なAttentionでは、ある位置のKeyとValueはそれより後のトークンに依存しない。
そのため一度計算した $\mathbf{k}_j, \mathbf{v}_j$ は、後のステップでもそのまま使える。
これを保存しておく領域が**KVキャッシュ**である。

```txt
生成プロセス:
ステップ1: "The"         → k1, v1 を計算して保存
ステップ2: "The cat"     → k1, v1 を再利用し、k2, v2 を追加
ステップ3: "The cat sat" → k1, v1, k2, v2 を再利用し、k3, v3 を追加
```

再利用の代償はメモリである。層数を $L$ 、KVヘッド数を $h$ 、ヘッド次元を $d_h$ 、系列長を $n$ 、1要素のバイト数を $b$ とすると、1系列あたりの容量は次の式になる。

$$M_{\text{KV}} = 2 \cdot L \cdot h \cdot d_h \cdot n \cdot b$$

先頭の2はKeyとValueの分である。
たとえば $L = 32$ 、 $h = 32$ 、 $d_h = 128$ 、 $n = 8192$ 、FP16（ $b = 2$ ）では4 GiBになる。同時に処理する系列が16本なら64 GiBが必要になる。

この式の因子が、そのまま削減の方向を示す。 $h$ を減らすのがヘッド共有、 $b$ を減らすのが量子化、保持する $n$ を減らすのがトークンの追い出しである。

### Prefix caching: リクエストをまたぐ再利用

同じ指示文や文書を先頭に持つリクエストが続く場合、先頭部分のKとVは同じ値になる。
これを保存して次のリクエストで使い回すのがprefix cachingである。
SGLangのRadixAttentionは、キャッシュをトークン列の木構造で管理し、共通する接頭部を検索して再利用する（[Zheng et al., 2024](#ref-zheng2024)）。

再利用できるのは、先頭から一致している範囲である。途中の1トークンが変わると、それ以降の位置の表現は文脈が変わるため計算し直しになる。

## キャッシュを縮める (1): ヘッドの共有と量子化

### GQA: 読み出すKeyとValueの種類を減らす

Multi-head Attentionでは、各ヘッドが独立した $Q, K, V$ を持つ。
**MQA**（Multi-Query Attention）は、全QueryヘッドでKeyとValueを1組に共有し、decodeのメモリ帯域を削る設計である（[Shazeer, 2019](#ref-shazeer2019)）。
**GQA**（Grouped-Query Attention）はその中間であり、Queryヘッドをグループに分けて、グループ内で共有する（[Ainslie et al., 2023](#ref-ainslie2023)）。

```txt
標準Multi-head Attention:
Head1: Q1, K1, V1
Head2: Q2, K2, V2
Head3: Q3, K3, V3
Head4: Q4, K4, V4

GQA (グループサイズ2):
Group1: Q1, Q2 → 共有 K1, V1
Group2: Q3, Q4 → 共有 K2, V2
```

幾何学的には、複数のQueryヘッドが同じKeyの配置を参照する、ヘッド軸の構造制約である。
各Queryは別々の方向から同じ星空を観測する、と言い換えてもよい。
Queryヘッドが8個でKVヘッドが2個なら、KVキャッシュは $h = 8$ の場合の4分の1、つまり75%の削減になる。

GQAはモデルの構造を変える。標準的なAttentionで学習した重みに後から適用する場合は出力が変わるため、追加の学習で品質を回復させる。

### KVキャッシュの量子化

量子化によって1要素あたりのバイト数 $b$ を減らす方法もある。
KIVIでは、Keyは同じチャンネルの値を複数のトークンにわたってまとめ、Valueは同じトークンの値を複数のチャンネルにわたってまとめる。各グループで量子化の尺度を共有し、各値を2ビットに量子化する（[Liu et al., 2024](#ref-liu2024kivi)）。KeyとValueで値の分布の偏り方が違うためである。

Keyの誤差はAttentionの重みに次のように現れる。
量子化によって各スコア（Softmaxに入れる値）のずれが $\varepsilon$ 以下に収まるなら、量子化後の重み $\alpha'_j$ は次の範囲にとどまる。

$$e^{-2\varepsilon} \le \frac{\alpha'_j}{\alpha_j} \le e^{2\varepsilon}$$

分子の変化が高々 $e^{\varepsilon}$ 倍、分母（全スコアの指数和）の変化も高々 $e^{\varepsilon}$ 倍だからである。
これは比に対する上下限なので、重みの絶対量がずれうる幅は、元の重みが大きいトークンほど広い。

## キャッシュを縮める (2): トークンを追い出す

保持するトークン数 $n$ を制限する方法は、どのトークンなら捨てられるかという問いになる。

### 捨てたときに出力はどれだけ動くか

1つのヘッドの出力は、Valueの加重平均 $\mathbf{o} = \sum_j \alpha_j \mathbf{v}_j$ である。
重みは非負で和が1なので、 $\mathbf{o}$ はValueたちが張る凸包の中の1点になる。

追い出すトークンの集合を $E$ 、その重みの合計を $m = \sum_{j \in E} \alpha_j$ とする。
残りの重みを再正規化した出力を $\mathbf{o}'$ 、追い出した側の加重平均を $\mathbf{o}_E$ とすると、次が成り立つ。

$$\mathbf{o} - \mathbf{o}' = m \, (\mathbf{o}_E - \mathbf{o}')$$

> [!TIP]
> $\mathbf{o}$ は、残す側の重心 $\mathbf{o}'$ と捨てる側の重心 $\mathbf{o}_E$ を $(1-m) : m$ で混ぜた点である。
> $\mathbf{o} = (1-m)\,\mathbf{o}' + m\,\mathbf{o}_E$ を移項すると上の式になる。

> [!IMPORTANT]
> 出力のずれは、捨てた重み $m$ と、2つの重心の距離の積で決まる。
> Valueどうしの距離が有界なら、重みの合計が小さいトークン群を捨てても、ずれは小さく抑えられる。ただしこれは、1つのヘッドの、現在のQueryについての評価である。将来のQueryが何を参照するかは分からない。

追い出しが近似手法である理由はここにある。今は重みがほぼ0のトークンが、後で質問されて必要になることがある。

### 追い出しの方針

代表的な方針は、何を「残す価値がある」と見なすかで異なる。

| 方針 | 残すトークン | 根拠 | 弱点 |
| --- | --- | --- | --- |
| Sliding window | 直近のもの | 近くの文脈ほど参照されやすい | 窓の外の情報を参照できない |
| StreamingLLM | 先頭の数個と直近のもの | 先頭に重みが集まる | 中間の情報を参照できない |
| H2O | 累積の重みが大きいものと直近のもの | 重みは一部のトークンに偏る | 後から重要になるものを落としうる |

StreamingLLMが先頭を残すのは、**attention sink**と呼ばれる現象への対応である。
学習済みモデルは、意味の上では重要でない先頭のトークンに大きな重みを置くことがある。
単純なSliding windowでこれを捨てると性能が大きく崩れ、先頭の数個を残すと回復すると報告されている（[Xiao et al., 2024](#ref-xiao2024)）。

H2O（Heavy-Hitter Oracle）は、過去のAttentionの重みを累積し、値の大きいトークンと直近のトークンを残す（[Zhang et al., 2023](#ref-zhang2023)）。

> [!CAUTION]
> 「長い系列を安定して生成し続けられる」ことと「長い文脈を覚えている」ことは別である。
> 追い出したトークンの内容は、残ったKVに反映されている分を除いて、参照できなくなる。

## メモリとI/O: 同じ計算を無駄なく実行する

ここで扱う2つの手法は、Attentionの式を変えない。変えるのはデータの置き場所と読み書きの順序である。

### FlashAttention

GPUには、容量が大きく比較的遅いHBM（High Bandwidth Memory）と、小さく速いオンチップのSRAMがある。
素朴な実装は $n \times n$ のスコア行列をHBMに書き出し、また読み戻す。

**FlashAttention**（[Dao et al., 2022](#ref-dao2022)）は、次の技術を組み合わせてこの往復を削る。

1. **タイリング**：行列を小さなブロックに分け、SRAMに載せて計算する
2. **オンラインSoftmax**：最大値と和を更新しながら、ブロックごとにSoftmaxを計算する
3. **再計算**：逆伝播で必要な中間結果は、保存せずに計算し直す

スコア行列を保存しないので、追加のメモリは $n$ に比例する量で済む。

> [!NOTE]
> **効果が大きい場面**: FlashAttentionが削るのは、主にスコア行列の読み書きである。Queryが多数ある学習やprefillで効果が大きい。
> Queryが1個のdecodeでは、スコアは長さ $n$ のベクトルにすぎない。過去のKとVを読み出す必要は残るため、この読み出し量はGQA、量子化、追い出しで削る。

### PagedAttention

生成する長さは事前に分からない。
最大長の連続領域を予約すると、使われない部分や隙間が残り、同時に処理できる系列数が減る。

**PagedAttention**は、OSの仮想メモリのようにKVキャッシュを固定長のブロックに分け、物理的に離れた場所に置けるようにする（[Kwon et al., 2023](#ref-kwon2023)）。
必要になった時点でブロックを割り当てるため無駄が減り、共通する接頭部のブロックは複数の系列で共有できる。
1系列の計算を速くするというより、バッチを大きくして全体のスループットを上げる手法である。

## 逐次ステップを減らす: 投機的デコーディング

decodeは、前のトークンが決まらないと次に進めない。
**投機的デコーディング**は、小さな下書きモデルに数トークン先まで提案させ、大きなモデルがまとめて検証する（[Leviathan et al., 2023](#ref-leviathan2023); [Chen et al., 2023](#ref-chen2023)）。
検証は複数のQueryを一度に処理できるので、メモリから読み出したKVと重みを使い回せる。

### 分布を変えない受理の規則

下書きの分布を $q$ 、大きなモデルの分布を $p$ とする。下書きから引いたトークン $x$ は、次の確率で受理する。

$$a(x) = \min\left(1, \frac{p(x)}{q(x)}\right)$$

棄却した場合は、 $\max(0, p(x) - q(x))$ を正規化した分布から引き直し、それ以降の提案は捨てる。
提案がすべて受理された場合は、大きなモデルの分布から追加で1トークンを引く。
この規則で得られるトークンは、 $p$ から直接サンプリングした場合と同じ分布に従う。

### 受理率は単体上の距離で決まる

1トークンが受理される確率は、2つの分布の重なりに等しい。

$$\sum_x q(x)\, a(x) = \sum_x \min(p(x), q(x)) = 1 - d_{\text{TV}}(p, q)$$

$d_{\text{TV}}(p, q) = \frac{1}{2} \sum_x |p(x) - q(x)|$ は全変動距離であり、確率単体上の2点の隔たりを測る。
下書きの分布が単体上で大きなモデルの分布の近くにあるほど、提案は通りやすい（[Leviathan et al., 2023](#ref-leviathan2023)）。

受理確率が各位置で一定値 $\beta$ だと単純化し、下書きを $\gamma$ トークンとすると、大きなモデルの1回の検証で進むトークン数の期待値は次の式になる。

$$\mathbb{E}[\text{トークン数}] = \frac{1 - \beta^{\gamma + 1}}{1 - \beta}$$

$\beta = 0.8$ 、 $\gamma = 4$ なら約3.4である。実時間の短縮率はこれより小さく、下書きモデルの実行時間と、検証1回あたりの時間の増加を差し引いて決まる。

## まとめ：何を削り、出力はどうなるか

| 手法 | 主に削るもの | 出力への影響 |
| --- | --- | --- |
| KVキャッシュ | 過去のK, Vの再計算 | 数学的に同じ |
| Prefix caching | 共通する接頭部の再計算 | 数学的に同じ |
| FlashAttention | HBMとSRAMの間の読み書き | 数学的に同じ |
| PagedAttention | キャッシュ領域の無駄 | 数学的に同じ |
| 投機的デコーディング | 大きなモデルの逐次実行回数 | 出力分布が同じ |
| GQA / MQA | KVの容量と読み出し量 | モデルの構造が変わる |
| KVキャッシュの量子化 | 1要素のビット数 | 近似 |
| トークンの追い出し | 保持する系列長 | 近似 |

これらは対象が異なるため、多くは併用できる。ただし組み合わせには実装上の制約がある。
たとえばトークンを追い出すと、prefix cachingで再利用できる内容も変わる。

選ぶときは、まず律速を計測する。
prefillが遅いのか、decodeが遅いのか、メモリが足りず系列を並べられないのかで、効く手段が異なる。
そのうえで、近似を受け入れられるかを決める。

**本編との接続：**

| 講義回 | 接続点 |
| --- | --- |
| [第4回](04.md)（確率単体） | 投機的デコーディングの受理率と全変動距離 |
| [第6回](06.md)（Attention） | 内積と加重平均の繰り返しとしての生成 |
| [Appendix 1](appendix.1.md)（量子化） | 重みからKVキャッシュへの量子化の拡張 |
| [Appendix 3](appendix.3.md)（動的剪定） | 計算経路を選ぶ効率化との対比 |

## 実装ノート：推論の再利用と近似を確かめる

KVキャッシュ、追い出し、投機的サンプリングの例ではNumPyを使い、GQAの例ではPyTorchを使う。ここでは小さな例で各手法の動作を確認する。

### KVキャッシュは出力を変えない

<details>
<summary>コード例: appendix7_kv_cache.py</summary>

```appendix7_kv_cache.py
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
```

</details>

### GQAの実装

KeyとValueをグループ単位で共有する部分がGQAの要である。次のコードは形を分かりやすくするためにK, Vを複製しており、実運用のカーネルでは複製を避ける。

<details>
<summary>コード例: appendix7_grouped_query_attention.py</summary>

```appendix7_grouped_query_attention.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupedQueryAttention(nn.Module):
    """GQA (Grouped-Query Attention) の実装"""

    def __init__(self, d_model, num_query_heads, num_kv_heads):
        super().__init__()
        assert num_query_heads % num_kv_heads == 0, "num_query_heads must be divisible by num_kv_heads"

        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.d_k = d_model // num_query_heads
        self.group_size = num_query_heads // num_kv_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, self.num_kv_heads * self.d_k)
        self.W_v = nn.Linear(d_model, self.num_kv_heads * self.d_k)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        # Q: [batch, num_query_heads, seq_len, d_k]
        Q = self.W_q(x).view(batch_size, seq_len, self.num_query_heads, self.d_k).transpose(1, 2)

        # K, V: [batch, num_kv_heads, seq_len, d_k]
        K = self.W_k(x).view(batch_size, seq_len, self.num_kv_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.num_kv_heads, self.d_k).transpose(1, 2)

        # 同じ Key の配置を、グループ内の複数の Query が参照する
        K = K.repeat_interleave(self.group_size, dim=1)
        V = V.repeat_interleave(self.group_size, dim=1)

        # 各位置は自分より後を参照しない
        output = F.scaled_dot_product_attention(Q, K, V, is_causal=True)

        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.W_o(output)


# 使用例: 8つのQueryヘッド、2つのKVヘッド（4:1のグループ化）
gqa = GroupedQueryAttention(d_model=512, num_query_heads=8, num_kv_heads=2)
x = torch.randn(2, 10, 512)
out = gqa(x)
print(f"GQA output shape: {out.shape}")
print(f"KV cache reduction: {1 - 2 / 8:.0%}")
```

</details>

### 追い出しのずれと投機的サンプリング

前半は追い出しの等式を、後半は受理の規則が分布 $p$ を再現することを確認する。

<details>
<summary>コード例: appendix7_eviction_and_speculation.py</summary>

```appendix7_eviction_and_speculation.py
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
```

</details>

> [!TIP]
> 読了後に、[理解度チェック](./appendix.7/quiz)で要点を確認できる。
> このページで登場した用語は、[キーワード集](/series/keywords#appendix-7-推論高速化の幾何学-何を再利用し、何を捨てるのか)でも確認できる。

## 参考文献

### 推論の律速とKVキャッシュ

- <a id="ref-pope2023"></a>Pope, R., et al. (2023). Efficiently Scaling Transformer Inference. *MLSys 2023*. arXiv: [2211.05102](https://arxiv.org/abs/2211.05102)
    - 大規模Transformerの推論効率を分析した研究。decodeのメモリ帯域制約の議論を支える。
- <a id="ref-zheng2024"></a>Zheng, L., et al. (2024). SGLang: Efficient Execution of Structured Language Model Programs. *NeurIPS 2024*. arXiv: [2312.07104](https://arxiv.org/abs/2312.07104)
    - RadixAttentionによるリクエスト間のKVキャッシュ再利用。prefix cachingの節の根拠。

### ヘッド共有と量子化

- <a id="ref-shazeer2019"></a>Shazeer, N. (2019). Fast Transformer Decoding: One Write-Head is All You Need. arXiv: [1911.02150](https://arxiv.org/abs/1911.02150)
    - KeyとValueを全ヘッドで共有するMulti-Query Attentionの提案。
- <a id="ref-ainslie2023"></a>Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. *EMNLP 2023*. arXiv: [2305.13245](https://arxiv.org/abs/2305.13245)
    - Grouped-Query Attentionの提案。
- <a id="ref-liu2024kivi"></a>Liu, Z., et al. (2024). KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. *ICML 2024*. arXiv: [2402.02750](https://arxiv.org/abs/2402.02750)
    - KVキャッシュの2ビット量子化。KeyとValueで量子化の軸を変える根拠。

### トークンの追い出し

- <a id="ref-xiao2024"></a>Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). Efficient Streaming Language Models with Attention Sinks. *ICLR 2024*. arXiv: [2309.17453](https://arxiv.org/abs/2309.17453)
    - attention sinkの観察と、先頭と直近を残すStreamingLLMの提案。
- <a id="ref-zhang2023"></a>Zhang, Z., et al. (2023). H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. *NeurIPS 2023*. arXiv: [2306.14048](https://arxiv.org/abs/2306.14048)
    - 重みの大きいトークンを残すKVキャッシュの追い出し方針H2O。

### メモリとI/O

- <a id="ref-dao2022"></a>Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. *NeurIPS 2022*. arXiv: [2205.14135](https://arxiv.org/abs/2205.14135)
    - タイリングとオンラインSoftmaxによるI/Oを考慮した正確なAttention。
- <a id="ref-kwon2023"></a>Kwon, W., et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. *SOSP 2023*. arXiv: [2309.06180](https://arxiv.org/abs/2309.06180)
    - ブロック単位でKVキャッシュを管理するPagedAttention。

### 投機的デコーディング

- <a id="ref-leviathan2023"></a>Leviathan, Y., Kalman, M., & Matias, Y. (2023). Fast Inference from Transformers via Speculative Decoding. *ICML 2023*. arXiv: [2211.17192](https://arxiv.org/abs/2211.17192)
    - 下書きモデルと受理の規則により出力分布を保つ投機的デコーディングの提案。
- <a id="ref-chen2023"></a>Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., & Jumper, J. (2023). Accelerating Large Language Model Decoding with Speculative Sampling. arXiv: [2302.01318](https://arxiv.org/abs/2302.01318)
    - 同時期に提案された投機的サンプリング。
