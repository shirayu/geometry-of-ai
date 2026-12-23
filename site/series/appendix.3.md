# Appendix 3: 動的剪定の幾何学: 柔軟な回路がもたらす知能

> [!TIP]
> 読了後に、[理解度チェック](./appendix.3/quiz)で要点を確認できる。
> このページで登場した用語は、[キーワード集](/series/keywords#appendix-3-動的剪定の幾何学-柔軟な回路がもたらす知能)でも確認できる。

## 本Appendixの位置づけ

[第1回](01.md)で扱った従来手法も、Transformer（[第6回](06.md)）も、通常は入力によらず同じ演算を実行する固定された計算グラフを持つ。
標準Attentionが入力ごとに変えるのは、計算の有無ではなくトークン間の情報流を表す重みである。
一方、Sparse Attentionは固定マスクまたは入力依存の選択によって一部の接続だけを計算し、Mixture of Experts（MoE）とMixture of Depths（MoD）は入力に応じてExpertや層を選ぶ。
後二者と入力依存型Sparse Attentionでは、計算経路そのものが動的に変わりうる。
本Appendixではこの動的ルーティングを主題としつつ、学習パラメータを静的に制限するLoRAを対照例として分類する。
GQA、FlashAttention、KVキャッシュなど推論を速くする手法は、[Appendix 7](appendix.7.md)で扱う。

前提として、[第1回](01.md)（従来手法の静的な計算経路）と[第6回](06.md)（Attention機構）の内容に触れる。

## 注意事項

本Appendixで扱う内容には、確立された数学的事実と、教育的な解釈が混在している。特に以下の点に留意されたい：

- **「剪定」という用語の定義**：本資料では「剪定」を二つの意味で使い分ける：
    - **情報的剪定（重み付けによる寄与の調整）**：標準Attentionはこちら。計算自体はO(n²)で密に行われるが、Softmaxによって一部の接続の重みが小さくなる。
    - **計算的剪定（計算自体の省略）**：Sparse Attention（Top-K Attention等）やMoEはこちら。実際に計算を省く。
  この区別は重要であり、混同すると誤解を招く。
- **効率化手法の分類**：計算的剪定に当たるのはSparse Attention、MoE、MoDである。ただし、Local Attentionや固定Block-sparse Attentionのマスクは静的であり、入力依存とは限らない。LoRAは静的な制約である。
- **スパース性の「必然」について**：「高次元→スパース化が必然→性能向上」という流れは、**特定の条件下**（無関係な次元が多い、ノイズが独立、表現が過剰次元など）での傾向であり、普遍的な法則ではない。Dense表現が有利な局面（タスクが全次元の微細な相関を要求する、スパース化によるルーティング崩壊など）も存在する。
- MoEの各Expertが「直交部分空間を担当」するという記述は理想化された仮説であり、実際の学習済みモデルでは部分的な重なりや共有専門性が観察される。完全な直交分離が常に達成されるわけではない。
- 「抽象化」と「剪定」の関係は哲学的考察を含む。認知科学や情報理論との接続は研究途上である。

## 導入：静的な地図から動的な回路へ

### 古典的手法の「固定性」

猫の画像を見せても、空の写真を見せても、畳み込みニューラルネットワーク（CNN）は同じ手順で処理する。すべての画素がすべてのフィルターを通過し、同じカーネルが同じ順序で適用される。入力が何であるかは、計算の道筋を変えない。

[第1回](01.md)で見たように、従来の機械学習手法は**入力に依存しない固定された計算経路**を持っていた。これは、**静的な地図**を持ち歩くようなものだ。地形が変わっても、同じ地図を読み続ける。

```appendix3_cnn_flow.py
import torch
import torch.nn as nn

conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)
conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
relu = nn.ReLU()

x = torch.randn(1, 3, 32, 32)  # どんな画像でも
x = relu(conv1(x))  # 常に conv1 が適用される
x = relu(conv2(x))  # 常に conv2 が適用される
# ... 入力に関わらず同じ経路
```

### Transformer以降の「動的性」

同じ単語が、隣に置かれた単語しだいで別の意味になる。「I saw a bat in the cave」の「bat」は動物であり、「I saw a bat on the field」の「bat」は野球道具である。固定された計算経路を持つ手法では、この違いを入力に応じて扱い分けられない。

Transformer（[Vaswani et al., 2017](#ref-vaswani2017)）のAttention機構では、周囲のトークン（cave vs field）との関係性によって、異なる重み付けのAttentionパターンが生まれる。
標準AttentionはすべてのQuery-Key対を計算するため、厳密な計算グラフは入力によらず同じである。
入力に応じて変化するのは、各接続を通る情報の強さである。

これは、固定された回路上で**情報流を動的に配分する**ことに相当する。
Sparse AttentionやMoEのような条件付き計算を導入すると、はじめて実行する枝そのものも入力に応じて変わる。

| 特性 | CNN等 | 標準Attention | 条件付き計算 |
| --- | --- | --- | --- |
| 計算グラフ | 固定 | 固定かつDense | 入力依存で一部を実行 |
| 情報の流れ | 局所演算の出力が入力依存 | 接続重みが入力依存 | 重みと実行経路が入力依存 |
| 例 | 通常のCNN | Transformer | Sparse Attention、MoE、MoD |

> [!NOTE]
> **CNNの動的要素:** 厳密には、CNNの活性値も入力に依存し、ReLUによってゼロになる成分も入力ごとに変わる。
> SENet（Squeeze-and-Excitation Networks）などは、入力依存のチャネル重み付けも導入する。
> 標準Attentionの特徴は、固定された全結合計算の上で、トークン対ごとの重みを入力から直接計算する点にある。

このような入力依存の情報配分と条件付き計算は、現代のAIモデルが文脈へ適応するための重要な仕組みである。

## Attention：空間内のミクロな動的枝刈り

### 全結合からの選択的遮断

Self-Attentionは、形式的にはすべてのトークン間の全結合グラフを考える。シーケンス長 $n$ のとき、 $n \times n$ の接続が存在する計算だ。数え上げれば、そのすべてが評価される。

Softmaxを通過した後の重みは、一部の接続に偏ることが多い。**大きな重みを持つ接続が一部だけ**のとき、残りは数値としては存在しても、出力への影響は小さい。これは、全結合グラフから「重要でない辺を切り落とす」操作と見なせる。

```txt
全結合グラフ（潜在的な接続）:
Token1 ------ Token2
  |    \      /  |
  |     \    /   |
  |      \  /    |
Token3 ------ Token4

Attention適用後（太線 = 高重み, 細線 = 低重み）:
Token1 ====== Token2
  |              |
  |              |
  ·              ·
Token3        Token4
（Token1-Token4 間の接続は実質的に遮断）
```

### 幾何学的解釈：内積による参照範囲の制限

[第6回](06.md)で見たように、Attention scoreは Query と Key の内積（またはコサイン類似度）で計算される。

$$\text{score}(q_i, k_j) = \frac{q_i^\top k_j}{\sqrt{d_k}}$$

内積は、**方向の近さとノルム**の両方で決まる。同じQueryに対して各Keyのノルムがそろっていれば、内積が大きいほど角度が小さく、ベクトルは「似た方向を向いている」。

Softmaxは、このスコアを確率分布に変換する。重みを決めるのはスコアの差であり、最大のスコアより大きく下回るトークンの重みはほぼ0になる。「参照すべき方向」以外の寄与を弱める**視界の制限**と解釈できるのは、そのためである。

> [!NOTE]
> **天体観測メタファーとの接続:** [第6回](06.md)で導入した天体観測メタファーでは、Queryは「望遠鏡のフィルター」、Keyは「星の輝き」だった。フィルター（Query）が特定の波長に設定されているとき、その波長を放つ星（Key）だけが見える。他の星は存在するが、観測者には見えない ≒ Attention重みが低い。

### 情報的剪定としてのAttention：計算は省かない

「剪定」と聞けば、切り落とした枝が消えることを想像する。従来の剪定（Pruning）は、ニューラルネットワークの重みやニューロンを恒久的に削除する**計算的剪定**であり（[LeCun et al., 1990](#ref-lecun1990)）、切り落とした部分は実際に計算されなくなる。

しかし、標準Attention（Scaled Dot-Product Attention）はそうではない。これは**情報的剪定**であり、重要な違いがある。

- **計算自体は省略しない**：すべてのトークン間で内積を計算し（O(n²)）、Softmaxを適用する。この意味で密（Dense）な計算である。
- **情報流を重み付ける**：Softmaxによって、一部の接続の重みが小さくなり、「実質的に寄与が小さい」状態になる。しかし、計算は行われる。

| 種類 | 計算の省略 | 情報の重み付け | 動的性 | 例 |
| --- | --- | --- | --- | --- |
| **従来の剪定** | ○（計算を省く） | △（削除or保持） | 静的 | 構造化Pruning（実効速度は実装依存） |
| **標準Attention** | ✗（全計算） | ○（Softmax重み） | 動的 | Transformer |
| **Sparse Attention** | ○（Top-K等） | ○（重み付け） | 動的または静的 | Top-K Attention, Local Attention, Block-sparse Attention |

> [!IMPORTANT]
> **「剪定」という用語の注意**：本資料では教育的メタファーとして「Attention=動的剪定」と表現しているが、厳密には標準Attentionは**計算を省いていない**。真の計算削減を行うのは、Sparse Attention（Top-K Attention、Local Attention、Block Sparse Attention等）やMoEである。

この視点から見ると、Attentionは「どの情報源（Key-Value）に**重みを割り当てるか**」を、入力ごとに最適化する**動的な資源配分機構**と理解できる。ただし、「資源」は計算時間ではなく、情報の伝播における「影響力」である。

### MoEへの接続

この「入力依存の選択」を計算経路の選択へ拡張した例が、次項で扱うMixture of Experts（MoE）である。

- **標準Attention:** トークン間の各**接続へどれだけ重みを与えるか**
- **MoE:** モデル全体のどの**パラメータ領域**を使うか

両者とも入力依存の選択を行うが、標準Attentionは全接続を計算し、MoEは選ばれなかったExpertの計算を省けるという違いがある。

## Mixture of Experts (MoE)：マクロな部分空間スイッチング

### MoEの基本構造（復習）

Attentionが切り落とすのはトークン間の接続だった。MoEが切り落とすのは、それより一段大きな単位、モデル自体のどの部分を使うかである。

[第13回](13.md)で導入したMixture of Experts（MoE）は、複数の「専門家」（Expert）ネットワークを用意し、入力に応じて一部の専門家だけを活性化するアーキテクチャである（[Shazeer et al., 2017](#ref-shazeer2017)）。

```txt
入力 x
   ↓
ルーター g(x)  ← 「どのExpertを使うか」を決定
   ↓
[Expert_1, Expert_2, ..., Expert_N]
   ↓（Top-K選択）
活性化されたExpertのみが計算される
   ↓
重み付き和 → 出力
```

例えば、フィードフォワード層を8つのExpertに置き換え、上位2つだけを活性化するTop-2 routingでは、この層について次が成り立つ：

- **パラメータ総数:** Expert 1つ分の約8倍
- **計算量:** Expert 1つ分の約2倍。8つすべてを使う場合の約 $2/8 = 1/4$
- **結果:** 容量のわりに計算が軽い層

### すべてのパラメータの使用 vs 必要な部分の活性化

Denseモデル（MoEでないモデル）は、どんな入力に対しても**すべてのパラメータ**を使う。

MoEは、入力に関連する部分的な知識（Expert）だけを活性化する。これは「必要な近傍だけを探索する」方式であり、[第13回](13.md)で扱ったkNNとの構造的類似性がある。

次の表では、 $N$ 個のExpertのうち $K$ 個を使うMoEと、同じ総パラメータ数のDenseモデルを比べる。

| 比較軸 | Denseモデル | MoE |
| --- | --- | --- |
| 活性化パラメータ | 全体 | 一部（Top-K） |
| 方針 | 全パラメータの使用 | 必要な部分の選択 |
| 計算量（Expert 1つ分を単位とする） | 約 $N$ | 約 $K$ （ $K < N$ ） |
| 総パラメータ数（同上） | $N$ | $N$ |

### ルーティングとしての動的剪定

MoEのルーター（どのExpertを使うかを決める機構）は、典型的には以下のように実装される：

$$g_i(x) = \text{softmax}(\mathbf{W}_g \mathbf{x})_i$$

$$\text{output} = \sum_{i \in \text{TopK}(g(x))} g_i(x) \cdot \text{Expert}_i(x)$$

ここで、 $\mathbf{W}_g$ の各行ベクトルは、各Expertの「ゲートベクトル」と解釈できる。ルーティングは、入力ベクトルとゲートベクトルの内積が大きいExpertを選ぶ操作である。

これは、Attentionと同じ構造である：

| 機構 | Query | Key | Value | 選択方式 |
| --- | --- | --- | --- | --- |
| Attention | $\mathbf{q}_i$ | $\mathbf{k}_j$ | $\mathbf{v}_j$ | Softmax + 加重和 |
| MoE | $\mathbf{x}$ | $\mathbf{W}_g$ の行 | Expert関数 | TopK + 加重和 |

> [!NOTE]
> **MoEとkNNの類似性:** ルーティングは「入力に最も近い（内積が大きい）Expertを選ぶ」という意味で、kNNの変種と見なせる。高次元空間での近傍探索問題として、MoEを理解することもできる。

### 部分空間スイッチングとしてのMoE（仮説的解釈）

MoEの一つの**解釈的仮説**として、各Expertが高次元空間の中で**異なる部分空間を担当**しているという見方がある。これは理想化されたモデルであり、実際の学習済みモデルで厳密に成り立つとは限らないが、直感的理解には有用である。

高次元表現空間 $\mathbb{R}^d$ において、各Expertが主に活性化される領域が存在すると考える：

```txt
高次元空間の分割（概念図、理想化）:

      ┌─────────────┐
      │  Expert 3   │ ← 主に言語的ニュアンス関連で活性化
      │   (領域3)    │
      └─────────────┘
     ╱              ╲
 ┌──────┐        ┌──────┐
 │Expert│        │Expert│
 │  1   │        │  2   │
 │(数学)│        │(コード)│
 └──────┘        └──────┘
```

> [!CAUTION]
> **理想と現実のギャップ**：
>
> - **完全な直交分離は稀**：実際のMoEでは、Expertの担当領域は部分的に重なる。完全に直交した部分空間に分離されるわけではない。
> - **共有専門性の存在**：複数のExpertが共通の知識を持つことも多い（例：すべてのExpertが基本的な言語理解を共有）。
> - **学習条件依存**：Expert間の分化の程度は、補助損失（Load Balancing Loss）、学習率、データ分布、モデルサイズなどに強く依存する。
> - **測定の困難**：「Expert間の直交性」を定量的に測定する方法自体が研究課題である。
>
> 多言語翻訳のMoEでは、復号側のExpertの選ばれ方が言語によって少しずつ異なり、近い言語どうしでは似ると報告されている（[Kudugunta et al., 2021](#ref-kudugunta2021)）。これは担当の偏りを示すが、「直交部分空間への分離」を示すものではない。

### より現実的なMoE解釈

直交分割という理想像は前提にしない。実用的には、MoEの各Expertは以下のように理解される方が安全である：

- **専門化の傾向**：各Expertは特定のデータパターンや入力分布の部分領域に対して、他のExpertより処理の精度が高くなる傾向がある。
- **部分的重なり**：Expert間で完全に独立ではなく、基礎的な処理は共有し、高度な処理で分化する。
- **動的協調**：複数のExpertが協調して一つの入力を処理する（Top-K routing）。

### MoEの課題：ルーティング崩壊（Routing Collapse）

MoEの実装における主要な課題の一つが、**ルーティング崩壊**（Routing Collapse / Expert Collapse）である。

**何が起きるか**：
すべて（または大多数）のトークンが**同じExpertに集中**し、他のExpertがほとんど使われなくなる現象。

```txt
理想的なMoE（均等な負荷分散）:
Expert1: ████ (25%)
Expert2: ████ (25%)
Expert3: ████ (25%)
Expert4: ████ (25%)

ルーティング崩壊後:
Expert1: ████████████████████████ (90%)
Expert2: ■ (3%)
Expert3: ■ (3%)
Expert4: ██ (4%)
```

**問題点**：

- MoEの利点（容量の拡大、専門化）が失われる
- 実質的に「小さなDenseモデル」になる
- 大部分のパラメータが未使用のまま

**幾何学的解釈**：
ルーターによる入力空間の分割が偏り、一部のExpertの担当領域が大部分を占める状態と見なせる。偏るのはExpertの使われ方であり、表現そのものが低次元につぶれる「次元崩壊」とは別の現象である。

#### 対策：Load Balancing Loss（負荷分散損失）

ルーティング崩壊を防ぐため、**Load Balancing Loss**が訓練時に追加される。Switch Transformer（[Fedus et al., 2022](#ref-fedus2022)）では、以下のような補助損失が導入される：

$$\mathcal{L} _{\text{balance}} = \alpha \cdot N _{\text{experts}} \cdot \sum _{i=1}^{N _{\text{experts}}} f _i \cdot p _i$$

**記号の定義**（論文や解説により記号と概念の対応が入れ替わることがあるため注意）：

- $f_i$ : Expert $i$ に実際に割り当てられたトークンの割合（**load** - 実測値）
- $p_i$ : Expert $i$ へのルーティング確率の平均（**importance** - 期待値）
- $N_{\text{experts}}$ : Expert数
- $\alpha$ : バランス係数

> [!NOTE]
> **用語について**：Shazeer et al. (2017) は、ルーティングの重みの合計をimportance、割り当てられたトークン数にあたる量をloadと呼び分けている。文献によって記号は異なるので、「確率」と「割当て数」のどちらを指すかを確認する必要がある。

**仕組み**：

- 特定のExpertに負荷が集中すると、そのExpertの $f_i \cdot p_i$ が大きくなる
- この項を損失に加えることで、集中に対してペナルティを与える
- 訓練中に、負荷を分散させる方向へルーターが学習される

> [!NOTE]
> この式は、Switch Transformerの補助損失と同じ形である。 $f_i$ はトークンの割当て先を数えた値なので微分できず、勾配は $p_i$ を通じて流れる。Top-1 routingでの定義なので、一つのトークンを複数のExpertに割り当てる場合は、 $f_i$ の数え方を決め直す必要がある。Shazeer et al. (2017) の元の設計では、importanceとloadのばらつきを別々の損失で抑えていた（[Shazeer et al., 2017](#ref-shazeer2017)）。

**幾何学的解釈**：
Load Balancing Lossは、入力空間の分割を均等化するよう促す**正則化**である。各Expertの担当領域に入るトークン数がそろう方向へ、ルーターを導く。

#### 他の対策

- **Capacity Factor**：各Expertが受け入れるトークン数に上限を設ける。Switch Transformerでは、上限を超えたトークンはExpertで処理されず、残差接続を通ってそのまま次の層へ進む（[Fedus et al., 2022](#ref-fedus2022)）。係数を大きくすると、あふれは減るが、計算とメモリの無駄が増える。
- **Expert Choice Routing**（[Zhou et al., 2022](#ref-zhou2022)）：トークンがExpertを選ぶのではなく、ExpertがトークンをTop-K選択する。
- **Shared Expert**：すべての入力に対して常に活性化する共通Expertを設ける（[Dai et al., 2024](#ref-dai2024)）。共通知識の重複を防ぎつつ、専門化を促進。Shared Expertは負荷分散の直接的な手段ではないが、専門Expertの役割を明確化する効果がある。

#### 実装ノートとの接続

本資料の実装ノートセクション（後述）で提示した[MoEの簡略実装](#moeの簡略実装)には、Load Balancing Lossが**含まれていない**。これは教育目的の簡略化である。

実際のMoEの学習では、負荷分散の方法が訓練の安定性と性能を左右する。負荷分散機構なしで訓練すると、**ルーティング崩壊が発生しやすく**、実運用規模では何らかの負荷分散機構（補助損失、ルーターバイアス調整、Capacity Factor等）が**重要**となる。

> [!NOTE]
> **負荷分散の多様性**：Load Balancing Lossは代表的な手法だが、唯一の解ではない。ルーター設計、初期化、Top-Kの選び方、Capacity Factorの調整などでも負荷分散に影響する。例えば、補助損失の代わりに、Expertごとのバイアスを負荷に応じて調整する手法がある（[He et al., 2024](#ref-he2024)）。補助損失の勾配が、本来の学習を妨げるのを避けるためである。

## スパース性（疎性）の幾何学：条件依存の有効性

### 高次元空間の「空虚さ」

ここまでの剪定は、いずれも「関係の薄い部分は捨てても構わない」という判断に支えられていた。この判断が成り立つ条件を確認する。

[第2回](02.md)と[第13回](13.md)で繰り返し述べてきたように、高次元空間ではランダムベクトル同士が**ほぼ直交**する。

$d$ 次元単位球面上で一様ランダムに選んだ2つのベクトル $\mathbf{u}, \mathbf{v}$ の内積は、 $d \to \infty$ で平均0、分散 $1/d$ に集中する：

$$\mathbb{E}[\mathbf{u}^\top \mathbf{v}] = 0, \quad \text{Var}[\mathbf{u}^\top \mathbf{v}] = \frac{1}{d}$$

つまり、一様ランダムに選んだ方向どうしは、ほとんどの場合ほぼ直交する。有限個のデータ点で高次元空間を埋め尽くすこともできないので、 **空間のほとんどは「空」** である。ただし、これはランダムなベクトルの性質であり、学習された表現の方向が互いに無関係だという意味ではない。

### スパース化の有効性：条件依存

入力ごとに必要な情報が一部の特徴に限られるなら、残りを計算に含める利点は小さい。直交性だけからスパース化の利点は導けないが、**特定の条件下では**有効になりうる：

> [!NOTE]
> **スパース化が有効となる条件（例）**：
>
> - データが実際には低次元多様体上に存在する（内在次元 << アンビエント次元）
> - 無関係な次元が独立なノイズとして振る舞う
> - タスクが特定の部分空間に関連する特徴のみを要求する
> - 表現空間が過剰に大きく、冗長性が高い

これらの条件下では、無関係な次元を計算に含めることは、ノイズを増やすことに等しくなりうる。

### SNR観点の例示モデル（概念的理解のための簡略化）

以下は教育的な概念式であり、厳密な証明や一般的な定理ではないことに注意されたい。

ある**強く理想化された**モデルを考える：

- 意味のある信号が $k$ 次元に存在
- 残りの $(d - k)$ 次元が**独立な**平均0のノイズ
- 各次元の信号とノイズが**加法的に分離可能**
- 各次元の**分散が等しい**（または同程度のオーダー）

この理想化された設定下では、信号対雑音比（SNR）は概念的に以下のオーダーとなる：

$$\text{SNR} \sim \frac{\text{信号次元}}{\text{ノイズ次元}} \sim \frac{k}{d-k}$$

（ここで $\sim$ はオーダーの意味であり、厳密な等式ではない）

$d$ が大きく $k$ が固定なら、SNRは悪化する傾向がある。したがって、このモデルが成り立つ特定の条件下では、無関係な次元を計算から除外することが情報の純度を高める可能性がある。

> [!CAUTION]
> 上記のSNRモデルは以下の強い仮定に基づいており、一般には成り立たない：
>
> - 信号とノイズが明確に分離可能
> - ノイズが独立同分布
> - 各次元の寄与が加法的
>
> 実際のデータでは、「何が信号で何がノイズか」はタスク、学習、分布に依存し、事前には分からない。また、Dense表現が全次元の微細な相関を捉えて性能向上する場合もある。

### Dense表現が有利な場合

ここまでの議論だけを読めば、スパース化が常に有利とは限らない。Dense表現が有利な状況として：

| 状況 | 理由 |
| --- | --- |
| **タスクが全次元の相関を要求** | 微細な相関情報を捉えるには全次元が必要 |
| **スパース化によるルーティング崩壊** | MoEで特定Expertに負荷集中し、容量不足 |
| **表現力の不足** | 過度なスパース化で必要な情報まで失う |
| **学習の不安定性** | スパースな勾配による学習困難 |
| **データが真に高次元** | 内在次元がアンビエント次元に近い場合 |

> [!IMPORTANT]
> **スパース化の位置づけ**：本資料の議論は「高次元空間でスパース化が有効となる**条件**を理解する」ことが目的であり、「スパース化が常に優れている」という主張ではない。Dense vs Sparseの選択は、データ、タスク、モデル、計算資源などの文脈に依存する。

## 効率化技術の体系化（LoRA, MoD）

AttentionとMoE以外にも、Transformerを効率化する手法は多数ある。
ただし、すべてを「動的剪定」という一つの軸にまとめることはできない。
ここでは、更新空間の制約と入力依存のルーティングを区別して整理する。

### LoRA (Low-Rank Adaptation)：更新ランクの削減

ファインチューニングのたびに $d \times d$ の重み行列をまるごと更新するのは、パラメータ数・メモリの面でコストが大きい。**LoRA**（[Hu et al., 2021](#ref-hu2021)）は、この更新自体を低ランクに制限することで対処する。重み行列の**低ランク分解**を学習する手法である。

元の重み行列 $W \in \mathbb{R}^{d \times d}$ を更新する代わりに、低ランク行列 $BA$ を学習する：

$$W' = W + BA, \quad B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times d}, \quad r \ll d$$

幾何学的には、重みの更新を**低ランク行列の集合に制約**している。
これは入力に応じて計算経路を変える動的剪定ではなく、学習するパラメータの自由度を静的に制限する手法である。

### MoD (Mixture of Depths)：深さ方向の剪定

LoRAは、学習時に定める静的な制約である。
これに対して、**MoD**（[Raposo et al., 2024](#ref-raposo2024)）は、MoEと同様に入力依存のルーティングを行い、各トークンが通過する**層の数を動的に変える**設計である。

```txt
標準Transformer:
すべてのトークンが全層を通過
Token1: L1 → L2 → L3 → L4
Token2: L1 → L2 → L3 → L4
Token3: L1 → L2 → L3 → L4

MoD:
トークンごとに通過する層が異なる
Token1: L1 → L2 → skip → L4  （L3をスキップ）
Token2: L1 → L2 → L3 → L4    （全層通過）
Token3: L1 → skip → skip → L4 （L2, L3をスキップ）
```

幾何学的には、トークンの「変換の深さ」を剪定している。各ブロックで処理するトークンの数はあらかじめ決めておき、どのトークンを処理するかを学習したルーターが選ぶ。選ばれなかったトークンは、残差接続を通ってそのまま次へ進む。

### 共通の観点で整理する

これらの手法は、次のように異なる効率化機構として整理できる：

| 手法 | 主な機構 | 入力依存の経路選択 | 主に削減するもの |
| --- | --- | --- | --- |
| **標準Attention** | 情報流の重み付け | なし | 削減なし（Dense計算） |
| **Sparse Attention** | 接続の選択 | 設計による | Attention計算 |
| **MoE** | Expertのルーティング | あり | トークン当たりのパラメータ計算 |
| **LoRA** | 更新の低ランク制約 | なし | 学習パラメータと学習時メモリ |
| **MoD** | 層のルーティング | あり | トークン当たりの層計算 |

共通するのは効率化という目的であり、計算経路と学習自由度のどちらを変えるかは手法ごとに異なる。

## まとめ：選択的処理と効率化の分類

本Appendixで扱った手法は、いずれもTransformerの情報処理や実行効率に関係するが、すべてが動的剪定なのではない。
入力に応じて「何を計算しないか」を決めるという定義に当てはまる中心例は、MoEとMoD、および入力依存パターンを使うSparse Attentionである。

- **標準Attention:** 全接続を計算したうえで、情報流を入力依存に重み付け
- **Sparse Attention:** 計算自体を省略し、重要な接続のみ処理
- **MoE:** 無関係なExpertを活性化せず、必要な部分領域のみ計算
- **MoD:** トークンごとに通過する層を選択
- **LoRA:** 学習する更新を低ランクに静的制約

したがって、「選択的処理」は共通の見方として役立つ一方、実際に省かれる資源と選択の動的性は分けて評価する必要がある。

| 概念 | 定義 | 本Appendixでの役割 |
| --- | --- | --- |
| **情報的剪定** | 重み付けによる寄与の調整（計算は省かない） | 標準Attentionの解釈 |
| **計算的剪定** | 計算自体の省略 | Sparse Attention、MoE、MoDの解釈 |
| **部分空間スイッチング** | 入力に応じた部分空間の選択（仮説的） | MoEの一つの幾何学的解釈 |
| **スパース性の条件依存的有効性** | 特定条件下でのノイズ除去効果 | 剪定の情報理論的根拠（条件つき） |
| **静的な構造制約** | 更新ランクの制限 | LoRAの解釈 |
| **抽象化** | 情報を捨ててエッセンスを抽出 | 知能の一側面としての剪定 |

### 重要な注意点

1. **「剪定」という用語の二義性**：情報的剪定（重み付け）と計算的剪定（省略）は異なる概念。標準Attentionは前者。
2. **条件依存性**：「スパース化が常に有効」ではなく、データ、タスク、モデルに依存。Dense表現が有利な場合もある。
3. **理想化と現実**：MoEの「直交部分空間」仮説は理想化されたモデル。実際は部分的重なりや共有専門性が存在。
4. **ルーティング崩壊**：MoEでは特定Expertへの集中が問題となりやすく、Load Balancing Loss等の負荷分散機構が重要。ただし、ルーター設計や初期化などでも影響を受ける。
5. **用語の確認**：負荷分散の式では、実際の割当て数（load）と、ルーティング確率（importance）を区別する。

**本Appendixが達成すること**：AttentionとMoEを「選択的処理」という共通原理で理解する／効率化技術（LoRA, MoD）を共通の観点で整理する／高次元空間の性質とスパース化の関係を直感的に把握する。本資料は「正解」を示すものではなく「見方」を提供するものであり、この視点が有用かどうかは読者が扱う問題、データ、モデルに依存する。

**本編との接続：**

| 講義回 | 接続点 |
| --- | --- |
| [第6回](06.md)（Attention） | 情報流の重み付けとして再解釈 |
| [第13回](13.md)（MoE） | 計算的剪定として再解釈 |
| [第2回](02.md)（高次元の直交性） | スパース性の条件依存的根拠 |
| [第3回](03.md)（球面） | 正規化と角度計算の幾何学 |
| [Appendix 7](appendix.7.md)（推論高速化） | GQA、FlashAttention、KVキャッシュ |

### 次のステップ

入力依存の選択という観点は、Retrieval-Augmented Generationにおける外部知識の取得先選択にも接続できる。
ただし、検索、モデル内ルーティング、アライメントは目的関数も実装も異なり、すべてを同じ「高次元空間からの射影」とみなすのは教育的な比喩にとどまる。

## 実装ノート：動的剪定を実装する

### Attentionの計算パターン比較

> [!WARNING]
> **教育目的のコード**：以下の`topk_reweighting_attention`は、「情報的剪定（重み付け）」と「計算的剪定（省略）」の違いを示すための教育的実装である。実際には以下の理由で実用的でない：
>
> 1. **全体のスコア行列を計算**している（O(n²)の計算は省略されていない）
> 2. **ゼロ行列を作ってscatter**する実装は、メモリ効率が悪い
> 3. 真のSparse Attentionには、専用のカーネル（CUDA実装）やCSR等のスパースデータ構造が必要
>
> 本コードの目的は「Top-K選択の概念」を示すことであり、性能改善ではない。

<details>
<summary>コード例: appendix3_topk_reweighting_attention.py</summary>

```appendix3_topk_reweighting_attention.py
import torch


def standard_attention(Q, K, V):
    """標準的なAttention（密な計算、O(n²)メモリ）"""
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k**0.5)
    attention_weights = torch.softmax(scores, dim=-1)  # O(n^2) のメモリ
    output = torch.matmul(attention_weights, V)
    return output


def topk_reweighting_attention(Q, K, V, k=10):
    """Top-Kによる情報的重み付け（教育目的の概念実装）

    注意：このコードは計算を省略していない（全スコアを計算している）。
    真の計算的剪定には、スコア計算自体をスキップする必要がある。
    """
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k**0.5)  # ← 全計算（省略なし）

    # Top-K選択（各クエリについて上位k個のキーのみ保持）
    topk_scores, topk_indices = torch.topk(scores, k=k, dim=-1)

    # スパース行列を構築（実際にはより効率的な実装が必要）
    sparse_weights = torch.zeros_like(scores)  # ← ゼロ行列作成（非効率）
    sparse_weights.scatter_(-1, topk_indices, torch.softmax(topk_scores, dim=-1))

    output = torch.matmul(sparse_weights, V)
    return output


# 使用例
torch.manual_seed(0)
batch_size, num_heads, seq_len, d_k = 2, 8, 512, 64
Q = torch.randn(batch_size, num_heads, seq_len, d_k)
K = torch.randn(batch_size, num_heads, seq_len, d_k)
V = torch.randn(batch_size, num_heads, seq_len, d_k)

out_dense = standard_attention(Q, K, V)
out_topk = topk_reweighting_attention(Q, K, V, k=32)
out_all = topk_reweighting_attention(Q, K, V, k=seq_len)

print(f"残す接続の割合: {32 / seq_len:.1%}")
print(f"標準Attentionとの相対誤差 (k=32): {(out_topk - out_dense).norm() / out_dense.norm():.2f}")
print(f"kを系列長にすると一致: {torch.allclose(out_all, out_dense, atol=1e-5)}")
```

</details>

### MoEの簡略実装

ルーティングとTop-K選択の骨格だけを取り出すと、以下のようになる。このコードは全トークンを全Expertに通してからマスクするので、計算は減らない。実際のMoEは、割り当てられたトークンだけをExpertに渡して計算を省く。

<details>
<summary>コード例: appendix3_simple_moe.py</summary>

```appendix3_simple_moe.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleMoE(nn.Module):
    """教育目的のMoE実装"""

    def __init__(self, d_model, num_experts=8, top_k=2, expert_hidden=2048):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

        # ルーター
        self.router = nn.Linear(d_model, num_experts)

        # Experts（簡単なFFN）
        self.experts = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d_model, expert_hidden), nn.ReLU(), nn.Linear(expert_hidden, d_model))
                for _ in range(num_experts)
            ]
        )

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        batch_size, seq_len, d_model = x.shape

        # ルーティング
        router_logits = self.router(x)  # [batch, seq_len, num_experts]
        router_probs = F.softmax(router_logits, dim=-1)

        # Top-K選択
        topk_probs, topk_indices = torch.topk(router_probs, k=self.top_k, dim=-1)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)  # 再正規化

        # Expert計算（簡略化: バッチ処理を省略）
        output = torch.zeros_like(x)
        for i in range(self.top_k):
            expert_idx = topk_indices[..., i]  # [batch, seq_len]
            expert_weight = topk_probs[..., i].unsqueeze(-1)  # [batch, seq_len, 1]

            # 選ばれたトークンの出力だけを足す（全トークンを計算しているので、計算は減らない）
            for e in range(self.num_experts):
                mask = (expert_idx == e).unsqueeze(-1)  # [batch, seq_len, 1]
                expert_out = self.experts[e](x)
                output += expert_out * expert_weight * mask

        return output


# 使用例
moe = SimpleMoE(d_model=512, num_experts=8, top_k=2)
x = torch.randn(2, 10, 512)  # [batch=2, seq_len=10, d_model=512]
out = moe(x)
print(f"Input shape: {x.shape}, Output shape: {out.shape}")
```

</details>

> [!CAUTION]
> 上記は概念理解のための簡略実装である。実際のMoE（Mixtral, Switch Transformerなど）は、負荷分散、Expert collapse対策、効率的なバッチ処理など、多くの工夫が加えられている。実装には Hugging Face Transformers など、検証済みのライブラリを使用することを推奨する。

> [!TIP]
> 読了後に、[理解度チェック](./appendix.3/quiz)で要点を確認できる。
> このページで登場した用語は、[キーワード集](/series/keywords#appendix-3-動的剪定の幾何学-柔軟な回路がもたらす知能)でも確認できる。

## 参考文献

### Transformer と Attention

- <a id="ref-vaswani2017"></a>Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS 2017*. arXiv: [1706.03762](https://arxiv.org/abs/1706.03762)
    - Transformerの原論文。本Appendixで扱う効率化手法（MoE、LoRA等）の対象となるアーキテクチャの一次文献。

### Pruning（剪定）

- <a id="ref-lecun1990"></a>LeCun, Y., Denker, J. S., & Solla, S. A. (1990). Optimal Brain Damage. *NeurIPS 1989*. [https://proceedings.neurips.cc/paper/1989/hash/6c9882bbac1c7093bd25041881277658-Abstract.html](https://proceedings.neurips.cc/paper/1989/hash/6c9882bbac1c7093bd25041881277658-Abstract.html)
    - ニューラルネットワークの剪定の古典的論文。構造化pruningの場合は実効速度向上が見込めるが、非構造化pruningでは実装次第で速度向上が限定的な場合もある。

### Mixture of Experts (MoE)

- <a id="ref-shazeer2017"></a>Shazeer, N., et al. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. *ICLR 2017*. arXiv: [1701.06538](https://arxiv.org/abs/1701.06538)
    - 現代的MoEの基礎となった論文。
- <a id="ref-fedus2022"></a>Fedus, W., Zoph, B., & Shazeer, N. (2022). Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. *Journal of Machine Learning Research*, 23(120), 1–39. arXiv: [2101.03961](https://arxiv.org/abs/2101.03961) (2021)
    - Top-1 routingによるさらなるスパース化。
- <a id="ref-dai2024"></a>Dai, D., et al. (2024). DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. *ACL 2024*, 1280–1297. arXiv: [2401.06066](https://arxiv.org/abs/2401.06066)
    - 細粒度Expert + 共有Expertの設計。
- <a id="ref-kudugunta2021"></a>Kudugunta, S., et al. (2021). Beyond Distillation: Task-level Mixture-of-Experts for Efficient Inference. *Findings of EMNLP 2021*. arXiv: [2110.03742](https://arxiv.org/abs/2110.03742)
    - タスク単位でExpertを選ぶMoE。言語ごとのExpertの選ばれ方を分析。
- <a id="ref-zhou2022"></a>Zhou, Y., et al. (2022). Mixture-of-Experts with Expert Choice Routing. *NeurIPS 2022*. arXiv: [2202.09368](https://arxiv.org/abs/2202.09368)
    - Expert Choice Routing（ExpertがトークンをTop-K選択）の提案。ルーティング崩壊への対策の一つ。
- <a id="ref-he2024"></a>He, X., et al. (2024). Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts. arXiv: [2408.15664](https://arxiv.org/abs/2408.15664)
    - 補助損失を使わず、Expertごとのバイアスの調整で負荷を分散する手法の提案。

### 効率化手法

- <a id="ref-hu2021"></a>Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR 2022*. arXiv: [2106.09685](https://arxiv.org/abs/2106.09685)
    - 低ランク適応によるパラメータ効率的ファインチューニング。
- <a id="ref-raposo2024"></a>Raposo, D., Ritter, S., Richards, B., Lillicrap, T., Conway, P. W., & Santoro, A. (2024). Mixture-of-Depths: Dynamically Allocating Compute in Transformer-Based Language Models. arXiv: [2404.02258](https://arxiv.org/abs/2404.02258)
    - 深さ方向の動的剪定。
