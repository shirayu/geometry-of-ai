# bitsandbytes（4-bit/8-bit量子化）
import bitsandbytes as bnb
from gptqmodel import GPTQModel

in_features = 1024
out_features = 1024

# 実際に4-bitへ量子化されるのは、GPUへ移したとき
linear_4bit = bnb.nn.Linear4bit(in_features, out_features)

# GPTQModel（GPTQ量子化。開発が終了したAutoGPTQの後継）
# 引数は、GPTQで量子化済みのモデルの名前かパス
model = GPTQModel.load("model-gptq")

# llama.cpp（GGUF形式、CPU推論）
# コマンドライン: llama cli -m model.gguf -p "prompt"
