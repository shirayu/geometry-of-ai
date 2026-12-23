import torch
import torch.nn as nn

conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)
conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
relu = nn.ReLU()

x = torch.randn(1, 3, 32, 32)  # どんな画像でも
x = relu(conv1(x))  # 常に conv1 が適用される
x = relu(conv2(x))  # 常に conv2 が適用される
# ... 入力に関わらず同じ経路
