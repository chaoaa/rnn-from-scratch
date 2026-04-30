# RNN from Scratch

从零实现循环神经网络（RNN）语言模型，基于《动手学深度学习》第 8 章。

## 项目内容

| 文件 | 说明 |
|---|---|
| `rnn_scratch_local.py` | **手写版**：不依赖 `nn.RNN`，完全手动实现参数、前向传播、梯度裁剪、SGD |
| `rnn_concise_local.py` | **简洁版**：使用 PyTorch 官方 `nn.RNN` / `nn.Module` / `torch.optim` |

两个文件均包含详细的逐行中文注释（学术语言 + 通俗解释 + 张量形状说明）。

## 模型结构

```
字符索引序列 [B, T]
    → one-hot 编码 [T, B, V]
    → Elman RNN（tanh 激活）[T, B, H]
    → 线性层 [T×B, V]
    → 每个时间步对词表的 logit 得分
```

- **任务**：字符级语言模型（Character-level Language Model）
- **数据集**：H.G. Wells《时间机器》（~170KB 英文文本，训练时自动下载）
- **训练目标**：最小化交叉熵损失（等价于最大化序列似然）
- **评估指标**：困惑度（Perplexity，PPL）

## 两版对比

| 模块 | 手写版 | 简洁版 |
|---|---|---|
| RNN 计算 | 手动 `for` 循环矩阵乘 | `nn.RNN` 官方封装 |
| 参数管理 | 手动 `list` | `nn.Module` 自动管理 |
| 优化器 | 手写 SGD | `torch.optim.SGD` |
| 隐藏层维度 | 512 | 256 |
| 随机种子 | 无 | `seed=42` |

## 快速开始

```bash
# 克隆仓库
git clone https://github.com/YOUR_USERNAME/rnn-from-scratch.git
cd rnn-from-scratch

# 安装依赖（仅需 PyTorch）
pip install torch

# 运行手写版
python rnn_scratch_local.py

# 运行简洁版
python rnn_concise_local.py
```

数据集会在首次运行时自动下载到 `./data/` 目录。

## 超参数

```python
BATCH_SIZE  = 32    # 小批量大小
NUM_STEPS   = 35    # 序列长度（BPTT 截断长度）
NUM_HIDDENS = 512   # 隐藏层维度（手写版）/ 256（简洁版）
NUM_EPOCHS  = 500   # 训练轮数
LR          = 1.0   # 学习率
```

## 参考资料

- [动手学深度学习（D2L）第 8 章](https://zh.d2l.ai/chapter_recurrent-neural-networks/)
