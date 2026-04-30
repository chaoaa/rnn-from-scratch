# ==============================================================================
# 简洁版 RNN 语言模型（使用 PyTorch 高级 API）
#
# 【学术定位】
#   本文件是 rnn_scratch_local.py 的"简洁实现"对照版。
#   核心区别：用 PyTorch 官方的 nn.RNN / nn.Module / torch.optim 替代手写实现，
#   从而将精力集中于模型架构和训练流程的理解，而非底层矩阵运算细节。
#   数据处理、词表、迭代器与手写版完全相同，方便逐节对比。
#
# 【与手写版（rnn_scratch_local.py）的核心区别速查】
#   ┌──────────────────┬─────────────────────┬─────────────────────┐
#   │ 模块             │ 手写版               │ 简洁版（本文件）     │
#   ├──────────────────┼─────────────────────┼─────────────────────┤
#   │ RNN 计算         │ 手动 for 循环矩阵乘  │ nn.RNN（官方封装）   │
#   │ 模型接口         │ RNNModelScratch 类  │ nn.Module 子类       │
#   │ 参数管理         │ 手动 list           │ nn.Module 自动管理   │
#   │ 优化器           │ 手写 SGD 函数       │ torch.optim.SGD      │
#   │ 梯度清零         │ param.grad.zero_()  │ optimizer.zero_grad()│
#   │ 训练/推断模式    │ 无区分              │ net.train()/eval()   │
#   │ 随机种子         │ 无                  │ random.seed + manual │
#   │ 下载容错         │ 单 URL              │ 多 URL 轮询          │
#   └──────────────────┴─────────────────────┴─────────────────────┘
#
# 【通俗理解】
#   手写版是"从零造一辆车"，让你明白引擎原理；
#   简洁版是"用成品零件组装车"，让你专注整体结构，实际工程中都用这种方式。
# ==============================================================================

# ── 标准库导入 ────────────────────────────────────────────────────────────────
import math           # 计算 exp（困惑度需要）
import os             # 文件/目录操作
import random         # 随机数（数据采样、随机种子）
import re             # 正则表达式（文本清洗）
import time           # 计时（统计训练速度）
import urllib.request # HTTP 文件下载
from collections import Counter  # 统计词频

# ── 第三方库导入 ───────────────────────────────────────────────────────────────
import torch
from torch import nn                     # 神经网络模块（RNN、Linear、Loss 等）
from torch.nn import functional as F    # 函数式 API（one_hot 等无参数操作）


# ==============================================================================
# 1. 基础配置（超参数 & 运行环境）
# ==============================================================================
#
# 【学术说明】
#   超参数（Hyperparameters）是训练前人工指定的、不通过梯度更新的配置项。
# 【通俗说明】
#   整个实验的"旋钮"，提前设定好，训练过程中不变。

# 数据集下载地址列表（提供多个备用 URL，提高下载成功率）
# 【通俗】网络不稳定时，第一个下不了就自动试第二个，有容错保障。
DATA_URLS = [
    "https://d2l-data.s3-accelerate.amazonaws.com/timemachine.txt",   # HTTPS（优先）
    "http://d2l-data.s3-accelerate.amazonaws.com/timemachine.txt",    # HTTP（备用）
]

DATA_DIR  = "./data"                                 # 本地存放数据的目录
DATA_PATH = os.path.join(DATA_DIR, "timemachine.txt")  # 数据文件完整路径

# ── 训练超参数 ─────────────────────────────────────────────────────────────────

# BATCH_SIZE：小批量大小（Mini-batch size）
# 【学术】每次梯度更新时并行处理的独立序列条数，影响梯度方差和显存占用。
# 【通俗】每次"喂给"模型 32 条序列，然后更新一次参数。
BATCH_SIZE = 32

# NUM_STEPS：时间步数 / 序列长度（Truncated BPTT length）
# 【学术】BPTT 截断长度，决定模型一次最多向前看多少个字符的上下文。
# 【通俗】每条训练样本包含 35 个字符，模型看这 35 步来学习规律。
NUM_STEPS = 35

# NUM_HIDDENS：隐藏层维度（Hidden state dimension）
# 【学术】RNN 隐状态向量 h_t ∈ R^{H} 的维度，决定模型的"记忆容量"。
# 【通俗】网络"大脑"里神经元的数量，这里是 256（比手写版的 512 少一半，更快）。
NUM_HIDDENS = 256

# NUM_EPOCHS：训练轮数（Number of training epochs）
# 【通俗】把所有数据从头到尾学 500 遍。
NUM_EPOCHS = 500

# LR：学习率（Learning rate η）
# 【学术】梯度下降步长，控制每次参数更新的幅度：θ ← θ - η · ∇L。
# 【通俗】每次调整参数时"迈多大步"，1.0 比较大，需要配合梯度裁剪使用。
LR = 1.0

# USE_RANDOM_ITER：采样策略开关
# 【学术】False → 顺序分区（支持跨 batch 传递隐状态，捕获长程依赖）。
# 【通俗】False 表示按书的顺序学，前后 batch 的内容是连续的。
USE_RANDOM_ITER = False

# DEVICE：计算设备（GPU 优先，无 GPU 回退 CPU）
# 【通俗】有显卡就用显卡加速，没有就用 CPU 慢慢跑。
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 2. 下载并读取《Time Machine》数据集
# ==============================================================================

def download_time_machine():
    """
    【学术】从远端获取语料文件并缓存至本地；支持多 URL 轮询容错。
    【通俗】下载英文小说到本地，如果已经下过就跳过；下载失败时自动换备用地址重试。

    输入：无（使用全局常量 DATA_URLS、DATA_DIR、DATA_PATH）
    输出：str，本地文件路径，例如 "./data/timemachine.txt"
    """
    # 【通俗】如果 data 文件夹不存在就新建，exist_ok=True 表示已有也不报错。
    os.makedirs(DATA_DIR, exist_ok=True)

    # 【通俗】已经下载过就直接返回，不重复下载。
    if os.path.exists(DATA_PATH):
        print(f"数据文件已存在：{DATA_PATH}")
        return DATA_PATH

    # 【学术】多 URL 容错策略：依次尝试列表中的每个地址，成功即返回，全部失败才抛错。
    # 【通俗】逐个试下载地址，像备用线路一样，哪条通就走哪条。
    last_error = None

    for url in DATA_URLS:
        try:
            print(f"正在下载数据集：{url}")
            # urllib.request.urlretrieve：发 HTTP 请求，把文件保存到本地 DATA_PATH
            urllib.request.urlretrieve(url, DATA_PATH)
            print(f"下载完成：{DATA_PATH}")
            return DATA_PATH
        except Exception as e:
            # 记录错误，继续尝试下一个 URL
            last_error = e
            print(f"下载失败，尝试下一个地址。错误：{e}")

    # 所有 URL 都失败了，抛出异常终止程序
    raise RuntimeError(f"所有下载地址都失败了。最后错误：{last_error}")


def read_time_machine():
    """
    【学术】对原始语料执行规范化（Normalization）：去除非字母字符并统一小写，
           压缩词表规模，降低数据噪声。
    【通俗】读取小说文字，把标点、数字全换成空格，然后全部变小写字母，
           这样 'The' 和 'the' 就视为同一个词了。

    输入：无（调用 download_time_machine 获取文件）
    输出：list[str]，清洗后的文本行列表
           例：['the time traveller for so it will be convenient',
                'to speak of him was expounding a recondite matter', ...]
    """
    download_time_machine()  # 确保文件已下载

    # 读取原始文本，得到行列表（含换行符）
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # 【学术】列表推导 + 正则替换 + strip + lower 三步完成规范化。
    # 【通俗】对每行文字：非字母→空格 → 去首尾空格 → 全部小写。
    return [re.sub("[^A-Za-z]+", " ", line).strip().lower() for line in lines]


# ==============================================================================
# 3. 词表（Vocabulary）
# ==============================================================================
#
# 【学术说明】
#   词表建立离散符号空间 V 到整数索引 {0,...,|V|-1} 的双向映射，
#   是文本→张量的关键桥梁。字符级词表规模约 28（26字母 + 空格 + <unk>）。
# 【通俗说明】
#   给每个字符编一个号码（类似字典），方便后面把文字变成数字让网络处理。

class Vocab:
    def __init__(self, tokens=None, min_freq=0, reserved_tokens=None):
        """
        【学术】构建词表：统计频次、降序排列、过滤低频词、建立双向映射。
        【通俗】数每个字符出现了多少次，按热门程度排序后，给每个字符编号。

        参数（输入）：
            tokens         : list[list[str]]，二维 token 序列
                             例：[['t','h','e',' '], ['t','i','m','e'], ...]
            min_freq       : int，过滤出现次数少于此值的 token（默认 0，不过滤）
            reserved_tokens: list[str]，需要预留固定位置的特殊 token
        """
        if tokens is None:
            tokens = []
        if reserved_tokens is None:
            reserved_tokens = []

        # 统计 token 频次，得到 Counter 字典，例如 {'e': 8973, 't': 7654, ...}
        counter = count_corpus(tokens)

        # 【学术】按频次降序排列，使高频 token 获得较小索引（工程惯例）。
        # 【通俗】把字符按"出现次数多→少"排成一列。
        # self.token_freqs 例：[('e', 8973), ('t', 7654), (' ', 6124), ...]
        self.token_freqs = sorted(counter.items(), key=lambda x: x[1], reverse=True)

        # 【通俗】先放一个"未知字符"占位，编号 0；再放保留 token。
        # self.idx_to_token 初始：['<unk>']
        self.idx_to_token = ["<unk>"] + reserved_tokens

        # 【通俗】把上面的列表反向做成字典，方便"给字符查号码"。
        # self.token_to_idx 初始：{'<unk>': 0}
        self.token_to_idx = {
            token: idx for idx, token in enumerate(self.idx_to_token)
        }

        # 【通俗】把频次够高的字符逐个加进词表，已有的或太少见的跳过。
        for token, freq in self.token_freqs:
            if freq < min_freq:
                break  # 降序排列，遇到低频即后面全低频，提前退出

            if token not in self.token_to_idx:
                self.idx_to_token.append(token)
                self.token_to_idx[token] = len(self.idx_to_token) - 1

        # 构建完成后：
        #   self.idx_to_token : ['<unk>', ' ', 'e', 't', 'a', 'o', ...]，长度 ≈ 28
        #   self.token_to_idx : {' ': 1, 'e': 2, 't': 3, ...}

    def __len__(self):
        """
        输出：int，词表大小 |V|，例如 28
        """
        return len(self.idx_to_token)

    def __getitem__(self, tokens):
        """
        【学术】token → 整数索引的映射（词表正向查询）；未登录词返回 <unk>=0。
        【通俗】给字符"查号码"，查不到的返回 0（<unk>）。

        输入：tokens，str 或 list[str]
               例：'e'  或  ['t', 'h', 'e']
        输出：int 或 list[int]
               例：2   或  [3, 4, 2]
        """
        if not isinstance(tokens, (list, tuple)):
            return self.token_to_idx.get(tokens, self.token_to_idx["<unk>"])
        return [self.__getitem__(token) for token in tokens]

    def to_tokens(self, indices):
        """
        【学术】整数索引 → token 的逆映射（词表逆向查询）。
        【通俗】把数字翻译回字符，是 __getitem__ 的反操作。

        输入：indices，int 或 list[int]
               例：2   或  [3, 4, 2]
        输出：str 或 list[str]
               例：'e'  或  ['t', 'h', 'e']
        """
        if not isinstance(indices, (list, tuple)):
            return self.idx_to_token[indices]
        return [self.idx_to_token[index] for index in indices]


def count_corpus(tokens):
    """
    【学术】统计 token 频次分布，支持一维和二维输入（二维自动展平）。
    【通俗】数每个字符出现多少次；如果传进来的是"行的列表"，先拍平再数。

    输入：tokens，list[str] 或 list[list[str]]
           一维：['t', 'h', 'e', ' ', ...]
           二维：[['t','h','e'], [' ','t','i','m','e'], ...]
    输出：Counter，例如 Counter({'e': 8973, ' ': 6124, 't': 7654, ...})
    """
    if len(tokens) == 0:
        return Counter()

    # 如果是二维列表（每行是字符列表），先展平为一维
    if isinstance(tokens[0], list):
        tokens = [token for line in tokens for token in line]

    return Counter(tokens)


# ==============================================================================
# 4. 文本转 corpus 和 vocab（Tokenization & Corpus Construction）
# ==============================================================================
#
# 【学术说明】
#   字符级 tokenization：以单个字符为最小语义单元，词表约 28，但序列较长。
# 【通俗说明】
#   把文字切成单个字母/空格，然后用词表把每个字符换成数字，
#   最终得到一条超长的数字序列（corpus）。

def tokenize(lines, token="word"):
    """
    【学术】对文本行列表执行指定粒度的 tokenization（分词）。
    【通俗】把每行文字切成小块：词级按空格切，字符级按单个字符切。

    输入：
        lines : list[str]，清洗后的文本行，例如 ['the time traveller', ...]
        token : str，'word' 或 'char'
    输出：
        list[list[str]]
        字符级：[['t','h','e',' ','t','i','m','e',...], ...]
        词级  ：[['the','time','traveller'], ...]
    """
    if token == "word":
        return [line.split() for line in lines]

    if token == "char":
        return [list(line) for line in lines]

    raise ValueError("token 必须是 'word' 或 'char'")


def load_corpus_time_machine(max_tokens=-1):
    """
    【学术】构建字符级整数索引语料（corpus）与对应词表（vocab）。
    【通俗】把整本书变成一条超长的数字序列（每个数字代表一个字符），
           同时记录数字和字符的对应关系（词表）。

    输入：
        max_tokens : int，截取的最大 token 数；-1 表示使用全部语料
    输出：
        corpus : list[int]，整数索引序列
                 例（前 10 位）：[3, 4, 2, 1, 3, 9, 8, 2, 1, 3]
                 对应字符       ：['t','h','e',' ','t','i','m','e',' ','t']
        vocab  : Vocab，词表对象（|V| ≈ 28）
    """
    lines = read_time_machine()             # 读取并清洗文本 → list[str]
    tokens = tokenize(lines, token="char")  # 字符级分词 → list[list[str]]
    vocab = Vocab(tokens)                   # 构建词表

    # 【通俗】把二维字符列表展平，然后用词表把每个字符换成数字，得到一条长序列。
    corpus = [vocab[token] for line in tokens for token in line]

    # 截断：只保留前 max_tokens 个字符（训练时传入 10000）
    if max_tokens > 0:
        corpus = corpus[:max_tokens]

    return corpus, vocab


# ==============================================================================
# 5. 语言模型数据迭代器（Sequence Data Iterators）
# ==============================================================================
#
# 【学术说明】
#   语言模型训练目标：最大化条件概率 P(x_t | x_{t-1}, ..., x_1)。
#   训练样本对：X = [x_1,...,x_T]，Y = [x_2,...,x_{T+1}]（Y 是 X 右移一位）。
# 【通俗说明】
#   把长序列切成一段一段喂给模型：
#   输入 X：[t, h, e, ' ', t, i, m, e, ...]（35个字符）
#   目标 Y：[h, e, ' ', t, i, m, e, ' ', ...]（同样35个，整体右移一位）
#   模型看 X 猜 Y，从而学会"猜下一个字符"。

def seq_data_iter_random(corpus, batch_size, num_steps):
    """
    【学术】随机采样：子序列起点随机，各 batch 间无序，相邻 batch 隐状态不连续。
    【通俗】随机从书里翻到某页开始读 35 个字符，每次 batch 之间没有前后联系，
           所以每个 batch 都要重新清零"记忆"。

    输入：
        corpus     : list[int]，整数索引序列，长度 N
        batch_size : int，小批量大小，例如 32
        num_steps  : int，时间步数，例如 35
    输出（生成器 yield）：
        X : torch.Tensor，形状 [batch_size, num_steps]，例如 [32, 35]
        Y : torch.Tensor，形状 [batch_size, num_steps]，例如 [32, 35]（X 右移一位）
    """
    # 【通俗】随机跳过开头 0~34 个字符，让每轮训练的起点不一样，增加多样性。
    corpus = corpus[random.randint(0, num_steps - 1):]

    # 【通俗】数出能切出多少段（每段 35 个字符），减1是因为目标序列要多取一位。
    num_subseqs = (len(corpus) - 1) // num_steps

    # 所有子序列的起始索引，例如 [0, 35, 70, 105, ...]
    initial_indices = list(range(0, num_subseqs * num_steps, num_steps))
    random.shuffle(initial_indices)  # 随机打乱起点顺序

    def data(pos):
        # 从 pos 位置取 num_steps 个字符
        return corpus[pos: pos + num_steps]

    num_batches = num_subseqs // batch_size  # 能凑出多少个完整 batch

    for i in range(0, batch_size * num_batches, batch_size):
        batch_indices = initial_indices[i: i + batch_size]  # 取本 batch 的起点列表

        # X 是从 j 开始，Y 是从 j+1 开始（右移一位，即"下一个字符"）
        # X, Y 形状：[batch_size, num_steps] = [32, 35]
        X = [data(j) for j in batch_indices]
        Y = [data(j + 1) for j in batch_indices]

        yield torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)


def seq_data_iter_sequential(corpus, batch_size, num_steps):
    """
    【学术】顺序分区：将语料均分为 batch_size 条并行序列，
           相邻 batch 在原语料中连续，支持跨 batch 传递隐状态。
    【通俗】把书从头到尾分成 32 份，每份按顺序读，前后 batch 内容连续，
           可以把"记忆"传递下去，让模型学到更长的上下文关联。

    输入/输出：同 seq_data_iter_random，
        X, Y 形状均为 [batch_size, num_steps] = [32, 35]
    """
    # 随机偏移使每轮起点不同
    offset = random.randint(0, num_steps)

    # 计算对齐到 batch_size 整数倍的有效 token 数（截断尾部）
    num_tokens = ((len(corpus) - offset - 1) // batch_size) * batch_size

    # 构造输入/目标一维张量
    # Xs 形状：[num_tokens]
    Xs = torch.tensor(corpus[offset: offset + num_tokens], dtype=torch.long)
    Ys = torch.tensor(corpus[offset + 1: offset + 1 + num_tokens], dtype=torch.long)

    # 【学术】Reshape 为 [batch_size, num_tokens//batch_size]，
    #   相当于把语料"折叠"成 batch_size 行并行序列。
    # 【通俗】把长序列折叠成 32 行，每行从头读到尾，就像把一条长纸带对折 32 次。
    # Xs, Ys 形状：[32, num_tokens//32]
    Xs = Xs.reshape(batch_size, -1)
    Ys = Ys.reshape(batch_size, -1)

    num_batches = Xs.shape[1] // num_steps  # 列方向能切出多少个窗口

    for i in range(0, num_steps * num_batches, num_steps):
        # 每次取列方向的 [i, i+num_steps) 窗口
        # X, Y 形状：[32, 35]
        X = Xs[:, i: i + num_steps]
        Y = Ys[:, i: i + num_steps]
        yield X, Y


class SeqDataLoader:
    """
    【学术】序列数据加载器：封装语料加载与迭代策略，实现 Python 迭代器协议。
    【通俗】数据管理员，知道用什么方式切数据，每次被遍历时就一个 batch 一个 batch 吐出来。
    """
    def __init__(self, batch_size, num_steps, use_random_iter=False, max_tokens=10000):
        self.corpus, self.vocab = load_corpus_time_machine(max_tokens)
        self.batch_size = batch_size
        self.num_steps = num_steps
        self.use_random_iter = use_random_iter

    def __iter__(self):
        """
        【通俗】决定用"随机采样"还是"顺序分区"来遍历数据。

        输出：generator，每次 next() 返回 (X, Y)，形状均为 [batch_size, num_steps]
        """
        if self.use_random_iter:
            return seq_data_iter_random(
                self.corpus, self.batch_size, self.num_steps
            )
        return seq_data_iter_sequential(
            self.corpus, self.batch_size, self.num_steps
        )


def load_data_time_machine(batch_size, num_steps, use_random_iter=False, max_tokens=10000):
    """
    【学术】工厂函数（Factory Function）：一键返回数据迭代器与词表。
    【通俗】对外的统一接口，一行代码拿到"数据集"和"词表"。

    输入：
        batch_size      : int，小批量大小（例如 32）
        num_steps       : int，时间步数（例如 35）
        use_random_iter : bool，采样策略（默认 False，顺序分区）
        max_tokens      : int，最大语料字符数（默认 10000）
    输出：
        data_iter : SeqDataLoader，可迭代数据加载器
        vocab     : Vocab，词表（|V| ≈ 28）
    """
    data_iter = SeqDataLoader(
        batch_size=batch_size,
        num_steps=num_steps,
        use_random_iter=use_random_iter,
        max_tokens=max_tokens
    )
    return data_iter, data_iter.vocab


# ==============================================================================
# 6. 简洁版 RNN 模型（Using PyTorch nn.RNN）
# ==============================================================================
#
# 【学术说明】
#   本节用 nn.Module 定义模型类，内部调用官方 nn.RNN 层处理时序计算，
#   再经 nn.Linear 输出每个 token 的 logit 得分。
#   与手写版的对比：
#     手写版：for 循环手动矩阵乘法（透明但繁琐）
#     简洁版：nn.RNN 一行完成所有时间步（高效、支持 GPU 优化、可扩展到 GRU/LSTM）
#
# 【通俗说明】
#   手写版像自己一步步推导乘法，简洁版像用科学计算器直接得结果；
#   结果一样，但简洁版可以利用 PyTorch 底层的 C++/CUDA 加速，速度更快。
#
# 【nn.RNN 内部的数学】（帮助你对应手写版）
#   h_t = tanh(x_t @ W_ih^T + b_ih + h_{t-1} @ W_hh^T + b_hh)
#   这和手写版的 H = tanh(X @ W_xh + H @ W_hh + b_h) 是等价的，
#   只是 PyTorch 把偏置拆成了输入侧和隐状态侧两个。

class RNNModel(nn.Module):
    """
    【学术】基于 nn.Module 封装的 RNN 语言模型，内含：
           ① nn.RNN（或可替换为 nn.GRU / nn.LSTM）处理时序依赖；
           ② nn.Linear 将隐状态投影到词表维度（输出 logit）。
           继承 nn.Module 后自动获得参数管理、.train()/.eval()、.to(device) 等功能。
    【通俗】这是用 PyTorch 官方工具搭建的 RNN 模型，相比手写版少写了很多代码，
           PyTorch 自动帮你管理参数、搬运数据到 GPU 等。
    """

    def __init__(self, rnn_layer, vocab_size):
        """
        【学术】构造函数：注册 rnn_layer 和 linear 作为子模块，
               PyTorch 会自动追踪它们的参数（无需手动 list）。
        【通俗】把 nn.RNN 和 nn.Linear 两个零件装进模型里。

        参数（输入）：
            rnn_layer  : nn.RNN（或 nn.GRU / nn.LSTM），已配置好 input_size 和 hidden_size
            vocab_size : int，词表大小 V，例如 28
        """
        # 【学术】必须调用父类 nn.Module 的 __init__，完成内部状态初始化。
        # 【通俗】先让 PyTorch 的"模型框架"初始化好，再往里装零件。
        super().__init__()

        # 保存 rnn 层：这是时序计算的核心
        # nn.RNN 内部已经包含了 W_xh, W_hh, b_h 等参数，无需手动创建
        self.rnn = rnn_layer

        self.vocab_size = vocab_size

        # 【学术】从 nn.RNN 对象中读取隐藏层维度 hidden_size（即 H）。
        # 【通俗】问一下 rnn_layer "你的隐藏层有多少个神经元"，存起来备用。
        self.num_hiddens = self.rnn.hidden_size

        # 【学术】根据 RNN 是单向还是双向，确定输出线性层的输入维度。
        #   单向 RNN：每个时间步隐状态维度为 H，线性层输入 H
        #   双向 RNN：前向和后向拼接，维度为 2H，线性层输入 2H
        # 【通俗】如果是普通 RNN（单向），线性层接 256 维；
        #         如果是双向 RNN，两个方向的输出拼在一起是 512 维。
        if not self.rnn.bidirectional:
            self.num_directions = 1
            # nn.Linear(in_features, out_features)：
            # 把 H=256 维隐状态映射到 V=28 维 logit
            # 形状变换：[*, 256] → [*, 28]
            self.linear = nn.Linear(self.num_hiddens, self.vocab_size)
        else:
            self.num_directions = 2
            # 双向时输入维度翻倍
            self.linear = nn.Linear(self.num_hiddens * 2, self.vocab_size)

    def forward(self, inputs, state):
        """
        【学术】模型前向传播（Forward Pass）：
               ① 将离散索引转为 one-hot 浮点张量；
               ② 经 nn.RNN 得到所有时间步的隐状态序列 Y；
               ③ 经 nn.Linear 得到 logit 输出。
        【通俗】模型接收字符索引，先变成 one-hot，再喂给 RNN 处理所有时间步，
               最后用线性层把隐状态换算成"每个字符的得分"。

        输入：
            inputs : torch.Tensor，形状 [batch_size, num_steps]，整数索引
                     例：[32, 35]，值在 [0, 27] 之间
            state  : torch.Tensor（RNN/GRU）或 tuple（LSTM）
                     RNN 时形状 [num_layers * num_directions, batch_size, num_hiddens]
                     例：[1, 32, 256]，单层单向 RNN 的初始隐状态
        输出：
            output : torch.Tensor，形状 [num_steps * batch_size, vocab_size]
                     例：[35*32, 28] = [1120, 28]，每个位置对 28 个字符的 logit 得分
            state  : torch.Tensor，形状 [1, batch_size, num_hiddens]，例如 [1, 32, 256]
                     更新后的隐状态（最后一个时间步的输出）
        """
        # ── 步骤①：one-hot 编码 ──────────────────────────────────────────────
        # 【学术】先转置（Transpose）使时间步维度在前，再做 one-hot 编码。
        # 【通俗】先把行列互换（让"时间步"排在最外层，方便 RNN 按步处理），
        #   然后把每个字符号码变成一个 V=28 维的向量（只有对应位置为 1）。
        #
        # inputs.T 形状：[num_steps, batch_size] = [35, 32]
        # F.one_hot(inputs.T.long(), self.vocab_size) 形状：[35, 32, 28]
        # 【注意】one_hot 默认输出 int64，需要转换为 float32 才能参与矩阵运算
        X = F.one_hot(inputs.T.long(), self.vocab_size)
        X = X.to(torch.float32)
        # X 形状：[num_steps, batch_size, vocab_size] = [35, 32, 28]

        # ── 步骤②：nn.RNN 前向计算 ───────────────────────────────────────────
        # 【学术】nn.RNN 内部自动展开所有时间步并执行：
        #   h_t = tanh(x_t @ W_ih.T + b_ih + h_{t-1} @ W_hh.T + b_hh)
        #   Y 包含所有时间步的隐状态，state 是最后一步的隐状态。
        # 【通俗】把 35 个字符依次喂给 RNN，它自动循环处理并记住上下文；
        #   Y 是每一步的"当前记忆"，state 是"最终记忆"（用于传给下一个 batch）。
        #
        # 输入：X 形状 [35, 32, 28]，state 形状 [1, 32, 256]
        # 输出：
        #   Y     形状 [num_steps, batch_size, num_hiddens] = [35, 32, 256]
        #   state 形状 [num_layers * num_directions, batch_size, num_hiddens] = [1, 32, 256]
        #
        # 【重要！】这里变量名叫 Y，但它不是"对下一字符的预测"，
        #   而是每个时间步的隐状态（hidden state）。
        #   真正的预测（logit）需要再经过 linear 层才能得到。
        Y, state = self.rnn(X, state)

        # ── 步骤③：线性层投影到词表维度 ─────────────────────────────────────
        # 【学术】将三维隐状态张量 reshape 为二维，再经线性层得到 logit。
        # 【通俗】把所有时间步的隐状态"堆叠"成一个大矩阵，然后用线性层
        #   把每行的 256 维隐状态变成 28 维的"字符得分"。
        #
        # Y.reshape((-1, Y.shape[-1]))：
        #   把 [35, 32, 256] 压成 [35*32, 256] = [1120, 256]
        #   -1 让 PyTorch 自动计算第 0 维（35*32=1120）
        # self.linear(...)：
        #   [1120, 256] × [256, 28] + [28] = [1120, 28]
        output = self.linear(Y.reshape((-1, Y.shape[-1])))
        # output 形状：[num_steps * batch_size, vocab_size] = [1120, 28]

        return output, state

    def begin_state(self, device, batch_size=1):
        """
        【学术】初始化 RNN 隐状态 h_0 = 0（RNN/GRU）或 (h_0, c_0) = (0, 0)（LSTM）。
               与手写版的区别：隐状态形状包含 num_layers 维度，支持多层 RNN。
        【通俗】每次开始处理新序列前，先把"记忆"清零。
               普通 RNN 有一个记忆矩阵；LSTM 有两个（短期记忆 h 和长期记忆 c）。

        输入：
            device     : torch.device，计算设备，确保张量和模型在同一设备
            batch_size : int，当前批量大小（训练时 32，推断时 1）
        输出（nn.RNN / nn.GRU 情况）：
            torch.Tensor，形状 [num_layers * num_directions, batch_size, num_hiddens]
            例：[1, 32, 256]，全零
        输出（nn.LSTM 情况）：
            tuple (h_0, c_0)，各自形状均为 [1, batch_size, num_hiddens]，全零
        """
        if not isinstance(self.rnn, nn.LSTM):
            # 【学术】nn.RNN 和 nn.GRU 的隐状态是单个张量。
            #   维度解释：
            #   - num_layers * num_directions：层数（本项目 1 层单向，所以是 1）
            #   - batch_size：并行处理的序列数
            #   - num_hiddens：每个序列的隐状态维度
            # 【通俗】创建一个 [1, 32, 256] 的全零张量作为初始"记忆"。
            return torch.zeros(
                (
                    self.num_directions * self.rnn.num_layers,  # 例：1
                    batch_size,                                  # 例：32
                    self.num_hiddens                             # 例：256
                ),
                device=device
            )
            # 返回形状：[1, 32, 256]

        # 【学术】LSTM 有两个隐状态：h_t（短期隐状态）和 c_t（单元状态/长期记忆），
        #   均初始化为零，以元组 (h_0, c_0) 形式返回。
        # 【通俗】LSTM 有两块"记忆板"，都初始化为零，所以返回一对张量。
        return (
            torch.zeros(
                (self.num_directions * self.rnn.num_layers, batch_size, self.num_hiddens),
                device=device
            ),
            torch.zeros(
                (self.num_directions * self.rnn.num_layers, batch_size, self.num_hiddens),
                device=device
            )
        )
        # 每个张量形状：[1, batch_size, num_hiddens]


# ==============================================================================
# 7. 文本生成（推断 / Inference）
# ==============================================================================
#
# 【学术说明】
#   推断阶段先对前缀进行 Warmup（预热），再以贪心解码（argmax）逐步生成新字符。
#   使用 net.eval() 切换到推断模式（禁用 Dropout、BatchNorm 等），
#   torch.no_grad() 禁止梯度计算以节省显存和加速。
# 【通俗说明】
#   给模型一个"开头"，它先把这段话读进去积累上下文（预热），
#   然后一个字母一个字母地往后猜，每次选得分最高的那个字母。

def predict(prefix, num_preds, net, vocab, device):
    """
    【学术】基于给定前缀进行字符级自回归文本生成，贪心解码。
    【通俗】给开头，模型接着续写 num_preds 个字符。

    输入：
        prefix    : str，前缀字符串，例如 "time traveller"
        num_preds : int，需要生成的新字符数，例如 50
        net       : RNNModel，已训练（或未训练）的模型
        vocab     : Vocab，词表
        device    : torch.device，计算设备
    输出：
        str，完整字符串（前缀 + 生成部分）
        例："time travellerhad been in the time machine"
    """
    # 【学术】切换到推断模式（Evaluation mode）：关闭 Dropout、BatchNorm 等训练专用行为。
    #   本项目模型中无 Dropout，但这是推断时的标准做法，养成好习惯。
    # 【通俗】告诉模型"现在不是训练，是测试"，某些只在训练时用的操作会被关掉。
    net.eval()

    # 初始化 batch_size=1 的隐状态（推断时一次生成一条文本）
    # state 形状：[1, 1, 256]（单层单向 RNN）
    state = net.begin_state(device=device, batch_size=1)

    # 把前缀的第一个字符转成索引放进输出列表
    # 例：prefix[0] = 't' → vocab['t'] = 3 → outputs = [3]
    outputs = [vocab[prefix[0]]]

    def get_input():
        """
        【学术】构造当前时间步输入张量：形状 [batch_size=1, num_steps=1]。
        【通俗】把上一步的输出（或当前字符）包装成模型能接受的张量。

        输出：torch.Tensor，形状 [1, 1]，例如 tensor([[3]])
        """
        return torch.tensor([[outputs[-1]]], device=device)

    # 【学术】torch.no_grad() 上下文：禁止构建计算图，节省内存，提升推断速度。
    # 【通俗】推断时不需要计算梯度，关掉梯度追踪可以省内存、跑得更快。
    with torch.no_grad():
        # ── 预热阶段（Warmup）：读入前缀，积累上下文 ──────────────────────────
        # 【通俗】把开头字符一个一个"读"给模型，让它的记忆里有前缀的信息，
        #   但这阶段我们直接告诉它真实字符（不让它"猜"），只是在更新记忆。
        for char in prefix[1:]:
            _, state = net(get_input(), state)  # 前向，只取 state，丢弃 logit
            outputs.append(vocab[char])          # 追加真实字符索引

        # ── 生成阶段：自回归生成新字符 ───────────────────────────────────────
        # 【学术】自回归（Autoregressive）：t 时刻的预测 token 作为 t+1 时刻的输入。
        # 【通俗】每次让模型猜一个字符，把这个字符作为下一步的输入，循环 50 次。
        for _ in range(num_preds):
            # net(get_input(), state) 输出：
            #   y     形状 [1, 28]（1个时间步，28个字符的 logit）
            #   state 更新后的隐状态 [1, 1, 256]
            y, state = net(get_input(), state)

            # 【学术】贪心解码（Greedy Decoding）：argmax 取 logit 最大的字符索引。
            # 【通俗】看哪个字符的得分最高，就选那个，把它的编号存起来。
            # y.argmax(dim=1)：在 28 个字符中找最高分，结果形状 [1]
            # .reshape(1) 后 int(...) 转为普通整数
            next_token = int(y.argmax(dim=1).reshape(1))
            outputs.append(next_token)

    # 把所有整数索引翻译回字符，拼成字符串返回
    # vocab.to_tokens(outputs) → ['t','h','e',...] → "the time..."
    return "".join(vocab.to_tokens(outputs))


# ==============================================================================
# 8. 梯度裁剪（Gradient Clipping）
# ==============================================================================
#
# 【学术说明】
#   RNN 的梯度在时间步间连乘，易发生梯度爆炸（Gradient Explosion）。
#   全局范数裁剪（Gradient Clipping by Norm）：
#     若 ||g|| > θ，则 g ← g × (θ / ||g||)
#   使更新步长受控，训练更稳定。
# 【通俗说明】
#   梯度突然变得很大时（像汽车突然踩油门），裁剪像安全限速器：
#   超速了就统一按比例"踩刹车"，保证每步更新不会跨太大。
#
# 【与手写版的区别】
#   手写版：params = net.params（手动维护的参数列表）
#   简洁版：params = [p for p in net.parameters() if p.requires_grad]
#           —— nn.Module 自动管理所有参数，通过 .parameters() 获取

def grad_clipping(net, theta):
    """
    【学术】对 nn.Module 所有可训练参数的梯度执行全局范数裁剪。
    【通俗】检查所有参数梯度的"总大小"，超过 theta 就等比例缩小所有梯度。

    输入：
        net   : nn.Module（RNNModel），通过 .parameters() 获取所有参数
        theta : float，梯度范数阈值（本项目使用 1.0）
    输出：无（原地修改 param.grad）
    """
    # 【学术】net.parameters() 遍历所有子模块（rnn 层、linear 层）的可训练参数。
    # 【通俗】把模型里所有"需要训练的参数"的梯度都收集起来。
    params = [p for p in net.parameters() if p.requires_grad]

    # 计算全局 L2 范数：||g|| = sqrt(Σ_i Σ_j g_{ij}²)
    # 【通俗】把所有参数梯度的每个数字平方，全部加起来，再开根号。
    norm = torch.sqrt(
        sum(torch.sum((p.grad ** 2)) for p in params if p.grad is not None)
    )

    # 超出阈值时等比例缩小（in-place 操作）
    if norm > theta:
        for param in params:
            if param.grad is not None:
                # param.grad[:] *= theta / norm
                # 例：norm=2.5，theta=1 → 所有梯度缩小为原来的 1/2.5 = 40%
                param.grad[:] *= theta / norm


# ==============================================================================
# 9. 训练工具（Training Utilities）
# ==============================================================================

class Accumulator:
    """
    【学术】通用标量累加器：在一个 epoch 内按 batch 累积统计量（如损失、token 数）。
    【通俗】"计数器盒子"，放了 n 个槽，一直往里加数，最后统计汇总。
    """
    def __init__(self, n):
        """输入：n，int，槽的数量，例如 2（损失总和 + token 总数）"""
        self.data = [0.0] * n

    def add(self, *args):
        """往各槽累加对应值，例如 add(loss_sum, num_tokens)"""
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def __getitem__(self, idx):
        """用下标取某个槽的当前累计值，例如 metric[0] 取损失总和"""
        return self.data[idx]


def detach_state(state):
    """
    【学术】将隐状态从当前计算图中分离（Detach），实现截断 BPTT
           （Truncated Backpropagation Through Time）。
           detach() 后的张量数值保持不变，但不再追踪梯度历史，
           防止梯度反向传播越过 batch 边界导致内存爆炸。
    【通俗】顺序分区时，把上一个 batch 的"记忆数值"传给下一个 batch，
           但不允许梯度追溯到上一个 batch——像"继承了记忆但不追责过去"。

    【与手写版的区别】
       手写版：把 detach 逻辑写在 train_epoch 内部（inline）
       简洁版：提取为独立函数，代码更整洁，且统一处理 RNN 和 LSTM 两种情况

    输入：
        state : torch.Tensor（RNN/GRU）或 tuple[Tensor]（LSTM）
                RNN  形状：[1, batch_size, num_hiddens]，例如 [1, 32, 256]
                LSTM 形状：tuple of two [1, 32, 256]
    输出：
        同 state 类型，但 detach 后的张量（不带梯度图）
    """
    if isinstance(state, tuple):
        # LSTM：(h, c) 两个张量都要 detach
        return tuple(s.detach() for s in state)

    # RNN / GRU：单个张量直接 detach
    return state.detach()


def train_epoch(net, train_iter, loss_fn, optimizer, device, use_random_iter):
    """
    【学术】执行单个训练 epoch：遍历所有 mini-batch，依次完成：
           前向传播 → 损失计算 → 梯度清零 → 反向传播 → 梯度裁剪 → 参数更新。
           最终返回本 epoch 的困惑度（Perplexity）和训练速度。
    【通俗】把所有数据过一遍：每个 batch 喂给网络、算损失、更新参数，
           最后统计这一轮的"困惑度"（越低越好）和速度。

    【与手写版的区别】
       手写版：optimizer = 手写 sgd 函数（param -= lr * grad / batch_size）
       简洁版：optimizer = torch.optim.SGD（官方优化器）
               → optimizer.zero_grad() 清零梯度
               → optimizer.step()      更新参数
               → 支持动量、权重衰减等扩展（手写版不支持）

    输入：
        net            : RNNModel，已移至 device 的模型
        train_iter     : SeqDataLoader，数据迭代器
        loss_fn        : nn.CrossEntropyLoss，损失函数
        optimizer      : torch.optim.SGD，优化器
        device         : torch.device，计算设备
        use_random_iter: bool，采样策略（影响隐状态是否跨 batch 传递）
    输出：
        perplexity : float，本 epoch 的困惑度（PPL = exp(平均交叉熵)）
        speed      : float，训练速度（tokens/sec）
    """
    # 【学术】切换到训练模式（Training mode）：启用 Dropout、BatchNorm 等训练专用层。
    # 【通俗】告诉模型"现在开始训练"，打开训练时才用的功能（本模型无 Dropout，但规范写法）。
    net.train()

    state = None               # 隐状态，第一个 batch 时初始化
    metric = Accumulator(2)    # metric[0]=损失×token数，metric[1]=token总数
    start_time = time.time()

    for X, Y in train_iter:
        # X 形状：[batch_size, num_steps] = [32, 35]，整数索引
        # Y 形状：[batch_size, num_steps] = [32, 35]，整数索引（X 右移一位）
        X = X.to(device)
        Y = Y.to(device)

        # ── 隐状态处理 ────────────────────────────────────────────────────────
        if state is None or use_random_iter:
            # 随机采样：每个 batch 重新初始化隐状态
            # state 形状：[1, batch_size, num_hiddens] = [1, 32, 256]
            state = net.begin_state(device=device, batch_size=X.shape[0])
        else:
            # 顺序分区：传递上一 batch 的隐状态，但截断梯度图
            state = detach_state(state)

        # ── 目标标签展平 ───────────────────────────────────────────────────────
        # 【学术】将 Y 转置并展平为 [num_steps * batch_size]，
        #   与 y_hat 的行维度对齐（y_hat 按时间步×batch 顺序排列）。
        # 【通俗】把目标矩阵先转置（行列互换）再拉成一条长向量，方便和预测结果对应。
        # Y.T   形状：[num_steps, batch_size] = [35, 32]
        # y     形状：[num_steps * batch_size] = [1120]
        y = Y.T.reshape(-1)

        # ── 前向传播 ───────────────────────────────────────────────────────────
        # net.forward(X, state) 内部：
        #   one_hot → [35, 32, 28]
        #   → nn.RNN → Y_hidden [35, 32, 256]
        #   → linear → output [1120, 28]
        # y_hat 形状：[1120, 28]（每行是对 28 个字符的 logit 得分）
        y_hat, state = net(X, state)

        # ── 损失计算 ───────────────────────────────────────────────────────────
        # 【学术】CrossEntropyLoss(logit, target)：
        #   内部对 logit 做 softmax 再取负对数，计算平均交叉熵。
        #   y_hat 形状 [1120, 28]（2D logit），y 形状 [1120]（目标类别索引）。
        # 【通俗】比较"模型预测的字符得分分布"和"真实字符"之间的差距，
        #   差距越小说明模型预测越准。
        # loss 是标量（scalar）
        loss = loss_fn(y_hat, y.long()).mean()

        # ── 梯度清零 ───────────────────────────────────────────────────────────
        # 【学术】PyTorch 默认梯度累积，必须在每次反向传播前手动清零。
        # 【通俗】把上一步的梯度擦掉，否则梯度会叠加导致错误更新。
        # 【与手写版的区别】手写版在 sgd() 里 param.grad.zero_()；
        #   简洁版用 optimizer.zero_grad() 统一清零所有参数的梯度。
        optimizer.zero_grad()

        # ── 反向传播 ───────────────────────────────────────────────────────────
        # 【学术】自动微分（Autograd）：从 loss 反向计算所有参数的梯度 ∂L/∂θ。
        # 【通俗】从损失出发，往回推算"每个参数该怎么改"，结果存在 param.grad 里。
        loss.backward()

        # ── 梯度裁剪 ───────────────────────────────────────────────────────────
        # 防止梯度爆炸，阈值 theta=1
        grad_clipping(net, theta=1)

        # ── 参数更新 ───────────────────────────────────────────────────────────
        # 【学术】调用优化器执行一步梯度下降：θ ← θ - η · ∂L/∂θ。
        # 【通俗】根据梯度指示的方向，把所有参数往损失减小的方向移动一小步。
        # 【与手写版的区别】手写版手动 param -= lr * param.grad / batch_size；
        #   简洁版只需一行 optimizer.step()，优化器内部处理所有参数。
        optimizer.step()

        # ── 累积统计量 ─────────────────────────────────────────────────────────
        # metric[0] += loss × token数（还原"损失总和"，因为 loss 是平均值）
        # metric[1] += token数（y.numel() = num_steps * batch_size = 1120）
        metric.add(loss * y.numel(), y.numel())

    # ── 计算本 epoch 指标 ──────────────────────────────────────────────────────
    # 【学术】困惑度（Perplexity）= exp(平均交叉熵)，衡量模型对数据的不确定程度。
    #   PPL 越低越好；PPL=1 表示完全确定（不可能），PPL≈28 表示等同于随机猜测。
    # 【通俗】PPL 越接近 1，说明模型预测越准；接近 28（词表大小）说明和瞎猜一样差。
    perplexity = math.exp(metric[0] / metric[1])

    # 训练速度：本 epoch 处理的总 token 数 / 耗时（秒）
    speed = metric[1] / (time.time() - start_time)

    return perplexity, speed


# ==============================================================================
# 10. 完整训练函数（Full Training Loop）
# ==============================================================================

def train(net, train_iter, vocab, lr, num_epochs, device, use_random_iter=False):
    """
    【学术】多轮训练循环，包含损失监控与文本生成定性评估。
    【通俗】让模型把所有数据学 num_epochs 遍，每 50 轮打印一次效果和生成样例。

    【与手写版的区别】
       手写版：updater = 手写 sgd 函数的包装
       简洁版：optimizer = torch.optim.SGD（官方 SGD，传入 net.parameters()）

    输入：
        net            : RNNModel，模型（已移至 device）
        train_iter     : SeqDataLoader，训练数据
        vocab          : Vocab，词表
        lr             : float，学习率，例如 1.0
        num_epochs     : int，训练总轮数，例如 500
        device         : torch.device，计算设备
        use_random_iter: bool，采样策略
    输出：无（参数原地更新，训练过程打印日志）
    """
    # 【学术】交叉熵损失，默认 reduction='mean'（对 batch 内所有位置取平均）。
    # 【通俗】定义"怎么衡量预测有多错"的函数。
    loss_fn = nn.CrossEntropyLoss()

    # 【学术】torch.optim.SGD：标准随机梯度下降优化器。
    #   net.parameters() 自动收集所有子模块（rnn, linear）的可训练参数。
    # 【通俗】用 PyTorch 的官方 SGD 优化器，不用手写更新公式，更简洁。
    # 【与手写版区别】手写版 sgd() 里手动遍历 params 更新；
    #   简洁版只需 optimizer.step() 一行，后续可轻松换成 Adam 等。
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)

    print(f"训练设备：{device}")
    print(f"词表大小：{len(vocab)}")
    print(f"隐藏单元数：{net.num_hiddens}")
    print(f"训练轮数：{num_epochs}")
    print("-" * 80)

    for epoch in range(num_epochs):
        ppl, speed = train_epoch(
            net=net,
            train_iter=train_iter,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
            use_random_iter=use_random_iter
        )

        # 每 50 轮（或第 1 轮）打印训练进度和生成效果
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(
                f"epoch {epoch + 1:4d}, "
                f"perplexity {ppl:8.2f}, "
                f"speed {speed:8.1f} tokens/sec"
            )
            # 生成 50 个字符，直观看模型当前质量
            print("生成示例 1:", predict("time traveller", 50, net, vocab, device))
            print("生成示例 2:", predict("traveller", 50, net, vocab, device))
            print("-" * 80)


# ==============================================================================
# 11. 主程序（Main Entry Point）
# ==============================================================================

def main():
    """
    【学术】程序主入口：串联随机种子固定、数据加载、nn.RNN 构建、模型封装、
           训练前评估与完整训练流程。
    【通俗】整个程序的"总指挥"，按顺序把各模块串起来跑一遍实验。
    """
    # ── 步骤①：固定随机种子（Reproducibility）───────────────────────────────
    # 【学术】固定随机种子使实验结果可复现（Reproducible）：
    #   相同种子 → 相同随机采样顺序 → 相同初始参数 → 相同训练结果。
    # 【通俗】把"骰子"固定住，让每次跑程序的结果一模一样，方便调试和对比。
    # 【与手写版区别】手写版没有设随机种子，每次结果略有差异；
    #   简洁版规范地设置了 Python random 和 PyTorch 两个种子。
    random.seed(42)         # 固定 Python 内置 random 模块的种子（影响数据采样）
    torch.manual_seed(42)   # 固定 PyTorch 张量随机数种子（影响参数初始化）

    # ── 步骤②：加载数据 ───────────────────────────────────────────────────────
    # train_iter : SeqDataLoader，每次迭代返回 (X, Y) 形状 [32, 35]
    # vocab      : Vocab，词表 |V| ≈ 28
    train_iter, vocab = load_data_time_machine(
        batch_size=BATCH_SIZE,
        num_steps=NUM_STEPS,
        use_random_iter=USE_RANDOM_ITER,
        max_tokens=10000
    )

    # ── 步骤③：创建 nn.RNN 层 ─────────────────────────────────────────────────
    # 【学术】nn.RNN 是 PyTorch 官方封装的 Elman RNN 层，参数说明：
    #   input_size  : 输入向量的维度（这里是 one-hot 向量维度 = vocab_size = V）
    #   hidden_size : 隐状态维度（即 NUM_HIDDENS = H = 256）
    #   内部自动创建 W_ih（V×H）、W_hh（H×H）、b_ih（H）、b_hh（H）四组参数
    #   总参数量 ≈ V×H + H×H + 2H = 28×256 + 256×256 + 512 ≈ 73,216
    # 【通俗】用一行代码创建整个 RNN 层，PyTorch 自动分配参数矩阵，不用自己写。
    rnn_layer = nn.RNN(
        input_size=len(vocab),   # 输入维度：one-hot 向量长度 V ≈ 28
        hidden_size=NUM_HIDDENS  # 隐藏层维度：256
    )
    # rnn_layer 内部参数：
    #   weight_ih_l0: [256, 28]（输入→隐藏）
    #   weight_hh_l0: [256, 256]（隐藏→隐藏，即循环权重）
    #   bias_ih_l0  : [256]
    #   bias_hh_l0  : [256]

    # ── 步骤④：封装成 RNNModel 并移至计算设备 ────────────────────────────────
    # 【学术】RNNModel 在 nn.RNN 之上添加 nn.Linear（H→V）输出层，
    #   .to(DEVICE) 将所有参数张量移动到指定设备（GPU/CPU）。
    # 【通俗】把 RNN 层包进 RNNModel，再加一个"输出头"（线性层把隐状态变成字符得分），
    #   然后整体搬到 GPU（或保留在 CPU）上运行。
    net = RNNModel(
        rnn_layer=rnn_layer,
        vocab_size=len(vocab)
    ).to(DEVICE)
    # net 包含：
    #   net.rnn    : nn.RNN（参数约 73K）
    #   net.linear : nn.Linear(256, 28)（参数 256×28+28 ≈ 7,196）
    # 总参数量 ≈ 80,412（约 8 万，比手写版的 29 万少，因为 NUM_HIDDENS=256 而非 512）

    # ── 步骤⑤：训练前生成（基准对比）───────────────────────────────────────────
    # 【通俗】训练前先让模型"乱写"一段，方便和训练后的效果对比。
    print("训练前生成：")
    print(predict("time traveller", 50, net, vocab, DEVICE))
    print("=" * 80)

    # ── 步骤⑥：完整训练 ───────────────────────────────────────────────────────
    train(
        net=net,
        train_iter=train_iter,
        vocab=vocab,
        lr=LR,                        # 学习率 1.0
        num_epochs=NUM_EPOCHS,        # 训练 500 轮
        device=DEVICE,
        use_random_iter=USE_RANDOM_ITER
    )


# 【通俗】Python 脚本的标准入口判断：直接运行这个文件时才执行 main()，
#         被其他文件 import 时不执行。
if __name__ == "__main__":
    main()
