# ==============================================================================
# 从零实现循环神经网络（RNN）语言模型
#
# 【学术定义】
#   本项目实现了一个基于 Elman RNN 的字符级自回归语言模型（Character-level
#   Autoregressive Language Model）。模型在 Time Machine 语料上以最大似然估计
#   (MLE) 为目标，通过 BPTT（Backpropagation Through Time，沿时间的反向传播）
#   训练参数，并在推断阶段以贪心解码（greedy decoding）生成文本序列。
#
# 【通俗理解】
#   这个程序教一个神经网络看小说，学会"猜下一个字母是什么"。
#   就像你蒙住眼睛，根据前面看过的字母，猜下一个字母最可能是谁。
#   训练久了，模型就能连续猜出一段看起来像英文的句子。
# ==============================================================================

# ── 标准库导入 ────────────────────────────────────────────────────────────────
import math           # 用于计算 exp（困惑度需要）
import os             # 文件/目录操作
import random         # 随机数，用于数据采样
import re             # 正则表达式，用于文本清洗
import time           # 计时，用于统计训练速度
import urllib.request # HTTP 文件下载
from collections import Counter  # 统计词频

# ── 第三方库导入 ───────────────────────────────────────────────────────────────
import torch          # PyTorch 深度学习框架（张量 + 自动微分）
from torch import nn  # 神经网络模块（这里只用了 CrossEntropyLoss）


# ==============================================================================
# 1. 基础配置（超参数 Hyperparameters & 运行环境）
# ==============================================================================
#
# 【学术说明】
#   超参数是训练前人工设定的、不被梯度更新的参数，直接影响模型容量与训练动态。
#
# 【通俗说明】
#   相当于实验前先设好的"旋钮"，比如学多少轮、每次看多少字、隐藏层有多宽。

# 数据集下载地址（H.G. Wells 《时间机器》原文，约 170KB 英文文本）
DATA_URL = "http://d2l-data.s3-accelerate.amazonaws.com/timemachine.txt"

# 本地存放数据的目录
DATA_DIR = "./data"

# 最终的数据文件完整路径，例如 "./data/timemachine.txt"
DATA_PATH = os.path.join(DATA_DIR, "timemachine.txt")

# ── 训练超参数 ─────────────────────────────────────────────────────────────────

# BATCH_SIZE：小批量大小（Mini-batch size）
#   【学术】每次梯度更新时并行处理的独立序列条数，影响梯度估计方差与显存占用。
#   【通俗】每次"喂给"网络多少条训练样本，32 条一起学，然后更新一次参数。
BATCH_SIZE = 32

# NUM_STEPS：时间步数（Sequence length / Truncation length）
#   【学术】BPTT 截断长度，即每条训练序列的字符数。决定模型能"看回"多远的上下文。
#   【通俗】每条训练样本包含 35 个字符，模型一次最多往前看 35 步。
NUM_STEPS = 35

# NUM_HIDDENS：隐藏层维度（Hidden state dimension）
#   【学术】RNN 隐状态向量 h_t ∈ R^{num_hiddens} 的维度，决定模型的记忆容量与参数量。
#   【通俗】网络"大脑"里的神经元数量，越大记忆力越强，但也越慢越容易过拟合。
NUM_HIDDENS = 512

# NUM_EPOCHS：训练轮数（Number of training epochs）
#   【学术】模型遍历整个训练集的次数，每轮结束后在验证集评估（本项目无验证集）。
#   【通俗】把全部数据从头到尾学习 500 遍。
NUM_EPOCHS = 500

# LR：学习率（Learning rate）
#   【学术】梯度下降步长 η，控制每次参数更新的幅度：θ ← θ - η * ∇L。
#   【通俗】每次"纠正"参数时迈多大一步，1.0 相对较大，适合手写 SGD + 梯度裁剪。
LR = 1.0

# USE_RANDOM_ITER：是否使用随机采样迭代器
#   【学术】True → 随机采样（打破序列相关性，不传递隐状态）；
#           False → 顺序分区（保留长程依赖，跨 batch 传递隐状态）。
#   【通俗】False 表示按书的顺序一段一段学，这样前后文能衔接上。
USE_RANDOM_ITER = False

# DEVICE：计算设备（Computation device）
#   【学术】优先使用 CUDA GPU 以加速矩阵运算；无 GPU 时回退到 CPU。
#   【通俗】有显卡就用显卡（快很多），没有就用 CPU（慢但能跑）。
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 2. 下载和读取数据（Data Acquisition & Preprocessing）
# ==============================================================================

def download_time_machine():
    """
    【学术】从远程 URL 获取语料文件，并缓存至本地，避免重复网络请求。
    【通俗】下载一本英文小说到电脑上，如果已经下过就跳过。

    输入：无（使用全局常量 DATA_URL, DATA_DIR, DATA_PATH）
    输出：str，本地文件路径，例如 "./data/timemachine.txt"
    """
    # 【学术】创建目录，exist_ok=True 表示目录已存在时不报错。
    # 【通俗】如果 data 文件夹不存在就新建一个。
    os.makedirs(DATA_DIR, exist_ok=True)

    # 【学术】幂等性检查：文件已存在则直接返回路径，避免重复下载。
    # 【通俗】已经下载过了就不用再下了，直接告诉你文件在哪里。
    if os.path.exists(DATA_PATH):
        print(f"数据文件已存在：{DATA_PATH}")
        return DATA_PATH

    # 【学术】使用 urllib 发起 HTTP GET 请求，将响应流写入本地文件。
    # 【通俗】真正开始从网上把文件拖下来，存到本地。
    print("正在下载 Time Machine 数据集...")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    print(f"下载完成：{DATA_PATH}")
    return DATA_PATH


def read_time_machine():
    """
    【学术】对原始语料执行规范化（Normalization）预处理：
           ① 将所有非字母字符替换为空格（去除标点、数字等噪声）；
           ② 统一转换为小写字母（消除大小写歧义，压缩词表规模）。
    【通俗】读取小说文字，把标点、数字都换成空格，然后全部变成小写字母，
           这样 'The' 和 'the' 就算同一个词了，字母表也变小了。

    输入：无（调用 download_time_machine 获取文件）
    输出：list[str]，每个元素是清洗后的一行文本
           例如：['the time traveller for so it will be convenient',
                  'to speak of him was expounding a recondite matter', ...]
    """
    # 确保数据文件存在
    download_time_machine()

    # 【学术】以 UTF-8 编码读取原始文本，得到行列表。
    # 【通俗】把整本书按行读进来，每一行是一个字符串。
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # 【学术】列表推导式：对每行应用正则替换与 strip/lower 变换。
    #   re.sub("[^A-Za-z]+", " ", line)：将连续非字母字符替换为单个空格。
    #   .strip()：去除行首尾空白。
    #   .lower()：全部转小写。
    # 【通俗】对每一行文字：
    #   → 把不是英文字母的字符（标点、数字等）换成空格
    #   → 去掉行首行尾多余空格
    #   → 全部改成小写
    return [re.sub("[^A-Za-z]+", " ", line).strip().lower() for line in lines]


# ==============================================================================
# 3. 词表（Vocabulary）构建
# ==============================================================================
#
# 【学术说明】
#   词表（Vocabulary）建立了离散符号空间 V 到整数索引空间 {0,1,...,|V|-1} 的
#   双向映射，是将自然语言文本转换为神经网络可处理的整数张量的桥梁。
#
# 【通俗说明】
#   词表就像一本"字典"，给每个字符编一个号码。
#   例如：' '→0, 'a'→1, 'b'→2, ...
#   这样文字就能变成数字，计算机才能运算。

class Vocab:
    def __init__(self, tokens=None, min_freq=0, reserved_tokens=None):
        """
        【学术】构建词表：统计 token 频次，按频次降序排列，
               过滤低频词（< min_freq），并为特殊 token 保留固定索引。
        【通俗】数一数每个字符出现了多少次，出现多的排前面，然后给每个字符一个编号。

        参数（输入）：
            tokens         : list[list[str]]，二维 token 列表（每行是一个子列表）
                             例如：[['t','h','e',' ','t','i','m','e'], ['t','r','a','v'], ...]
            min_freq       : int，过滤掉出现次数少于此值的 token，默认 0（不过滤）
            reserved_tokens: list[str]，需要固定前置的特殊 token，如 ['<pad>', '<eos>']
        """
        # 容错处理：参数为 None 时替换为空列表
        if tokens is None:
            tokens = []
        if reserved_tokens is None:
            reserved_tokens = []

        # 【学术】统计语料中各 token 的出现频次，得到频次字典。
        # 【通俗】数一数每个字符出现了几次，例如 {'e': 8973, 't': 7654, ...}。
        counter = count_corpus(tokens)

        # 【学术】按频次降序排序，使高频 token 获得较小索引（实践中的常规做法）。
        # 【通俗】把字符按"热门程度"从高到低排成一列，最常见的排最前面。
        # self.token_freqs 例子：[('e', 8973), ('t', 7654), (' ', 6123), ...]
        self.token_freqs = sorted(counter.items(), key=lambda x: x[1], reverse=True)

        # 【学术】<unk>（Unknown token）固定为索引 0，用于处理推断时遇到的未登录词（OOV）。
        # 【通俗】先放一个"其他/未知"占位符，所有没见过的字符都映射到它。
        # self.idx_to_token 初始：['<unk>']
        self.idx_to_token = ["<unk>"] + reserved_tokens

        # 【学术】构建 token → 索引 的逆映射字典，查找复杂度 O(1)。
        # 【通俗】把上面的列表反过来做成字典，方便"给字符找号码"。
        # self.token_to_idx 初始：{'<unk>': 0}
        self.token_to_idx = {token: idx for idx, token in enumerate(self.idx_to_token)}

        # 【学术】遍历有序频次列表，将满足最小频次条件的 token 加入词表。
        #   由于已按频次降序排列，一旦遇到低于 min_freq 的 token 即可提前终止。
        # 【通俗】把每个字符依次加进词表，太少见的跳过，重复的也跳过。
        for token, freq in self.token_freqs:
            if freq < min_freq:   # 低频词截止（本项目 min_freq=0，不截断）
                break
            if token not in self.token_to_idx:  # 避免重复添加
                self.idx_to_token.append(token)
                self.token_to_idx[token] = len(self.idx_to_token) - 1

        # 构建完成后：
        #   self.idx_to_token : ['<unk>', ' ', 'e', 't', 'a', 'o', ...]，长度 = |V|
        #   self.token_to_idx : {' ': 1, 'e': 2, 't': 3, ...}

    def __len__(self):
        """
        【学术】返回词表基数 |V|（Vocabulary size）。
        【通俗】词表里一共有多少个不同的字符（含 <unk>）。

        输出：int，例如 28（26 个字母 + 空格 + <unk>）
        """
        return len(self.idx_to_token)

    def __getitem__(self, tokens):
        """
        【学术】将 token（或 token 列表）映射至对应的整数索引（词表查找）。
               未登录词返回 <unk> 的索引 0。
        【通俗】给字符"查号码"，查不到的返回 0（<unk>）。

        输入：tokens，单个字符 str，或字符列表 list[str]
               例如：'e'  或  ['t', 'h', 'e']
        输出：int 或 list[int]
               例如：2   或  [3, 4, 2]
        """
        if not isinstance(tokens, (list, tuple)):
            # 单个 token 查询；未知字符返回 <unk>=0
            return self.token_to_idx.get(tokens, self.token_to_idx["<unk>"])
        # 递归处理列表
        return [self.__getitem__(token) for token in tokens]

    def to_tokens(self, indices):
        """
        【学术】将整数索引（或索引列表）反映射回对应的 token（逆词表查找）。
        【通俗】把数字"翻译"回字符，是 __getitem__ 的反操作。

        输入：indices，单个 int 或 list[int]
               例如：2   或  [3, 4, 2]
        输出：str 或 list[str]
               例如：'e'  或  ['t', 'h', 'e']
        """
        if not isinstance(indices, (list, tuple)):
            return self.idx_to_token[indices]
        return [self.idx_to_token[index] for index in indices]


def count_corpus(tokens):
    """
    【学术】统计 token 序列的频次分布，返回 Counter 对象（即频次字典）。
           支持一维（flat list）与二维（list of lists）输入，二维输入会被自动展平。
    【通俗】数一数每个字符各出现了多少次。
           输入可以是一层列表，也可以是列表的列表（会先拍平再数）。

    输入：tokens，list[str] 或 list[list[str]]
           一维例：['t', 'h', 'e', ' ', 't', 'i', 'm', 'e']
           二维例：[['t','h','e'], [' ','t','i','m','e'], ...]
    输出：Counter，例如 Counter({'e': 8973, ' ': 6124, 't': 7654, ...})
    """
    if len(tokens) == 0:
        return Counter()

    # 【学术】若 tokens[0] 是列表，说明输入是二维结构，展平为一维后再统计。
    # 【通俗】如果传进来的是"行的列表"（每行是一个字符列表），先把所有行拼成一条长序列。
    if isinstance(tokens[0], list):
        # 列表展平（flatten）：把 [['a','b'],['c','d']] 变成 ['a','b','c','d']
        tokens = [token for line in tokens for token in line]

    # Counter 自动统计每个元素出现次数，返回类似字典的对象
    return Counter(tokens)


# ==============================================================================
# 4. 文本转 corpus 和 vocab（Tokenization & Corpus Construction）
# ==============================================================================
#
# 【学术说明】
#   Tokenization 是将原始文本切分为最小语义单元（token）的过程。
#   字符级（char-level）tokenization 以单个字符为 token，词表小但序列长；
#   词级（word-level）tokenization 以单词为 token，词表大但序列短。
#
# 【通俗说明】
#   "分词"就是决定把文字切成多小的块。
#   这里选字符级：每个字母/空格都是一个独立的单元，就像把句子拆成一个个积木。

def tokenize(lines, token="word"):
    """
    【学术】将文本行列表按指定粒度切分为 token 序列（列表的列表）。
    【通俗】把每行文字切成小块，词级按空格切，字符级按单个字符切。

    输入：
        lines : list[str]，清洗后的文本行列表
                例如：['the time traveller', 'to speak of him']
        token : str，'word'（词级）或 'char'（字符级）
    输出：
        list[list[str]]，token 序列
        词级例：[['the','time','traveller'], ['to','speak','of','him']]
        字符级：[['t','h','e',' ','t','i','m','e',' ','t','r','a','v','e','l','l','e','r'],...]
    """
    if token == "word":
        # str.split() 按空白字符切分，得到词列表
        return [line.split() for line in lines]
    elif token == "char":
        # list(str) 把字符串拆成单个字符的列表
        return [list(line) for line in lines]
    else:
        raise ValueError("token 必须是 'word' 或 'char'")


def load_corpus_time_machine(max_tokens=-1):
    """
    【学术】构建字符级语言模型所需的整数索引语料序列（corpus）与对应词表（vocab）。
           语料被展平为一维整数序列，便于后续构造训练样本对 (X_t, Y_t)。
    【通俗】把整本书变成一条超长的数字序列（每个数字代表一个字符），
           同时记录数字和字符的对应关系（词表）。

    输入：
        max_tokens : int，截取的最大 token 数；-1 表示使用全部语料（默认）
    输出：
        corpus : list[int]，整数索引序列（字符级）
                 例如（前 10 个）：[3, 4, 2, 1, 3, 9, 8, 2, 1, 3]
                 （对应字符）     ：['t','h','e',' ','t','i','m','e',' ','t']
        vocab  : Vocab，词表对象（提供双向映射）
    """
    # 第一步：读取并清洗文本，得到行列表
    # 输入：文件路径（全局常量）
    # 输出：list[str]，每个元素是一行清洗后的文本
    lines = read_time_machine()

    # 第二步：字符级分词
    # 输入：list[str]（行列表）
    # 输出：list[list[str]]（每行变成字符列表）
    tokens = tokenize(lines, token="char")

    # 第三步：构建词表（统计频次、建立双向映射）
    # 输入：list[list[str]]（二维 token 序列）
    # 输出：Vocab 对象，|V| ≈ 28（26字母 + 空格 + <unk>）
    vocab = Vocab(tokens)

    # 第四步：将二维字符序列展平并转换为整数索引序列（corpus）
    # 输入：二维 tokens（每行是字符列表）和 vocab
    # 输出：list[int]，一维整数序列，长度约等于文本总字符数
    # 例：tokens[0] = ['t','h','e',...] → corpus 开头 = [3,4,2,...]
    corpus = [vocab[token] for line in tokens for token in line]

    # 第五步（可选）：截断语料，限制使用的 token 总数
    # 本项目主程序传入 max_tokens=10000，即只取前 10000 个字符训练
    if max_tokens > 0:
        corpus = corpus[:max_tokens]

    return corpus, vocab


# ==============================================================================
# 5. 语言模型数据迭代器（Sequence Data Iterators for Language Modeling）
# ==============================================================================
#
# 【学术说明】
#   语言模型的训练目标是最大化条件概率 P(x_t | x_{t-1}, ..., x_1)。
#   训练样本构造方式：输入 X = [x_1, ..., x_T]，目标 Y = [x_2, ..., x_{T+1}]，
#   即 Y 是 X 向右移动一位。
#   提供两种采样策略：
#     ① 随机采样（Random Sampling）：子序列起点随机，batch 间隐状态不连续。
#     ② 顺序分区（Sequential Partitioning）：按原文顺序切分，支持跨 batch 隐状态传递。
#
# 【通俗说明】
#   把一条超长数字序列切成很多"输入-目标"对：
#   输入：[t, h, e,  , t, i, m, e, ...]   （35个字符）
#   目标：[h, e,  , t, i, m, e,  , ...]   （同样35个，整体右移一位）
#   模型看到输入，预测目标，从而学会"猜下一个字符"。

def seq_data_iter_random(corpus, batch_size, num_steps):
    """
    【学术】随机采样策略：从语料中随机选取子序列起始位置，
           构造独立同分布（i.i.d.）的小批量训练样本。
           由于相邻 batch 的子序列在语料中位置随机，隐状态不应跨 batch 传递。
    【通俗】像从书里随机翻到某页开始读 35 个字符，每次 batch 之间没有联系，
           所以每个 batch 都要重新初始化"记忆"。

    输入：
        corpus     : list[int]，整数索引序列，长度 N（例如 10000）
        batch_size : int，小批量大小（例如 32）
        num_steps  : int，每条子序列的时间步数（例如 35）
    输出（生成器 yield）：
        X : torch.Tensor，形状 [batch_size, num_steps]，输入序列
            例：shape = [32, 35]，每行是 35 个字符的索引
        Y : torch.Tensor，形状 [batch_size, num_steps]，目标序列（X 右移一位）
            例：shape = [32, 35]
    """
    # 【学术】随机丢弃序列开头的若干 token，使每次 epoch 的起点不同，增加数据多样性。
    # 【通俗】随机跳过开头 0~34 个字符，这样每次训练的起点不一样，学到更多变化。
    corpus = corpus[random.randint(0, num_steps - 1):]

    # 【学术】计算可以切出多少条完整的长度为 num_steps 的非重叠子序列。
    #   -1 是因为构造目标序列时需要多取一位（Y[i] = corpus[i+1 : i+num_steps+1]）。
    # 【通俗】数一数总共能切出多少段（每段35个字符），减1是因为目标序列要多看一位。
    num_subseqs = (len(corpus) - 1) // num_steps

    # 【学术】生成所有子序列的起始索引列表（步长为 num_steps 的等差数列）。
    # 【通俗】把所有子序列的"起点位置"列出来，例如 [0, 35, 70, 105, ...]。
    initial_indices = list(range(0, num_subseqs * num_steps, num_steps))

    # 【学术】随机打乱起始索引，实现随机采样（Random Shuffling）。
    # 【通俗】把这些起点位置的顺序打乱，这样每次 batch 抽到的片段是随机的。
    random.shuffle(initial_indices)

    def data(pos):
        # 【学术】从 corpus 中截取 [pos, pos+num_steps) 的子序列。
        # 【通俗】从第 pos 个字符开始，取 num_steps 个字符。
        return corpus[pos: pos + num_steps]

    # 【学术】计算完整的 batch 数量（丢弃不足一个 batch 的剩余子序列）。
    # 【通俗】看能凑出多少个完整的 batch，凑不满的最后一组直接丢掉。
    num_batches = num_subseqs // batch_size

    for i in range(0, batch_size * num_batches, batch_size):
        # 【学术】取本 batch 的 batch_size 个子序列起始索引。
        # 【通俗】取出这个 batch 对应的 batch_size 个起点位置。
        batch_indices = initial_indices[i: i + batch_size]

        # 【学术】构造输入序列 X（从 j 开始）和目标序列 Y（从 j+1 开始，右移一位）。
        # 【通俗】X 是"当前字符"，Y 是"下一个字符"，目标是用X预测Y。
        # X 形状：[batch_size, num_steps]，例如 [32, 35]
        # Y 形状：[batch_size, num_steps]，例如 [32, 35]
        X = [data(j) for j in batch_indices]
        Y = [data(j + 1) for j in batch_indices]

        yield torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)


def seq_data_iter_sequential(corpus, batch_size, num_steps):
    """
    【学术】顺序分区策略：将语料按行展开后均匀分配给 batch_size 条并行序列，
           相邻 batch 在原始语料中连续，支持跨 batch 传递隐状态以捕获长程依赖。
    【通俗】把书从头到尾分成 batch_size 份（32份），每份从头读到尾，
           前后 batch 的内容是连续的，所以可以把"记忆"传递下去。

    输入：
        corpus     : list[int]，整数索引序列，长度 N
        batch_size : int，小批量大小（例如 32）
        num_steps  : int，每条子序列的时间步数（例如 35）
    输出（生成器 yield）：
        X : torch.Tensor，形状 [batch_size, num_steps]，例如 [32, 35]
        Y : torch.Tensor，形状 [batch_size, num_steps]，例如 [32, 35]
    """
    # 【学术】随机偏移量使每次 epoch 起点不同，防止模型过度拟合固定位置。
    # 【通俗】随机跳过开头几个字符，让每轮训练的起点略有不同，增加多样性。
    offset = random.randint(0, num_steps)

    # 【学术】计算对齐到 batch_size 整数倍的有效 token 数量（截断尾部）。
    # 【通俗】算出可以整除 batch_size 的字符数，多余的丢掉，保证每行等长。
    num_tokens = ((len(corpus) - offset - 1) // batch_size) * batch_size

    # 【学术】构造输入张量 Xs 和目标张量 Ys（右移一位），类型均为 long（int64）。
    # 【通俗】Xs 是所有输入字符，Ys 是所有目标字符（比 Xs 整体往后挪一位）。
    # Xs, Ys 形状：[num_tokens]（一维）
    Xs = torch.tensor(corpus[offset: offset + num_tokens], dtype=torch.long)
    Ys = torch.tensor(corpus[offset + 1: offset + 1 + num_tokens], dtype=torch.long)

    # 【学术】将一维序列 reshape 为 [batch_size, num_tokens // batch_size]，
    #   相当于将语料按行数均分给 batch_size 条并行序列。
    # 【通俗】把长序列折叠成 batch_size 行，每行是语料的一段，
    #   就像把一卷纸对折 32 次，每一折是一行。
    # Xs, Ys 形状：[batch_size, num_tokens // batch_size]，例如 [32, 8928]
    Xs = Xs.reshape(batch_size, -1)
    Ys = Ys.reshape(batch_size, -1)

    # 【学术】计算可以切出的完整 batch 数（列方向按 num_steps 步长切片）。
    # 【通俗】算出能切出多少个"窗口"（每个窗口 35 列）。
    num_batches = Xs.shape[1] // num_steps

    for i in range(0, num_steps * num_batches, num_steps):
        # 【学术】沿列方向按 num_steps 窗口切片，得到当前 batch 的 X 和 Y。
        # 【通俗】从每行中取第 i 到 i+35 列，作为这个 batch 的输入和目标。
        # X, Y 形状：[batch_size, num_steps]，例如 [32, 35]
        X = Xs[:, i: i + num_steps]
        Y = Ys[:, i: i + num_steps]
        yield X, Y


class SeqDataLoader:
    """
    【学术】序列数据加载器：封装语料加载与迭代策略，
           实现 Python 迭代器协议（__iter__），供训练循环调用。
    【通俗】数据加载的"管理员"，记录了用什么方式切数据，
           每次 epoch 开始时它就开始一个一个吐出 batch。
    """
    def __init__(self, batch_size, num_steps, use_random_iter, max_tokens):
        """
        输入：
            batch_size      : int，小批量大小
            num_steps       : int，序列长度（时间步数）
            use_random_iter : bool，True 使用随机采样，False 使用顺序分区
            max_tokens      : int，最大使用的语料 token 数（截断语料）
        """
        # 构建语料和词表（词表存在 self.vocab，方便外部访问）
        self.corpus, self.vocab = load_corpus_time_machine(max_tokens)
        self.batch_size = batch_size
        self.num_steps = num_steps
        self.use_random_iter = use_random_iter

    def __iter__(self):
        """
        【学术】实现迭代器协议，每次调用 iter(loader) 时根据策略返回对应生成器。
        【通俗】告诉 Python 怎么遍历这个数据集：随机或顺序。

        输出：generator，每次 next() 返回 (X, Y) 元组
              X, Y 形状均为 [batch_size, num_steps]
        """
        if self.use_random_iter:
            return seq_data_iter_random(self.corpus, self.batch_size, self.num_steps)
        else:
            return seq_data_iter_sequential(self.corpus, self.batch_size, self.num_steps)


def load_data_time_machine(batch_size, num_steps, use_random_iter=False, max_tokens=10000):
    """
    【学术】工厂函数（Factory Function）：一次性返回数据迭代器与词表，
           供主程序直接使用，隐藏内部构建细节。
    【通俗】一键获取"数据迭代器"和"词表"，是对外的统一接口。

    输入：
        batch_size      : int，小批量大小（例如 32）
        num_steps       : int，时间步数（例如 35）
        use_random_iter : bool，采样策略（默认 False，顺序分区）
        max_tokens      : int，最大语料长度（默认 10000 个字符）
    输出：
        data_iter : SeqDataLoader，可迭代的数据加载器
        vocab     : Vocab，词表对象（|V| ≈ 28）
    """
    data_iter = SeqDataLoader(batch_size, num_steps, use_random_iter, max_tokens)
    return data_iter, data_iter.vocab


# ==============================================================================
# 6. 从零初始化 RNN 参数（Manual Parameter Initialization）
# ==============================================================================
#
# 【学术说明】
#   标准 Elman RNN 的参数集合为：
#     Θ = {W_xh ∈ R^{V×H}, W_hh ∈ R^{H×H}, b_h ∈ R^H,
#           W_hq ∈ R^{H×V}, b_q ∈ R^V}
#   其中 V = vocab_size，H = num_hiddens。
#   总参数量 ≈ V×H + H×H + H + H×V + V
#            = 28×512 + 512×512 + 512 + 512×28 + 28
#            ≈ 14336 + 262144 + 512 + 14336 + 28 ≈ 291356（约 29 万参数）
#
# 【通俗说明】
#   手动创建网络的权重矩阵（相当于"大脑中的连接强度"）。
#   有 5 个参数矩阵/向量，初始时都很小（接近零的随机值），
#   训练过程中它们会被不断调整。

def normal(shape):
    """
    【学术】从均值为 0、标准差为 0.01 的正态分布 N(0, 0.01²) 中采样张量，
           用于权重初始化。小方差有助于防止初始阶段梯度过大。
    【通俗】生成一个形状为 shape 的随机矩阵，数值很小（接近 0），
           这样网络刚开始训练时不会太"激动"。

    输入：shape，tuple，例如 (vocab_size, num_hiddens) = (28, 512)
    输出：torch.Tensor，形状为 shape，设备为 DEVICE，例如 shape=[28,512]
    """
    return torch.randn(size=shape, device=DEVICE) * 0.01


def get_params(vocab_size, num_hiddens):
    """
    【学术】构建并返回 Elman RNN 的全部可学习参数。
           W_xh：输入-隐藏层权重（Input-to-Hidden Weight Matrix）
           W_hh：隐藏-隐藏层权重（Hidden-to-Hidden / Recurrent Weight Matrix）
           b_h ：隐藏层偏置（Hidden Bias）
           W_hq：隐藏-输出层权重（Hidden-to-Output Weight Matrix）
           b_q ：输出层偏置（Output Bias）
    【通俗】创建 RNN 需要的所有"权重矩阵"，相当于搭好了神经网络的框架，
           但里面的参数值还是接近零的随机数，等待训练来填充。

    输入：
        vocab_size  : int，词表大小 V，例如 28
        num_hiddens : int，隐藏层维度 H，例如 512
    输出：
        params : list[torch.Tensor]，包含 5 个张量的列表，全部在 DEVICE 上，全部 requires_grad=True
                 [W_xh: [28,512], W_hh: [512,512], b_h: [512],
                  W_hq: [512,28], b_q: [28]]
    """
    num_inputs = vocab_size   # 输入维度 = one-hot 向量维度 = V
    num_outputs = vocab_size  # 输出维度 = 每个字符的 logit 数 = V

    # ── 隐藏层参数 ─────────────────────────────────────────────────────────────
    # W_xh：当前输入 x_t（维度 V）到隐状态 h_t（维度 H）的线性变换权重
    # 形状 [V, H] = [28, 512]
    W_xh = normal((num_inputs, num_hiddens))

    # W_hh：上一时间步隐状态 h_{t-1}（维度 H）到当前隐状态 h_t（维度 H）的线性变换权重
    # 形状 [H, H] = [512, 512]  ← 这是 RNN "有记忆"的核心！
    W_hh = normal((num_hiddens, num_hiddens))

    # b_h：隐藏层偏置向量，形状 [H] = [512]，初始化为全零
    b_h = torch.zeros(num_hiddens, device=DEVICE)

    # ── 输出层参数 ─────────────────────────────────────────────────────────────
    # W_hq：隐状态 h_t（维度 H）到输出 logit y_t（维度 V）的线性变换权重
    # 形状 [H, V] = [512, 28]
    W_hq = normal((num_hiddens, num_outputs))

    # b_q：输出层偏置向量，形状 [V] = [28]，初始化为全零
    b_q = torch.zeros(num_outputs, device=DEVICE)

    params = [W_xh, W_hh, b_h, W_hq, b_q]

    # 【学术】启用自动微分梯度追踪（requires_grad=True），使反向传播时自动计算 ∂L/∂θ。
    # 【通俗】告诉 PyTorch 这些参数需要被训练（要追踪它们的梯度），
    #         这样反向传播时就知道该往哪个方向调整它们。
    for param in params:
        param.requires_grad_(True)

    return params


# ==============================================================================
# 7. 初始化隐状态（Hidden State Initialization）
# ==============================================================================
#
# 【学术说明】
#   RNN 在每条新序列开始时，需要将隐状态 h_0 初始化为零向量，
#   代表"没有任何历史信息"的初始记忆。
#
# 【通俗说明】
#   每次开始读一段新文本前，先把"记忆"清零，就像考试前先清空草稿纸。

def init_rnn_state(batch_size, num_hiddens):
    """
    【学术】将 RNN 隐状态 h_0 初始化为零矩阵，返回包含单个张量的元组
           （元组形式是为了与 LSTM 的 (h_0, c_0) 接口保持统一）。
    【通俗】创建一个全是 0 的"记忆板"，形状是 [batch_size, num_hiddens]，
           返回的是一个元组（方便以后扩展到 LSTM，因为 LSTM 有两块记忆板）。

    输入：
        batch_size  : int，当前小批量大小，例如 32（训练时）或 1（推断时）
        num_hiddens : int，隐状态维度，例如 512
    输出：
        tuple，包含一个张量：(h_0,)
        h_0 形状：[batch_size, num_hiddens]，例如 [32, 512]，全零
    """
    return (torch.zeros((batch_size, num_hiddens), device=DEVICE),)


# ==============================================================================
# 8. RNN 前向传播（Forward Pass）
# ==============================================================================
#
# 【学术说明】
#   Elman RNN 的核心更新方程（对每个时间步 t）：
#     h_t = tanh(x_t W_xh + h_{t-1} W_hh + b_h)   隐状态更新
#     y_t = h_t W_hq + b_q                          输出（未经 softmax 的 logit）
#   其中 x_t 是 t 时刻的输入（one-hot 向量），h_{t-1} 是上一时刻隐状态。
#
# 【通俗说明】
#   RNN 就像一个有"短期记忆"的处理机器：
#   每来一个字符，就把这个字符的信息 + 上一步的记忆 混合在一起（tanh 激活），
#   得到新的记忆（h_t），然后用这个新记忆预测下一个字符可能是什么（y_t）。
#   循环 35 次（num_steps 次）就处理完一条序列。

def rnn(inputs, state, params):
    """
    【学术】在 num_steps 个时间步上展开 RNN 的前向传播（Unrolled Forward Pass）。
    【通俗】让 RNN "读" 一段序列里的每个字符，每读一个就更新一次记忆，
           然后猜下一个字符，把所有时间步的猜测结果收集起来返回。

    输入：
        inputs : torch.Tensor，形状 [num_steps, batch_size, vocab_size]
                 例：[35, 32, 28]，已经过 one-hot 编码的浮点张量
        state  : tuple，(H,)，H 形状 [batch_size, num_hiddens]，例如 [32, 512]
        params : list[Tensor]，[W_xh, W_hh, b_h, W_hq, b_q]

    输出：
        outputs_cat : torch.Tensor，形状 [num_steps * batch_size, vocab_size]
                      例：[35*32, 28] = [1120, 28]
                      所有时间步的输出 logit 沿第 0 维拼接
        (H,)        : tuple，最后一个时间步的隐状态
                      H 形状 [batch_size, num_hiddens]，例如 [32, 512]
    """
    # 解包参数
    W_xh, W_hh, b_h, W_hq, b_q = params

    # 解包初始隐状态（逗号解包元组，取出张量 H）
    # H 形状：[batch_size, num_hiddens]，例如 [32, 512]
    H, = state

    outputs = []  # 收集每个时间步的输出 logit

    # 【学术】沿时间步维度迭代展开（Unroll），inputs 的第 0 维是时间步。
    # 【通俗】一步一步地处理每个字符（共 35 步）。
    for X in inputs:
        # 此时 X 形状：[batch_size, vocab_size]，例如 [32, 28]，是单个时间步的 one-hot 输入

        # ── 隐状态更新公式 h_t = tanh(x_t @ W_xh + h_{t-1} @ W_hh + b_h) ──────
        # X @ W_xh  : [32, 28] × [28, 512] = [32, 512]  当前输入的线性变换
        # H @ W_hh  : [32, 512] × [512, 512] = [32, 512]  上一步记忆的线性变换
        # + b_h     : 广播加偏置 [512] → [32, 512]
        # tanh(...)：将线性结果压缩到 (-1, +1)，避免数值爆炸，赋予非线性表达能力
        # H 更新后形状：[32, 512]
        H = torch.tanh(X @ W_xh + H @ W_hh + b_h)

        # ── 输出层 y_t = h_t @ W_hq + b_q ────────────────────────────────────
        # H @ W_hq  : [32, 512] × [512, 28] = [32, 28]
        # + b_q     : 广播加偏置 [28] → [32, 28]
        # Y 形状：[32, 28]，每行是对 28 个字符的"打分"（未经 softmax 的 logit）
        Y = H @ W_hq + b_q
        outputs.append(Y)

    # 【学术】将所有时间步的输出沿第 0 维（时间步维度）拼接，
    #   得到 [num_steps * batch_size, vocab_size] 形状，方便后续计算 loss。
    # 【通俗】把 35 个时间步的预测结果"堆叠"成一个大矩阵，
    #   方便一次性和目标序列计算损失。
    # 输出形状：[num_steps * batch_size, vocab_size]，例如 [1120, 28]
    return torch.cat(outputs, dim=0), (H,)


# ==============================================================================
# 9. 模型包装类（Model Wrapper）
# ==============================================================================
#
# 【学术说明】
#   将输入预处理（离散索引 → one-hot 编码）、前向传播函数和状态初始化
#   封装为统一的可调用对象，提供与 nn.Module 类似的接口。
#
# 【通俗说明】
#   把"数据预处理 + 前向计算 + 初始化记忆"打包成一个对象，
#   用起来像一个黑盒：喂进去索引序列和当前记忆，吐出预测结果和新记忆。

class RNNModelScratch:
    def __init__(self, vocab_size, num_hiddens, get_params_fn, init_state_fn, forward_fn):
        """
        【学术】初始化模型，通过依赖注入（Dependency Injection）接受参数初始化函数、
               状态初始化函数和前向传播函数，实现模块的高度可复用性。
        【通俗】搭建模型：把"创建参数"、"初始化记忆"、"前向计算"三个函数传进来组合使用，
               方便以后换成其他类型的 RNN（如 GRU/LSTM）只改这几个函数即可。

        输入：
            vocab_size    : int，词表大小 V，例如 28
            num_hiddens   : int，隐藏层维度 H，例如 512
            get_params_fn : callable，参数初始化函数（本项目传入 get_params）
            init_state_fn : callable，隐状态初始化函数（本项目传入 init_rnn_state）
            forward_fn    : callable，前向传播函数（本项目传入 rnn）
        """
        self.vocab_size = vocab_size
        self.num_hiddens = num_hiddens

        # 调用参数初始化函数，获得可训练参数列表
        # self.params = [W_xh:[28,512], W_hh:[512,512], b_h:[512], W_hq:[512,28], b_q:[28]]
        self.params = get_params_fn(vocab_size, num_hiddens)

        # 保存状态初始化函数和前向函数引用
        self.init_state = init_state_fn
        self.forward_fn = forward_fn

    def __call__(self, X, state):
        """
        【学术】实现可调用接口，将整数索引张量 X 转换为 one-hot 编码后调用前向传播。
               One-hot 编码：将整数索引 i 映射为仅第 i 位为 1 的 V 维二值向量。
        【通俗】让模型像函数一样直接调用 net(X, state)。
               在这里会先把字符的"号码"变成 one-hot 向量（一个向量只有一个1其余为0），
               再把数据送去做前向计算。

        输入：
            X     : torch.Tensor，形状 [batch_size, num_steps]，整数索引，例如 [32, 35]
            state : tuple，(H,)，H 形状 [batch_size, num_hiddens]，例如 [32, 512]
        输出：
            outputs : torch.Tensor，形状 [num_steps*batch_size, vocab_size]，例如 [1120, 28]
            state   : tuple，(H,)，更新后的隐状态
        """
        # 【学术】先转置（Transpose）X：[batch_size, num_steps] → [num_steps, batch_size]
        #   再做 one-hot 编码：[num_steps, batch_size] → [num_steps, batch_size, vocab_size]
        # 【通俗】先把行列互换（为了让时间步在最外层方便循环），
        #   再把每个字符号码变成一个28维的向量（one-hot）。
        # X.T 形状：[35, 32]
        # one_hot 后形状：[35, 32, 28]，浮点类型
        X = torch.nn.functional.one_hot(X.T, self.vocab_size).type(torch.float32)

        # 调用前向传播函数，返回所有时间步输出和最终隐状态
        return self.forward_fn(X.to(DEVICE), state, self.params)

    def begin_state(self, batch_size):
        """
        【学术】调用隐状态初始化函数，返回 h_0 = 0。
        【通俗】在开始处理新序列之前，把记忆清零。

        输入：batch_size，int，当前批量大小
        输出：tuple，(h_0,)，h_0 形状 [batch_size, num_hiddens]，全零
        """
        return self.init_state(batch_size, self.num_hiddens)


# ==============================================================================
# 10. 文本生成（推断 / Inference）
# ==============================================================================
#
# 【学术说明】
#   推断阶段使用贪心解码（Greedy Decoding）：每一步选取 logit 最大的 token 作为
#   下一时间步的输入（即 argmax）。
#   推断前先进行 Warmup（预热）：将给定前缀（prefix）逐字符喂入模型，
#   积累上下文信息到隐状态中，再开始生成新字符。
#
# 【通俗说明】
#   给模型一个"开头"（比如 "time traveller"），它先把这些字符一个一个读进去，
#   让记忆里"知道"前文是什么，然后开始接着往后猜字符，每次猜概率最大的那个。

def predict(prefix, num_preds, net, vocab):
    """
    【学术】基于给定前缀进行字符级自回归文本生成，采用贪心解码策略。
    【通俗】给一个开头，模型接着往下续写 num_preds 个字符。

    输入：
        prefix    : str，前缀字符串，例如 "time traveller"
        num_preds : int，需要生成的新字符数，例如 50
        net       : RNNModelScratch，已训练（或未训练）的模型
        vocab     : Vocab，词表
    输出：
        str，完整生成字符串（前缀 + 新生成部分）
        例："time traveller had been thinking of the time machine"
    """
    # 【学术】初始化 batch_size=1 的隐状态（推断时逐字符处理，batch_size=1）。
    # 【通俗】推断时每次只生成一条文本，所以 batch_size=1，先把记忆清零。
    # state = (H,)，H 形状 [1, 512]，全零
    state = net.begin_state(batch_size=1)

    # 【学术】将前缀首字符转为索引，存入 outputs 列表作为生成过程的起点。
    # 【通俗】把开头第一个字符转成数字，放进输出列表里。
    # 例：prefix[0] = 't' → vocab['t'] = 3 → outputs = [3]
    outputs = [vocab[prefix[0]]]

    def get_input():
        """
        【学术】构造当前时间步的输入张量：取 outputs 最后一个索引，
               封装为形状 [1, 1] 的张量（batch_size=1, num_steps=1）。
        【通俗】把"上一步生成的字符编号"包装成模型能接受的张量形式。

        输出：torch.Tensor，形状 [1, 1]，例如 tensor([[3]])
        """
        return torch.tensor([[outputs[-1]]], device=DEVICE)

    # ── 预热阶段（Warmup）：读入前缀，积累上下文 ─────────────────────────────
    # 【学术】遍历前缀的第 2 个字符起（首字符已加入 outputs），
    #   将每个字符喂入模型，更新隐状态，但不使用模型的预测输出（_），
    #   同时将当前字符的真实索引（非模型猜测）加入 outputs。
    # 【通俗】先把开头字符一个一个"读"给模型，让它积累上下文记忆，
    #   但这阶段不让它"猜"——我们直接告诉它真实答案，只是在更新记忆。
    for char in prefix[1:]:
        _, state = net(get_input(), state)  # 前向，只取更新后的 state，丢弃预测
        outputs.append(vocab[char])         # 把真实字符的索引加进去

    # ── 生成阶段：自回归生成新字符 ───────────────────────────────────────────
    # 【学术】自回归（Autoregressive）生成：将 t 时刻的预测 token 作为 t+1 时刻的输入，
    #   循环生成 num_preds 个新字符。
    # 【通俗】现在开始真正"猜"：把上一步猜的字符当作下一步的输入，
    #   一步一步往后生成，共生成 50 个字符。
    for _ in range(num_preds):
        # net(get_input(), state) 输出：
        #   y     形状 [1, 28]（1个时间步 × 28个字符的logit得分）
        #   state 更新后的隐状态
        y, state = net(get_input(), state)

        # 【学术】贪心解码：取 logit 最大的索引（argmax），作为下一个 token。
        # 【通俗】看哪个字符的"得分"最高，就选那个字符，把它的编号存起来。
        # y.argmax(dim=1)：在 28 个字符中找得分最高的，结果形状 [1]
        # .reshape(1) 和 int(...) 把张量转成普通整数
        next_token = int(y.argmax(dim=1).reshape(1))
        outputs.append(next_token)

    # 【学术】将整数索引序列逆映射回字符，再拼接成字符串输出。
    # 【通俗】把 outputs 里的所有数字转回字符，拼在一起就是生成的文本。
    # vocab.to_tokens(outputs) 例：[3,4,2,...] → ['t','h','e',...]
    # "".join(...) → "the time traveller..."
    return "".join(vocab.to_tokens(outputs))


# ==============================================================================
# 11. 梯度裁剪（Gradient Clipping）
# ==============================================================================
#
# 【学术说明】
#   RNN 的梯度在反向传播过程中沿时间步连乘，容易出现梯度爆炸（Gradient Explosion）。
#   梯度裁剪（Gradient Clipping by Norm）：计算所有参数梯度的 L2 范数（Global Norm），
#   若超过阈值 θ，则按比例缩小所有梯度，使全局范数等于 θ：
#     g ← g × (θ / ||g||)，当 ||g|| > θ
#
# 【通俗说明】
#   RNN 训练中梯度有时会突然变得很大（爆炸），让参数更新一步跨太远，
#   梯度裁剪就像给"方向盘"加了一个限速器：超速了就统一等比例踩刹车，
#   保证每次更新的"步子"不会迈太大。

def grad_clipping(net, theta):
    """
    【学术】对模型所有参数的梯度执行全局范数裁剪（Global Gradient Norm Clipping）。
    【通俗】检查所有梯度的"总大小"，如果超过 theta，就按比例缩小所有梯度。

    输入：
        net   : RNNModelScratch，包含 net.params（参数列表）
        theta : float，梯度范数阈值（本项目使用 1.0）
    输出：无（原地修改 param.grad）
    """
    params = net.params  # 取出参数列表

    # 【学术】计算所有参数梯度的全局 L2 范数：
    #   ||g|| = sqrt(Σ_i Σ_j g_{ij}²)
    # 【通俗】把每个参数矩阵的梯度"平方后求和"，最后开根号，得到一个总的"梯度大小"。
    # norm 是一个标量张量，例如 tensor(2.34)
    norm = torch.sqrt(sum(torch.sum((p.grad ** 2)) for p in params if p.grad is not None))

    # 【学术】若全局范数超过阈值，对所有梯度等比例缩放。
    # 【通俗】如果梯度总大小超过 theta（这里是1），就把所有梯度按比例缩小。
    if norm > theta:
        for param in params:
            if param.grad is not None:
                # param.grad[:] *= theta / norm
                # 等价于：grad_new = grad_old × (theta / norm)
                # 例：norm=2，theta=1 → 所有梯度缩小一半
                param.grad[:] *= theta / norm


# ==============================================================================
# 12. 训练工具（Training Utilities）
# ==============================================================================

def sgd(params, lr, batch_size):
    """
    【学术】手动实现随机梯度下降（Stochastic Gradient Descent, SGD）参数更新：
           θ ← θ - (lr / batch_size) × ∂L/∂θ
           注意：本项目调用时传入 batch_size=1，相当于 θ ← θ - lr × grad，
           因为 loss 已经在 train_epoch 中使用了 .mean()（平均损失）。
    【通俗】手写"参数更新"：根据梯度指示的方向，把参数往损失减小的方向移动一小步，
           移多大由学习率 lr 控制，然后把梯度清零准备下一次计算。

    输入：
        params     : list[torch.Tensor]，可训练参数列表
        lr         : float，学习率，例如 1.0
        batch_size : int，小批量大小（这里传入 1，实际学习率效果为 lr/batch_size=1.0）
    输出：无（原地修改 params 中的参数值并清零梯度）
    """
    # torch.no_grad() 上下文：在参数更新时不追踪梯度（不需要对更新步骤求梯度）
    with torch.no_grad():
        for param in params:
            # 梯度下降更新：参数 -= 学习率 × 梯度 / batch_size
            param -= lr * param.grad / batch_size

            # 清零梯度，避免梯度在下一次 backward() 时累积
            param.grad.zero_()


class Accumulator:
    """
    【学术】通用累加器，用于在一个 epoch 内逐 batch 累积损失总和与样本总数，
           最终计算全局平均指标。
    【通俗】一个"计数器盒子"，里面放了 n 个槽，可以一直往里加数，最后统计汇总。
    """
    def __init__(self, n):
        """
        输入：n，int，槽的数量，例如 2（一个存损失，一个存 token 数）
        """
        self.data = [0.0] * n  # 初始化 n 个槽，全为 0.0

    def add(self, *args):
        """
        【通俗】往每个槽里累加对应的值。
        输入：*args，与槽数等量的数值，例如 add(loss_sum, num_tokens)
        """
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def __getitem__(self, idx):
        """通俗：用下标取出某个槽的当前累计值，例如 metric[0] 取损失总和。"""
        return self.data[idx]


def train_epoch(net, train_iter, loss, updater, use_random_iter):
    """
    【学术】执行单个训练 epoch：遍历数据迭代器的所有 mini-batch，
           依次完成前向传播、损失计算、反向传播、梯度裁剪和参数更新，
           最终返回本 epoch 的平均困惑度（Perplexity）和训练速度。
    【通俗】把所有训练数据过一遍：每个 batch 喂给网络、算损失、反向传播、更新参数，
           最后算出这一轮的"困惑度"（越低越好）和处理速度。

    输入：
        net            : RNNModelScratch，模型
        train_iter     : SeqDataLoader，数据迭代器
        loss           : nn.CrossEntropyLoss，损失函数
        updater        : callable，参数更新函数（封装了 sgd）
        use_random_iter: bool，是否使用随机采样（影响隐状态是否跨 batch 传递）
    输出：
        ppl   : float，本 epoch 的困惑度（Perplexity = exp(平均交叉熵损失)）
        speed : float，本 epoch 的训练速度（tokens/sec）
    """
    state = None           # 隐状态初始为 None，第一个 batch 时初始化
    timer_start = time.time()
    metric = Accumulator(2)  # metric[0]=损失之和，metric[1]=token总数

    for X, Y in train_iter:
        # X 形状：[batch_size, num_steps]，例如 [32, 35]，整数索引
        # Y 形状：[batch_size, num_steps]，例如 [32, 35]，整数索引（X右移一位）
        X = X.to(DEVICE)
        Y = Y.to(DEVICE)

        # ── 隐状态处理 ────────────────────────────────────────────────────────
        if state is None or use_random_iter:
            # 【学术】随机采样时相邻 batch 不连续，每次重新初始化隐状态 h_0=0。
            # 【通俗】随机采样模式下，每个 batch 都清零记忆重新开始。
            state = net.begin_state(batch_size=X.shape[0])
        else:
            # 【学术】顺序分区时，将上一 batch 的隐状态 detach（截断梯度图）后传入。
            #   detach() 使 state 脱离当前计算图，防止梯度通过时间步无限回溯
            #   （即实现截断 BPTT，Truncated Backpropagation Through Time）。
            # 【通俗】顺序模式下，把上一 batch 的"记忆"传下来（数值保留），
            #   但"反向传播时不要追溯到上一 batch"——相当于记忆的数值继承，
            #   但不追责过去的参数。
            if isinstance(state, tuple):
                state = tuple(s.detach() for s in state)  # LSTM 有两个状态
            else:
                state = state.detach()

        # ── 前向传播 ──────────────────────────────────────────────────────────
        # 【学术】将目标 Y 转置并展平为 [num_steps * batch_size]，
        #   与 y_hat 的行对齐（y_hat 是按时间步×batch 顺序排列的）。
        # 【通俗】把目标序列变成一条长向量，方便和预测结果一一对齐算损失。
        # Y.T 形状：[num_steps, batch_size]，例如 [35, 32]
        # y 形状：[num_steps * batch_size]，例如 [1120]
        y = Y.T.reshape(-1)

        # net(X, state) 前向传播：
        #   y_hat 形状：[num_steps * batch_size, vocab_size]，例如 [1120, 28]
        #   state：更新后的隐状态
        y_hat, state = net(X, state)

        # ── 损失计算 ──────────────────────────────────────────────────────────
        # 【学术】使用交叉熵损失（Cross-Entropy Loss）：
        #   L = -Σ_t log P(y_t | x_1,...,x_t)，对所有时间步的平均
        #   nn.CrossEntropyLoss 内部自动对 logit 做 softmax 再取对数，数值更稳定。
        # 【通俗】交叉熵损失衡量"预测分布"和"真实答案"的差距，越小越好。
        #   loss(y_hat, y) 对每个时间步计算损失，.mean() 求平均。
        # y_hat 形状：[1120, 28]（28 是字符数，即 logit 向量）
        # y     形状：[1120]   （每个位置的真实字符索引）
        # l     形状：标量（scalar）
        l = loss(y_hat, y.long()).mean()

        # ── 反向传播 ──────────────────────────────────────────────────────────
        # 【学术】调用自动微分引擎计算损失对所有参数的梯度 ∂L/∂θ。
        # 【通俗】从损失出发，往回计算"每个参数应该怎么改"，结果存在 param.grad 里。
        l.backward()

        # ── 梯度裁剪 ──────────────────────────────────────────────────────────
        # 【学术】对全局梯度范数执行裁剪（theta=1），防止梯度爆炸。
        # 【通俗】检查梯度是否过大，过大就统一按比例缩小。
        grad_clipping(net, 1)

        # ── 参数更新 ──────────────────────────────────────────────────────────
        # 【通俗】用裁剪后的梯度更新参数，并清零梯度，准备下一个 batch。
        updater(batch_size=1)

        # ── 累积损失统计 ───────────────────────────────────────────────────────
        # metric[0] 累积：loss × token数（还原"损失总和"，因为 l 是平均值）
        # metric[1] 累积：当前 batch 的 token 总数 = num_steps × batch_size
        # y.numel() 返回 y 的元素个数，即 num_steps * batch_size = 1120
        metric.add(l * y.numel(), y.numel())

    # ── 计算本 epoch 指标 ──────────────────────────────────────────────────────
    # 【学术】困惑度（Perplexity，PPL）= exp(平均交叉熵损失)，
    #   衡量模型对数据的"困惑程度"，越低越好。
    #   PPL=1 代表完全确定（不可能），PPL=|V| ≈ 28 代表随机猜测。
    # 【通俗】PPL 越接近 1 越好，接近 28（词表大小）说明和随机猜一样差。
    ppl = math.exp(metric[0] / metric[1])

    # 训练速度：本 epoch 处理的 token 总数 / 耗时（秒）
    speed = metric[1] / (time.time() - timer_start)

    return ppl, speed


def train(net, train_iter, vocab, lr, num_epochs, use_random_iter=False):
    """
    【学术】完整的多轮（multi-epoch）训练循环，包含损失监控与文本生成评估。
    【通俗】让模型把所有数据学习 num_epochs 遍，每隔 50 轮打印一次当前效果和生成样例。

    输入：
        net            : RNNModelScratch，模型
        train_iter     : SeqDataLoader，数据迭代器
        vocab          : Vocab，词表
        lr             : float，学习率，例如 1.0
        num_epochs     : int，训练总轮数，例如 500
        use_random_iter: bool，采样策略
    输出：无（训练过程中打印日志，参数原地更新）
    """
    # 【学术】交叉熵损失函数，默认 reduction='mean'（对 batch 内所有位置取平均）。
    # 【通俗】定义怎么算"预测有多错"的函数。
    loss = nn.CrossEntropyLoss()

    # 封装 SGD 更新为统一接口的 updater 函数
    def updater(batch_size):
        return sgd(net.params, lr, batch_size)

    print(f"训练设备：{DEVICE}")
    print(f"词表大小：{len(vocab)}")
    print(f"训练轮数：{num_epochs}")
    print("-" * 60)

    for epoch in range(num_epochs):
        # 执行一个 epoch 的训练，返回困惑度和速度
        ppl, speed = train_epoch(net, train_iter, loss, updater, use_random_iter)

        # 每 50 轮（或第 1 轮）打印训练进度和文本生成样例
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"epoch {epoch + 1:4d}, perplexity {ppl:8.2f}, speed {speed:8.1f} tokens/sec")
            # 生成 50 个字符的续写，直观观察模型质量
            print("生成示例 1:", predict("time traveller", 50, net, vocab))
            print("生成示例 2:", predict("traveller", 50, net, vocab))
            print("-" * 60)


# ==============================================================================
# 13. 主程序（Main Entry Point）
# ==============================================================================

def main():
    """
    【学术】程序主入口：串联数据加载、模型构建、训练前评估与训练流程。
    【通俗】整个程序的"总指挥"，按顺序调用各个模块，把整个实验跑起来。
    """
    # ── 第一步：加载数据 ───────────────────────────────────────────────────────
    # 【通俗】下载并准备好训练数据和词表。
    # train_iter : SeqDataLoader，可迭代的训练数据集
    # vocab      : Vocab，词表（|V| ≈ 28）
    train_iter, vocab = load_data_time_machine(
        batch_size=BATCH_SIZE,       # 每批 32 条序列
        num_steps=NUM_STEPS,         # 每条序列 35 个字符
        use_random_iter=USE_RANDOM_ITER,  # 顺序分区（False）
        max_tokens=10000             # 只用前 10000 个字符训练
    )

    # ── 第二步：构建模型 ───────────────────────────────────────────────────────
    # 【通俗】把词表大小、隐藏层维度和各个函数传给 RNNModelScratch，搭好网络。
    net = RNNModelScratch(
        vocab_size=len(vocab),       # 词表大小，例如 28
        num_hiddens=NUM_HIDDENS,     # 隐藏层维度 512
        get_params_fn=get_params,    # 参数初始化函数
        init_state_fn=init_rnn_state,# 隐状态初始化函数
        forward_fn=rnn               # 前向传播函数
    )

    # ── 第三步：训练前生成（基准对比）───────────────────────────────────────────
    # 【通俗】在训练开始前先让模型生成一段文字，此时参数是随机的，生成结果通常是乱码，
    #         用于和训练后的效果对比。
    print("训练前生成：")
    print(predict("time traveller", 50, net, vocab))
    print("=" * 60)

    # ── 第四步：训练 ───────────────────────────────────────────────────────────
    # 【通俗】正式开始训练，让模型学习 500 轮，每 50 轮打印一次效果。
    train(
        net=net,
        train_iter=train_iter,
        vocab=vocab,
        lr=LR,                       # 学习率 1.0
        num_epochs=NUM_EPOCHS,       # 训练 500 轮
        use_random_iter=USE_RANDOM_ITER
    )


# 【通俗】Python 脚本运行时的入口判断：直接运行这个文件时才执行 main()，
#         被其他文件 import 时不执行（标准做法）。
if __name__ == "__main__":
    main()
