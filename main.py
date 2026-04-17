import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import re
import math
from collections import Counter
import os
import matplotlib.pyplot as plt
import numpy as np

# 设置设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {DEVICE}")

# 超参数配置
EMBED_DIM = 256  # 嵌入维度
NUM_HEADS = 4  # 注意力头数
FFN_DIM = 512  # 前馈网络维度
NUM_LAYERS = 2  # Transformer层数
MAX_LEN = 30  # 最大序列长度
EPOCHS = 15  # 训练轮次
BATCH_SIZE = 64  # 批大小
LEARNING_RATE = 1e-4  # 学习率
DROPOUT = 0.1  # Dropout率

# 特殊标记
PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3
PAD = "<pad>"
SOS = "<sos>"
EOS = "<eos>"
UNK = "<unk>"


# 英文分词函数
def token_en(text):
    """英文分词处理"""
    text = text.lower()
    # 处理缩写
    text = re.sub(r"['’]", " ' ", text)
    # 分词
    tokens = re.findall(r"\w+|[^\w\s]", text)
    return tokens


# 中文分词函数
def token_zh(text):
    """中文分词处理（按字符分割）"""
    # 在汉字和非汉字之间添加空格
    text = re.sub(r'([\u4e00-\u9fff])([^\u4e00-\u9fff\s])', r'\1 \2', text)
    text = re.sub(r'([^\u4e00-\u9fff\s])([\u4e00-\u9fff])', r'\1 \2', text)
    # 按字符分割
    return list(text.strip())


# 构建词汇表
def build_vocab(sentences, token_fn, max_size=5000, min_freq=3):
    """构建词汇表"""
    vocab = {PAD: PAD_IDX, SOS: SOS_IDX, EOS: EOS_IDX, UNK: UNK_IDX}
    counter = Counter()

    # 统计词频
    for sentence in sentences:
        counter.update(token_fn(sentence))

    # 添加高频词到词汇表
    for word, count in counter.most_common(max_size):
        if count >= min_freq and word not in vocab:
            vocab[word] = len(vocab)

    # 创建索引到词的映射
    idx_to_word = {idx: word for word, idx in vocab.items()}

    print(f"词汇表大小: {len(vocab)}")
    return vocab, idx_to_word


# 句子转向量
def sentence_to_ids(sentence, token_fn, vocab):
    """将句子转换为ID序列"""
    tokens = token_fn(sentence)

    # 截断过长的句子
    if len(tokens) > MAX_LEN - 2:
        tokens = tokens[:MAX_LEN - 2]

    # 添加开始和结束标记
    tokens = [SOS] + tokens + [EOS]

    # 转换为ID
    ids = [vocab.get(token, UNK_IDX) for token in tokens]

    # 填充到固定长度
    ids += [PAD_IDX] * (MAX_LEN - len(ids))

    return torch.tensor(ids[:MAX_LEN], dtype=torch.long)


# 数据集类
class TranslationDataset(Dataset):
    """翻译数据集类"""

    def __init__(self, en_sentences, zh_sentences, en_vocab, zh_vocab):
        self.en_ids = [sentence_to_ids(sent, token_en, en_vocab) for sent in en_sentences]
        self.zh_ids = [sentence_to_ids(sent, token_zh, zh_vocab) for sent in zh_sentences]

    def __len__(self):
        return len(self.en_ids)

    def __getitem__(self, idx):
        return self.en_ids[idx], self.zh_ids[idx]


# 位置编码模块
class PositionalEncoding(nn.Module):
    """Transformer位置编码"""

    def __init__(self, d_model, max_len=MAX_LEN):
        super().__init__()
        self.d_model = d_model

        # 创建位置编码矩阵
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :] * math.sqrt(self.d_model)


# Transformer翻译模型
class TransformerTranslator(nn.Module):
    """Transformer翻译模型"""

    def __init__(self, src_vocab_size, tgt_vocab_size):
        super().__init__()

        # 嵌入层
        self.src_embedding = nn.Embedding(src_vocab_size, EMBED_DIM, padding_idx=PAD_IDX)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, EMBED_DIM, padding_idx=PAD_IDX)

        # 位置编码
        self.positional_encoding = PositionalEncoding(EMBED_DIM)

        # Transformer模型
        self.transformer = nn.Transformer(
            d_model=EMBED_DIM,
            nhead=NUM_HEADS,
            num_encoder_layers=NUM_LAYERS,
            num_decoder_layers=NUM_LAYERS,
            dim_feedforward=FFN_DIM,
            dropout=DROPOUT,
            batch_first=True
        )

        # 输出层
        self.fc_out = nn.Linear(EMBED_DIM, tgt_vocab_size)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, src, tgt):
        # 源语言嵌入和位置编码
        src_embed = self.dropout(self.positional_encoding(self.src_embedding(src)))

        # 目标语言嵌入和位置编码
        tgt_embed = self.dropout(self.positional_encoding(self.tgt_embedding(tgt)))

        # 创建掩码
        src_pad_mask = (src == PAD_IDX)
        tgt_pad_mask = (tgt == PAD_IDX)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1)).to(DEVICE)

        # 通过Transformer
        output = self.transformer(
            src_embed,
            tgt_embed,
            src_key_padding_mask=src_pad_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask,
            tgt_mask=tgt_mask
        )

        # 输出层
        return self.fc_out(output)


# 翻译函数（贪婪搜索）
@torch.no_grad()
def translate(model, sentence, en_vocab, zh_idx_to_word, max_len=MAX_LEN):
    """翻译函数（贪婪搜索）"""
    model.eval()

    # 将输入句子转换为ID
    src_ids = sentence_to_ids(sentence, token_en, en_vocab).unsqueeze(0).to(DEVICE)

    # 编码器前向传播
    src_embed = model.dropout(model.positional_encoding(model.src_embedding(src_ids)))
    memory = model.transformer.encoder(src_embed)

    # 初始化目标序列（以SOS开始）
    tgt_ids = torch.ones(1, 1).fill_(SOS_IDX).long().to(DEVICE)

    # 逐步生成翻译
    for i in range(max_len - 1):
        # 目标语言嵌入
        tgt_embed = model.dropout(model.positional_encoding(model.tgt_embedding(tgt_ids)))

        # 解码器前向传播
        output = model.transformer.decoder(tgt_embed, memory)
        logits = model.fc_out(output[:, -1, :])

        # 屏蔽特殊token
        logits[:, [PAD_IDX, SOS_IDX, UNK_IDX]] = -float('inf')

        # 选择概率最高的token
        next_token = logits.argmax(-1, keepdim=True)

        # 添加到目标序列
        tgt_ids = torch.cat([tgt_ids, next_token], dim=1)

        # 如果生成EOS则停止
        if next_token.item() == EOS_IDX:
            break

    # 将ID序列转换为中文
    translation = []
    for token_id in tgt_ids[0].tolist():
        if token_id == EOS_IDX:
            break
        if token_id in [PAD_IDX, SOS_IDX]:
            continue
        translation.append(zh_idx_to_word.get(token_id, UNK))

    return ''.join(translation)


# 加载Tatoeba数据集
def load_tatoeba_data(filepath="data.txt", sample_size=10000):
    """加载Tatoeba数据集"""
    en_sentences, zh_sentences = [], []

    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                parts = line.strip().split("\t")
                if len(parts) >= 4:
                    en_sentences.append(parts[1].strip())
                    zh_sentences.append(parts[3].strip())

                # 如果达到采样大小则停止
                if len(en_sentences) >= sample_size:
                    break

    return en_sentences, zh_sentences


# 主函数
def main():
    # 加载数据
    print("加载Tatoeba数据集...")
    en_sentences, zh_sentences = load_tatoeba_data(sample_size=10000)
    print(f"加载完成，共 {len(en_sentences)} 个句对")

    # 构建词汇表
    print("构建英文词汇表...")
    en_vocab, en_idx_to_word = build_vocab(en_sentences, token_en)

    print("构建中文词汇表...")
    zh_vocab, zh_idx_to_word = build_vocab(zh_sentences, token_zh)

    # 创建数据集
    print("创建数据集...")
    dataset = TranslationDataset(en_sentences, zh_sentences, en_vocab, zh_vocab)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 初始化模型
    print("初始化模型...")
    model = TransformerTranslator(len(en_vocab), len(zh_vocab)).to(DEVICE)

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 修复：移除verbose参数（兼容旧版本PyTorch）
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    # 训练循环
    print("开始训练...")
    train_losses = []

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0

        for batch_idx, (src, tgt) in enumerate(dataloader):
            src, tgt = src.to(DEVICE), tgt.to(DEVICE)

            # 准备输入输出（教师强制）
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]

            # 前向传播
            logits = model(src, tgt_input)

            # 计算损失
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_output.reshape(-1))

            # 反向传播
            optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # 更新参数
            optimizer.step()

            epoch_loss += loss.item()

            # 打印进度
            if batch_idx % 50 == 0:
                print(f"Epoch {epoch + 1}/{EPOCHS} | Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f}")

        # 计算平均损失
        avg_loss = epoch_loss / len(dataloader)
        train_losses.append(avg_loss)

        # 更新学习率
        scheduler.step(avg_loss)

        print(f"Epoch {epoch + 1}/{EPOCHS} 完成 | 平均损失: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")

    # 保存模型
    torch.save(model.state_dict(), "translation_model.pth")
    print("模型已保存")

    # 绘制损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='训练损失')
    plt.xlabel('训练轮次')
    plt.ylabel('损失')
    plt.title('训练损失曲线')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_loss.png')
    print("损失曲线已保存")

    # 测试翻译
    print("\n===== 10个测试句子的翻译结果 =====")
    test_sentences = [
        "I love you",
        "What is your name?",
        "How are you?",
        "Where is the bathroom?",
        "I need help",
        "How much does this cost?",
        "Good morning",
        "Thank you very much",
        "I don't understand",
        "See you tomorrow"
    ]

    for i, sentence in enumerate(test_sentences, 1):
        translation = translate(model, sentence, en_vocab, zh_idx_to_word)
        print(f"{i:2d}. {sentence:25s} → {translation}")


if __name__ == "__main__":
    main()
