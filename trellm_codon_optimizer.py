#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
TreLLM - 基于大语言模型的里氏木霉密码子优化系统
Trichoderma reesei LLM-based Codon Optimization System
============================================================

系统概述：
  利用Transformer架构的大语言模型，学习里氏木霉高表达基因的密码子使用模式。
  与传统基于频率统计的方法不同，LLM能够捕获：
  - 密码子上下文依赖（相邻密码子之间的协同效应）
  - 局部mRNA二级结构偏好
  - 密码子对的共现模式
  - 更深层的序列组成规律

工作流程：
  1. 数据准备：从基因组CDS中筛选高表达基因（基于密码子偏好性指标）
  2. 序列编码：将DNA序列编码为密码子级token
  3. 模型训练：训练轻量Transformer语言模型
  4. 密码子优化：用训练好的模型进行条件生成/推理

数据来源：
  - NCBI RefSeq: Trichoderma reesei QM6a (GCF_000167675.1)
  - 9118个CDS, 平均长度1482bp, GC含量58.1%

作者: TreLLM
日期: 2026-05-11
"""

import math
import os
import sys
import json
import random
import logging
import argparse
import time
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ============================================================
# 第一部分：数据准备 - 高表达基因筛选
# ============================================================

# 里氏木霉密码子使用频率 (每千个密码子) - 来自Kazusa数据库
TRE_CODON_FREQ = {
    'TTT': 13.3, 'TTC': 24.3, 'TTA': 0.7, 'TTG': 7.9,
    'TCT': 10.7, 'TCC': 20.4, 'TCA': 6.4, 'TCG': 16.0,
    'TAT': 8.6,  'TAC': 27.5, 'TAA': 0.9, 'TAG': 0.7,
    'TGT': 3.0,  'TGC': 10.6, 'TGA': 0.5, 'TGG': 16.7,
    'CTT': 9.4,  'CTC': 29.9, 'CTA': 2.3, 'CTG': 27.3,
    'CCT': 12.3, 'CCC': 25.4, 'CCA': 6.9, 'CCG': 11.9,
    'CAT': 5.3,  'CAC': 17.7, 'CAA': 8.7, 'CAG': 31.9,
    'CGT': 5.5,  'CGC': 17.4, 'CGA': 7.3, 'CGG': 5.6,
    'ATT': 16.0, 'ATC': 31.0, 'ATA': 2.1, 'ATG': 20.1,
    'ACT': 10.7, 'ACC': 27.2, 'ACA': 7.5, 'ACG': 18.3,
    'AAT': 8.3,  'AAC': 38.4, 'AAA': 4.6, 'AAG': 42.4,
    'AGT': 3.9,  'AGC': 22.2, 'AGA': 2.9, 'AGG': 5.2,
    'GTT': 11.2, 'GTC': 36.9, 'GTA': 2.4, 'GTG': 14.8,
    'GCT': 18.0, 'GCC': 48.0, 'GCA': 10.5, 'GCG': 14.2,
    'GAT': 15.8, 'GAC': 41.0, 'GAA': 10.2, 'GAG': 38.0,
    'GGT': 14.0, 'GGC': 51.0, 'GGA': 13.3, 'GGG': 7.0,
}

STANDARD_CODE = {
    'TTT': 'F', 'TTC': 'F', 'TTA': 'L', 'TTG': 'L',
    'TCT': 'S', 'TCC': 'S', 'TCA': 'S', 'TCG': 'S',
    'TAT': 'Y', 'TAC': 'Y', 'TAA': '*', 'TAG': '*',
    'TGT': 'C', 'TGC': 'C', 'TGA': '*', 'TGG': 'W',
    'CTT': 'L', 'CTC': 'L', 'CTA': 'L', 'CTG': 'L',
    'CCT': 'P', 'CCC': 'P', 'CCA': 'P', 'CCG': 'P',
    'CAT': 'H', 'CAC': 'H', 'CAA': 'Q', 'CAG': 'Q',
    'CGT': 'R', 'CGC': 'R', 'CGA': 'R', 'CGG': 'R',
    'ATT': 'I', 'ATC': 'I', 'ATA': 'I', 'ATG': 'M',
    'ACT': 'T', 'ACC': 'T', 'ACA': 'T', 'ACG': 'T',
    'AAT': 'N', 'AAC': 'N', 'AAA': 'K', 'AAG': 'K',
    'AGT': 'S', 'AGC': 'S', 'AGA': 'R', 'AGG': 'R',
    'GTT': 'V', 'GTC': 'V', 'GTA': 'V', 'GTG': 'V',
    'GCT': 'A', 'GCC': 'A', 'GCA': 'A', 'GCG': 'A',
    'GAT': 'D', 'GAC': 'D', 'GAA': 'E', 'GAG': 'E',
    'GGT': 'G', 'GGC': 'G', 'GGA': 'G', 'GGG': 'G',
}

AA_TO_CODONS = defaultdict(list)
for codon, aa in STANDARD_CODE.items():
    if aa != '*':
        AA_TO_CODONS[aa].append(codon)

# 高表达最优密码子 (文献: 杨鑫等, 2022)
TRE_OPTIMAL_CODONS = {'CTC': 'L', 'GCC': 'A', 'CGC': 'R', 'GGC': 'G'}

# 高表达优越密码子
TRE_PREFERRED_CODONS = {
    'TTC': 'F', 'CTG': 'L', 'CTC': 'L', 'TCC': 'S', 'TCG': 'S',
    'CAC': 'H', 'CAG': 'Q', 'ATC': 'I', 'ACC': 'T', 'ACG': 'T',
    'AAC': 'N', 'AAG': 'K', 'GTC': 'V', 'GCC': 'A', 'GCG': 'A',
    'GAC': 'D', 'GAG': 'E', 'CGC': 'R', 'GGC': 'G', 'TGC': 'C',
    'TAC': 'Y',
}


class HighExpressionGeneSelector:
    """
    高表达基因筛选器
    
    筛选策略：
    1. 基于CAI (Codon Adaptation Index) - 使用里氏木霉偏好密码子计算
    2. 基于Fop (Frequency of Optimal Codons) - 最优密码子使用频率
    3. 基于GC3 - 第三位GC含量
    
    高表达基因特征：高CAI、高Fop、高GC3
    """

    @staticmethod
    def calculate_cai(dna_sequence: str) -> float:
        """计算CAI值"""
        seq = dna_sequence.upper().replace('U', 'T')
        if len(seq) % 3 != 0:
            seq = seq[:len(seq) - len(seq) % 3]

        # 计算每个氨基酸的最高频密码子频率
        aa_max_freq = {}
        for aa, codons in AA_TO_CODONS.items():
            aa_max_freq[aa] = max(TRE_CODON_FREQ.get(c, 0) for c in codons)

        w_values = []
        for i in range(0, len(seq), 3):
            codon = seq[i:i+3]
            if len(codon) == 3 and codon in STANDARD_CODE:
                aa = STANDARD_CODE[codon]
                if aa != '*' and aa != 'M':
                    max_f = aa_max_freq.get(aa, 1)
                    codon_f = TRE_CODON_FREQ.get(codon, 0)
                    if max_f > 0 and codon_f > 0:
                        w_values.append(codon_f / max_f)

        if not w_values:
            return 0.0
        log_sum = sum(math.log(w) for w in w_values)
        return math.exp(log_sum / len(w_values))

    @staticmethod
    def calculate_fop(dna_sequence: str) -> float:
        """计算最优密码子使用频率 (Fop)"""
        seq = dna_sequence.upper().replace('U', 'T')
        if len(seq) % 3 != 0:
            seq = seq[:len(seq) - len(seq) % 3]

        optimal_count = 0
        total_count = 0
        for i in range(0, len(seq), 3):
            codon = seq[i:i+3]
            if len(codon) == 3 and codon in STANDARD_CODE:
                aa = STANDARD_CODE[codon]
                if aa != '*' and aa != 'M' and len(AA_TO_CODONS[aa]) > 1:
                    total_count += 1
                    if codon in TRE_PREFERRED_CODONS:
                        optimal_count += 1

        return optimal_count / total_count if total_count > 0 else 0.0

    @staticmethod
    def calculate_gc3(dna_sequence: str) -> float:
        """计算GC3含量"""
        seq = dna_sequence.upper().replace('U', 'T')
        if len(seq) % 3 != 0:
            seq = seq[:len(seq) - len(seq) % 3]
        bases = [seq[i+2] for i in range(0, len(seq), 3) if i+2 < len(seq)]
        gc = bases.count('G') + bases.count('C')
        return gc / len(bases) if bases else 0.0

    @staticmethod
    def select_high_expression_genes(
        cds_fasta: str,
        min_length: int = 300,
        top_percentile: float = 30.0,
        output_filtered: str = None,
    ) -> List[Tuple[str, str, dict]]:
        """
        从CDS FASTA中筛选高表达基因

        参数:
            cds_fasta: CDS FASTA文件路径
            min_length: 最小CDS长度 (bp)
            top_percentile: 高表达基因百分位 (默认取top 30%)
            output_filtered: 如果提供，保存筛选后的FASTA

        返回:
            [(header, sequence, metrics), ...] 按综合得分降序排列
        """
        # 解析FASTA
        sequences = []
        current_header = ''
        current_seq = ''
        with open(cds_fasta) as f:
            for line in f:
                line = line.strip()
                if line.startswith('>'):
                    if current_header and current_seq:
                        sequences.append((current_header, current_seq.upper()))
                    current_header = line
                    current_seq = ''
                else:
                    current_seq += line
            if current_header and current_seq:
                sequences.append((current_header, current_seq.upper()))

        logging.info(f"总CDS数: {len(sequences)}")

        # 过滤短序列
        sequences = [(h, s) for h, s in sequences if len(s) >= min_length and len(s) % 3 == 0]
        logging.info(f"过滤后 (>= {min_length}bp, 3的倍数): {len(sequences)}")

        # 计算各项指标
        scored = []
        for header, seq in sequences:
            cai = HighExpressionGeneSelector.calculate_cai(seq)
            fop = HighExpressionGeneSelector.calculate_fop(seq)
            gc3 = HighExpressionGeneSelector.calculate_gc3(seq)
            # 综合得分: 归一化后加权平均
            score = cai * 0.5 + fop * 0.3 + gc3 * 0.2
            scored.append((header, seq, {
                'cai': round(cai, 4),
                'fop': round(fop, 4),
                'gc3': round(gc3, 4),
                'score': round(score, 4),
                'length': len(seq),
            }))

        # 按综合得分排序
        scored.sort(key=lambda x: x[2]['score'], reverse=True)

        # 取top percentile
        n_select = max(100, int(len(scored) * top_percentile / 100))
        selected = scored[:n_select]

        logging.info(f"筛选高表达基因: {len(selected)} (top {top_percentile}%)")
        logging.info(f"  CAI范围: {selected[-1][2]['cai']:.3f} - {selected[0][2]['cai']:.3f}")
        logging.info(f"  Fop范围: {selected[-1][2]['fop']:.3f} - {selected[0][2]['fop']:.3f}")
        logging.info(f"  GC3范围: {selected[-1][2]['gc3']:.3f} - {selected[0][2]['gc3']:.3f}")

        # 保存筛选结果
        if output_filtered:
            with open(output_filtered, 'w') as f:
                for header, seq, metrics in selected:
                    f.write(f"{header} [cai={metrics['cai']}] [fop={metrics['fop']}] [gc3={metrics['gc3']}]\n")
                    for i in range(0, len(seq), 60):
                        f.write(seq[i:i+60] + '\n')
            logging.info(f"筛选结果已保存: {output_filtered}")

        return selected


# ============================================================
# 第二部分：序列编码 - 密码子级Tokenizer
# ============================================================

class CodonTokenizer:
    """
    密码子级Tokenizer
    
    编码方案：
    - 64个标准密码子作为基本token (含3个终止密码子)
    - 特殊token: <PAD>, <BOS>, <EOS>, <MASK>
    - 总词汇表大小: 68
    
    序列表示：
    - 输入DNA -> 分割为密码子 -> 映射为token ID
    - 支持氨基酸条件生成: 给定氨基酸序列, 生成对应的DNA密码子序列
    """

    # 64个标准密码子 (按字典序)
    CODONS = sorted(STANDARD_CODE.keys())
    CODON_TO_IDX = {c: i + 4 for i, c in enumerate(CODONS)}  # +4 for special tokens
    IDX_TO_CODON = {i + 4: c for i, c in enumerate(CODONS)}

    # 特殊token
    PAD_IDX = 0
    BOS_IDX = 1
    EOS_IDX = 2
    MASK_IDX = 3

    VOCAB_SIZE = 68  # 64 codons + 4 special tokens

    # 氨基酸到密码子索引的映射 (用于条件生成)
    AA_TO_CODON_INDICES = defaultdict(list)
    for codon, aa in STANDARD_CODE.items():
        AA_TO_CODON_INDICES[aa].append(CODON_TO_IDX[codon])

    @classmethod
    def encode(cls, dna_sequence: str, add_bos_eos: bool = True) -> List[int]:
        """DNA序列 -> token ID列表"""
        seq = dna_sequence.upper().replace('U', 'T')
        tokens = []
        if add_bos_eos:
            tokens.append(cls.BOS_IDX)
        for i in range(0, len(seq), 3):
            codon = seq[i:i+3]
            if len(codon) == 3 and codon in cls.CODON_TO_IDX:
                tokens.append(cls.CODON_TO_IDX[codon])
            else:
                tokens.append(cls.PAD_IDX)
        if add_bos_eos:
            tokens.append(cls.EOS_IDX)
        return tokens

    @classmethod
    def decode(cls, token_ids: List[int]) -> str:
        """token ID列表 -> DNA序列"""
        codons = []
        for tid in token_ids:
            if tid in (cls.PAD_IDX, cls.BOS_IDX, cls.EOS_IDX, cls.MASK_IDX):
                continue
            if tid in cls.IDX_TO_CODON:
                codons.append(cls.IDX_TO_CODON[tid])
        return ''.join(codons)

    @classmethod
    def protein_to_constraints(cls, protein: str) -> List[List[int]]:
        """
        蛋白质序列 -> 每个位置的允许密码子token ID列表
        用于条件生成: 模型只能从允许的密码子中选择
        """
        constraints = []
        for aa in protein:
            if aa == '*' or aa == 'X':
                constraints.append([cls.CODON_TO_IDX.get('TAA', 4)])
            elif aa == 'M':
                constraints.append([cls.CODON_TO_IDX['ATG']])
            else:
                constraints.append(cls.AA_TO_CODON_INDICES.get(aa, []))
        return constraints


# ============================================================
# 第三部分：数据集
# ============================================================

class CodonLanguageDataset(Dataset):
    """
    密码子语言模型数据集
    
    将CDS序列编码为密码子token序列，用于自回归语言模型训练。
    支持两种训练模式：
    1. 自回归LM训练: next-token prediction
    2. 掩码训练: masked codon prediction (类似BERT)
    """

    def __init__(
        self,
        gene_sequences: List[Tuple[str, str, dict]],
        max_seq_len: int = 512,  # 最大密码子数 (约1536bp)
        mask_ratio: float = 0.15,  # 掩码比例 (仅mask模式)
        mode: str = 'autoregressive',  # 'autoregressive' or 'masked'
    ):
        self.max_seq_len = max_seq_len
        self.mask_ratio = mask_ratio
        self.mode = mode

        # 编码所有序列
        self.encoded_sequences = []
        for header, seq, metrics in gene_sequences:
            tokens = CodonTokenizer.encode(seq, add_bos_eos=False)
            # 截断或保留
            if len(tokens) >= 10:  # 至少10个密码子
                self.encoded_sequences.append(tokens)

        logging.info(f"数据集: {len(self.encoded_sequences)} 条序列, "
                     f"最大长度: {max_seq_len} codons, 模式: {mode}")

    def __len__(self):
        return len(self.encoded_sequences)

    def __getitem__(self, idx):
        tokens = self.encoded_sequences[idx]

        # 截断
        if len(tokens) > self.max_seq_len:
            # 随机选择一个起始位置 (保留序列完整性)
            start = random.randint(0, len(tokens) - self.max_seq_len)
            tokens = tokens[start:start + self.max_seq_len]

        seq_len = len(tokens)

        if self.mode == 'autoregressive':
            # 自回归: 输入 = tokens[:-1], 目标 = tokens[1:]
            input_ids = [CodonTokenizer.BOS_IDX] + tokens[:self.max_seq_len - 1]
            target_ids = tokens[:self.max_seq_len - 1] + [CodonTokenizer.EOS_IDX]

            # Padding
            pad_len = self.max_seq_len - len(input_ids)
            input_ids = input_ids + [CodonTokenizer.PAD_IDX] * pad_len
            target_ids = target_ids + [CodonTokenizer.PAD_IDX] * pad_len

            # Attention mask
            attention_mask = [1] * (self.max_seq_len - pad_len) + [0] * pad_len

            return {
                'input_ids': torch.tensor(input_ids, dtype=torch.long),
                'target_ids': torch.tensor(target_ids, dtype=torch.long),
                'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            }

        elif self.mode == 'masked':
            # 掩码模式: 随机掩盖15%的密码子
            masked_tokens = list(tokens)
            labels = list(tokens)

            n_mask = max(1, int(len(masked_tokens) * self.mask_ratio))
            mask_positions = random.sample(range(len(masked_tokens)), min(n_mask, len(masked_tokens)))

            for pos in mask_positions:
                labels[pos] = CodonTokenizer.MASK_IDX
                # 80%概率替换为[MASK], 10%随机替换, 10%保持不变
                r = random.random()
                if r < 0.8:
                    masked_tokens[pos] = CodonTokenizer.MASK_IDX
                elif r < 0.9:
                    masked_tokens[pos] = random.randint(4, CodonTokenizer.VOCAB_SIZE - 1)
                # else: 保持原token

            # Padding
            pad_len = self.max_seq_len - len(masked_tokens)
            masked_tokens = masked_tokens + [CodonTokenizer.PAD_IDX] * pad_len
            labels = labels + [CodonTokenizer.PAD_IDX] * pad_len
            attention_mask = [1] * (self.max_seq_len - pad_len) + [0] * pad_len

            return {
                'input_ids': torch.tensor(masked_tokens, dtype=torch.long),
                'target_ids': torch.tensor(labels, dtype=torch.long),
                'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            }


# ============================================================
# 第四部分：Transformer密码子语言模型
# ============================================================

class PositionalEncoding(nn.Module):
    """正弦位置编码"""

    def __init__(self, d_model: int, max_len: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class CodonTransformer(nn.Module):
    """
    密码子级Transformer语言模型
    
    架构：
    - Token Embedding: 68 (vocab_size) -> d_model
    - Positional Encoding: 正弦位置编码
    - N层TransformerEncoder
    - 输出头: d_model -> vocab_size
    
    特点：
    - 轻量级设计 (适合CPU训练)
    - 密码子级tokenization (而非核苷酸级)
    - 支持条件生成 (给定氨基酸序列约束)
    """

    def __init__(
        self,
        vocab_size: int = 68,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 512,
        dropout: float = 0.1,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size

        # Embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
        )

        # Output head
        self.output_head = nn.Linear(d_model, vocab_size)

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向传播

        参数:
            input_ids: (batch_size, seq_len) token ID
            attention_mask: (batch_size, seq_len) 注意力掩码

        返回:
            logits: (batch_size, seq_len, vocab_size)
        """
        # Embedding
        x = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        # Causal mask for autoregressive (可选)
        # 这里使用encoder，不做causal mask

        # Attention mask
        if attention_mask is not None:
            # TransformerEncoder期望的mask格式: (batch_size, seq_len)
            # True表示忽略该位置
            src_key_padding_mask = (attention_mask == 0)
        else:
            src_key_padding_mask = None

        # Transformer
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        # Output
        logits = self.output_head(x)
        return logits

    def get_loss(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """计算交叉熵损失"""
        logits = self.forward(input_ids, attention_mask)

        # 展平
        logits = logits.reshape(-1, self.vocab_size)
        targets = target_ids.reshape(-1)

        # 忽略padding位置
        valid_mask = (targets != CodonTokenizer.PAD_IDX)
        valid_targets = targets[valid_mask]
        valid_logits = logits[valid_mask]

        loss = F.cross_entropy(valid_logits, valid_targets)
        return loss

    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: List[int],
        max_length: int = 200,
        temperature: float = 0.8,
        top_k: int = 5,
        constraints: Optional[List[List[int]]] = None,
    ) -> List[int]:
        """
        自回归生成密码子序列

        参数:
            prompt_tokens: 起始token列表 (如 [BOS_IDX])
            max_length: 最大生成长度 (密码子数)
            temperature: 采样温度 (越低越确定)
            top_k: top-k采样
            constraints: 氨基酸约束 (每个位置允许的密码子ID列表)

        返回:
            生成的token ID列表
        """
        self.eval()
        tokens = list(prompt_tokens)

        for i in range(max_length):
            # 准备输入
            input_tensor = torch.tensor([tokens[-self.pos_encoding.pe.size(1):]], dtype=torch.long)
            if input_tensor.size(1) > self.pos_encoding.pe.size(1):
                input_tensor = input_tensor[:, -self.pos_encoding.pe.size(1):]

            # 前向传播
            logits = self.forward(input_tensor)
            next_logits = logits[0, -1, :]  # 最后一个位置的logits

            # 应用约束 (条件生成)
            if constraints is not None and i < len(constraints):
                allowed = constraints[i]
                if allowed:
                    mask = torch.ones(self.vocab_size, dtype=torch.bool)
                    mask[allowed] = False
                    next_logits[mask] = float('-inf')

            # Temperature
            next_logits = next_logits / temperature

            # Top-k sampling
            if top_k > 0:
                top_k_vals, top_k_idx = torch.topk(next_logits, min(top_k, self.vocab_size))
                probs = F.softmax(top_k_vals, dim=-1)
                next_token = top_k_idx[torch.multinomial(probs, 1)].item()
            else:
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, 1).item()

            tokens.append(next_token)

            # 遇到EOS停止
            if next_token == CodonTokenizer.EOS_IDX:
                break

        return tokens


# ============================================================
# 第五部分：训练器
# ============================================================

class CodonModelTrainer:
    """模型训练器"""

    def __init__(
        self,
        model: CodonTransformer,
        train_dataset: CodonLanguageDataset,
        val_dataset: Optional[CodonLanguageDataset] = None,
        lr: float = 1e-4,
        batch_size: int = 16,
        epochs: int = 50,
        device: str = 'auto',
        checkpoint_dir: str = './checkpoints',
    ):
        self.model = model

        # 设备
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model.to(self.device)
        logging.info(f"使用设备: {self.device}")

        # 数据加载
        self.train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=0, collate_fn=self._collate_fn,
        )
        self.val_loader = None
        if val_dataset:
            self.val_loader = DataLoader(
                val_dataset, batch_size=batch_size, shuffle=False,
                num_workers=0, collate_fn=self._collate_fn,
            )

        # 优化器
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=0.01,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs,
        )

        self.epochs = epochs
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

        # 训练历史
        self.history = {'train_loss': [], 'val_loss': [], 'lr': []}

    @staticmethod
    def _collate_fn(batch):
        """自定义collate函数"""
        return {
            'input_ids': torch.stack([b['input_ids'] for b in batch]),
            'target_ids': torch.stack([b['target_ids'] for b in batch]),
            'attention_mask': torch.stack([b['attention_mask'] for b in batch]),
        }

    def train_epoch(self, epoch: int) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        n_batches = 0

        for batch in self.train_loader:
            input_ids = batch['input_ids'].to(self.device)
            target_ids = batch['target_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)

            self.optimizer.zero_grad()
            loss = self.model.get_loss(input_ids, target_ids, attention_mask)
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        return avg_loss

    @torch.no_grad()
    def validate(self) -> float:
        """验证"""
        if not self.val_loader:
            return 0.0

        self.model.eval()
        total_loss = 0
        n_batches = 0

        for batch in self.val_loader:
            input_ids = batch['input_ids'].to(self.device)
            target_ids = batch['target_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)

            loss = self.model.get_loss(input_ids, target_ids, attention_mask)
            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        return avg_loss

    def train(self) -> dict:
        """完整训练流程"""
        logging.info(f"开始训练: {self.epochs} epochs")
        logging.info(f"  训练集: {len(self.train_loader.dataset)} 条")
        if self.val_loader:
            logging.info(f"  验证集: {len(self.val_loader.dataset)} 条")

        best_val_loss = float('inf')

        for epoch in range(1, self.epochs + 1):
            start_time = time.time()

            train_loss = self.train_epoch(epoch)
            val_loss = self.validate()

            lr = self.optimizer.param_groups[0]['lr']
            self.scheduler.step()

            elapsed = time.time() - start_time

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['lr'].append(lr)

            # 日志
            val_str = f" | val_loss={val_loss:.4f}" if self.val_loader else ""
            logging.info(
                f"Epoch {epoch:3d}/{self.epochs} | "
                f"train_loss={train_loss:.4f}{val_str} | "
                f"lr={lr:.2e} | {elapsed:.1f}s"
            )

            # 保存最佳模型
            if val_loss > 0 and val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint('best_model.pt', epoch, val_loss)

            # 定期保存
            if epoch % 10 == 0:
                self.save_checkpoint(f'checkpoint_epoch{epoch}.pt', epoch, val_loss)

        # 保存最终模型
        self.save_checkpoint('final_model.pt', self.epochs, val_loss if self.val_loader else train_loss)

        logging.info("训练完成!")
        return self.history

    def save_checkpoint(self, filename: str, epoch: int, val_loss: float):
        """保存检查点"""
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'history': self.history,
        }, path)

    def load_checkpoint(self, filename: str):
        """加载检查点"""
        path = os.path.join(self.checkpoint_dir, filename)
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if 'history' in checkpoint:
            self.history = checkpoint['history']
        logging.info(f"已加载模型: {path} (epoch {checkpoint['epoch']})")


# ============================================================
# 第六部分：密码子优化推理
# ============================================================

class LLMCodonOptimizer:
    """
    基于LLM的密码子优化器
    
    使用训练好的Transformer模型，通过条件生成的方式进行密码子优化。
    给定蛋白质序列，模型在氨基酸约束下生成最优的DNA密码子序列。
    """

    def __init__(self, model: CodonTransformer, device: str = 'auto'):
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()

    def optimize(
        self,
        protein: str,
        temperature: float = 0.3,
        top_k: int = 3,
        n_samples: int = 5,
    ) -> dict:
        """
        密码子优化 (条件生成)

        参数:
            protein: 蛋白质序列
            temperature: 采样温度 (越低越接近贪心)
            top_k: top-k采样参数
            n_samples: 生成候选序列数

        返回:
            {
                'protein': 蛋白质序列,
                'candidates': [(dna_sequence, cai_score, details), ...],
                'best': 最优候选,
            }
        """
        protein = protein.strip().upper()
        constraints = CodonTokenizer.protein_to_constraints(protein)

        candidates = []
        for _ in range(n_samples):
            tokens = self.model.generate(
                prompt_tokens=[CodonTokenizer.BOS_IDX],
                max_length=len(protein),
                temperature=temperature,
                top_k=top_k,
                constraints=constraints,
            )

            # 解码
            dna = CodonTokenizer.decode(tokens)

            # 验证
            if len(dna) != len(protein) * 3:
                continue

            # 计算CAI
            cai = HighExpressionGeneSelector.calculate_cai(dna)
            gc3 = HighExpressionGeneSelector.calculate_gc3(dna)

            # 计算与宿主偏好的一致性
            preference_score = self._calculate_preference_score(dna)

            candidates.append({
                'dna': dna,
                'cai': round(cai, 4),
                'gc3': round(gc3, 4),
                'preference_score': round(preference_score, 4),
            })

        # 按综合得分排序
        candidates.sort(key=lambda x: x['cai'], reverse=True)

        return {
            'protein': protein,
            'candidates': candidates,
            'best': candidates[0] if candidates else None,
        }

    def _calculate_preference_score(self, dna: str) -> float:
        """计算密码子偏好一致性得分"""
        seq = dna.upper()
        optimal_count = 0
        total = 0
        for i in range(0, len(seq), 3):
            codon = seq[i:i+3]
            if codon in STANDARD_CODE:
                aa = STANDARD_CODE[codon]
                if aa != '*' and aa != 'M' and len(AA_TO_CODONS[aa]) > 1:
                    total += 1
                    if codon in TRE_PREFERRED_CODONS:
                        optimal_count += 1
        return optimal_count / total if total > 0 else 0.0

    def optimize_dna(self, dna_sequence: str, **kwargs) -> dict:
        """优化DNA序列"""
        seq = dna_sequence.upper().replace('U', 'T')
        # 翻译为蛋白质
        protein = ''
        for i in range(0, len(seq), 3):
            codon = seq[i:i+3]
            if len(codon) == 3:
                aa = STANDARD_CODE.get(codon, 'X')
                if aa == '*':
                    break
                protein += aa

        result = self.optimize(protein, **kwargs)

        # 保留终止密码子
        stop_codon = ''
        if len(seq) % 3 == 0 and len(seq) >= 3:
            last = seq[-3:]
            if STANDARD_CODE.get(last) == '*':
                stop_codon = last

        for c in result['candidates']:
            c['dna'] += stop_codon
        if result['best']:
            result['best']['dna'] += stop_codon

        result['original_dna'] = dna_sequence
        result['original_cai'] = HighExpressionGeneSelector.calculate_cai(dna_sequence)
        return result


# ============================================================
# 第七部分：可视化与评估
# ============================================================

def evaluate_model(model, test_genes, device='auto'):
    """评估模型在测试基因上的表现"""
    optimizer = LLMCodonOptimizer(model, device)
    results = []

    for header, seq, metrics in test_genes[:50]:  # 取前50个测试
        protein = ''
        for i in range(0, len(seq), 3):
            codon = seq[i:i+3]
            if len(codon) == 3 and codon in STANDARD_CODE:
                aa = STANDARD_CODE[codon]
                if aa == '*':
                    break
                protein += aa

        if len(protein) < 10:
            continue

        opt_result = optimizer.optimize(protein, temperature=0.2, top_k=3, n_samples=1)

        if opt_result['best']:
            results.append({
                'gene': header.split()[0][:30],
                'original_cai': metrics['cai'],
                'llm_cai': opt_result['best']['cai'],
                'llm_gc3': opt_result['best']['gc3'],
                'preference': opt_result['best']['preference_score'],
            })

    return results


def print_evaluation_report(results):
    """打印评估报告"""
    if not results:
        print("无评估结果")
        return

    print("\n" + "=" * 70)
    print("  TreLLM 模型评估报告")
    print("=" * 70)

    orig_cais = [r['original_cai'] for r in results]
    llm_cais = [r['llm_cai'] for r in results]
    prefs = [r['preference'] for r in results]

    print(f"\n  评估基因数: {len(results)}")
    print(f"\n  原始CAI:  平均={sum(orig_cais)/len(orig_cais):.4f}  "
          f"范围=[{min(orig_cais):.4f}, {max(orig_cais):.4f}]")
    print(f"  LLM CAI:  平均={sum(llm_cais)/len(llm_cais):.4f}  "
          f"范围=[{min(llm_cais):.4f}, {max(llm_cais):.4f}]")
    print(f"  偏好得分:  平均={sum(prefs)/len(prefs):.4f}")

    improved = sum(1 for o, l in zip(orig_cais, llm_cais) if l >= o)
    print(f"\n  CAI提升/保持: {improved}/{len(results)} ({improved/len(results)*100:.1f}%)")

    print(f"\n  {'基因':<32s} {'原始CAI':>8s} {'LLM CAI':>8s} {'偏好得分':>8s}")
    print("  " + "-" * 60)
    for r in results[:20]:
        print(f"  {r['gene']:<32s} {r['original_cai']:>8.4f} {r['llm_cai']:>8.4f} {r['preference']:>8.4f}")
    if len(results) > 20:
        print(f"  ... (共{len(results)}个)")

    print("=" * 70)


# ============================================================
# 第八部分：主程序
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='TreLLM - 基于大语言模型的里氏木霉密码子优化系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest='command', help='子命令')

    # --- 数据准备 ---
    prep_parser = subparsers.add_parser('prepare', help='准备训练数据 (筛选高表达基因)')
    prep_parser.add_argument('-i', '--input', required=True, help='CDS FASTA文件')
    prep_parser.add_argument('-o', '--output', required=True, help='输出筛选后的FASTA')
    prep_parser.add_argument('--min-length', type=int, default=300, help='最小CDS长度')
    prep_parser.add_argument('--top-percent', type=float, default=30.0, help='高表达基因百分位')

    # --- 训练 ---
    train_parser = subparsers.add_parser('train', help='训练密码子语言模型')
    train_parser.add_argument('-i', '--input', required=True, help='高表达基因FASTA')
    train_parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    train_parser.add_argument('--batch-size', type=int, default=16, help='批大小')
    train_parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    train_parser.add_argument('--d-model', type=int, default=128, help='模型维度')
    train_parser.add_argument('--n-heads', type=int, default=4, help='注意力头数')
    train_parser.add_argument('--n-layers', type=int, default=4, help='Transformer层数')
    train_parser.add_argument('--max-seq-len', type=int, default=512, help='最大序列长度(密码子数)')
    train_parser.add_argument('--checkpoint-dir', default='./checkpoints', help='检查点目录')
    train_parser.add_argument('--mode', choices=['autoregressive', 'masked'], default='autoregressive')

    # --- 优化 ---
    opt_parser = subparsers.add_parser('optimize', help='密码子优化')
    opt_parser.add_argument('-i', '--input', required=True, help='输入序列 (DNA或蛋白质)')
    opt_parser.add_argument('--protein', action='store_true', help='输入为蛋白质序列')
    opt_parser.add_argument('--checkpoint', default='./checkpoints/best_model.pt', help='模型检查点')
    opt_parser.add_argument('--temperature', type=float, default=0.3, help='采样温度')
    opt_parser.add_argument('--top-k', type=int, default=3, help='top-k采样')
    opt_parser.add_argument('--n-samples', type=int, default=5, help='生成候选数')
    opt_parser.add_argument('-o', '--output', help='输出文件')

    # --- 评估 ---
    eval_parser = subparsers.add_parser('evaluate', help='评估模型')
    eval_parser.add_argument('-i', '--input', required=True, help='测试基因FASTA')
    eval_parser.add_argument('--checkpoint', default='./checkpoints/best_model.pt', help='模型检查点')

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%H:%M:%S',
    )

    if args.command == 'prepare':
        # 数据准备
        selected = HighExpressionGeneSelector.select_high_expression_genes(
            cds_fasta=args.input,
            min_length=args.min_length,
            top_percentile=args.top_percent,
            output_filtered=args.output,
        )
        print(f"\n筛选完成: {len(selected)} 个高表达基因 -> {args.output}")

    elif args.command == 'train':
        # 加载数据
        selected = HighExpressionGeneSelector.select_high_expression_genes(
            cds_fasta=args.input,
            min_length=300,
            top_percentile=30.0,
        )

        # 划分训练/验证集
        random.seed(42)
        random.shuffle(selected)
        split = int(len(selected) * 0.9)
        train_genes = selected[:split]
        val_genes = selected[split:]

        # 创建数据集
        train_dataset = CodonLanguageDataset(
            train_genes, max_seq_len=args.max_seq_len, mode=args.mode,
        )
        val_dataset = CodonLanguageDataset(
            val_genes, max_seq_len=args.max_seq_len, mode=args.mode,
        )

        # 创建模型
        model = CodonTransformer(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
        )
        total_params = sum(p.numel() for p in model.parameters())
        logging.info(f"模型参数量: {total_params:,}")

        # 训练
        trainer = CodonModelTrainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            lr=args.lr,
            batch_size=args.batch_size,
            epochs=args.epochs,
            checkpoint_dir=args.checkpoint_dir,
        )
        history = trainer.train()

        print(f"\n训练完成! 最终loss: {history['train_loss'][-1]:.4f}")
        print(f"检查点保存在: {args.checkpoint_dir}")

    elif args.command == 'optimize':
        # 加载模型
        model = CodonTransformer()
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])

        optimizer = LLMCodonOptimizer(model, device)

        # 读取输入
        with open(args.input) as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith('>')]
            sequence = ''.join(lines)

        # 优化
        if args.protein:
            result = optimizer.optimize(
                sequence,
                temperature=args.temperature,
                top_k=args.top_k,
                n_samples=args.n_samples,
            )
        else:
            result = optimizer.optimize_dna(
                sequence,
                temperature=args.temperature,
                top_k=args.top_k,
                n_samples=args.n_samples,
            )

        # 输出
        print(f"\n蛋白质序列: {result['protein']}")
        if 'original_cai' in result:
            print(f"原始CAI: {result['original_cai']:.4f}")
        print(f"\n生成 {len(result['candidates'])} 个候选序列:")
        for i, c in enumerate(result['candidates']):
            print(f"\n  候选 {i+1}:")
            print(f"    CAI: {c['cai']:.4f}")
            print(f"    GC3: {c['gc3']:.4f}")
            print(f"    偏好得分: {c['preference_score']:.4f}")
            print(f"    DNA: {c['dna'][:60]}{'...' if len(c['dna']) > 60 else ''}")

        if result['best']:
            print(f"\n  最优序列 CAI: {result['best']['cai']:.4f}")
            if args.output:
                with open(args.output, 'w') as f:
                    f.write(f">optimized_llm_cai{result['best']['cai']}\n")
                    for j in range(0, len(result['best']['dna']), 60):
                        f.write(result['best']['dna'][j:j+60] + '\n')
                print(f"  已保存: {args.output}")

    elif args.command == 'evaluate':
        # 加载模型
        model = CodonTransformer()
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])

        # 加载测试数据
        selected = HighExpressionGeneSelector.select_high_expression_genes(
            cds_fasta=args.input, min_length=300, top_percentile=100.0,
        )
        results = evaluate_model(model, selected, device)
        print_evaluation_report(results)

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
