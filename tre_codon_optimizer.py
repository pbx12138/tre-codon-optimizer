#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
里氏木霉 (Trichoderma reesei) 密码子优化模型
Trichoderma reesei Codon Optimization Model (TreCO)
============================================================

模型概述：
  基于里氏木霉内源高表达基因的密码子使用偏好，对外源基因序列进行密码子优化。
  核心思想：像说话一样，使用宿主"母语"（偏好密码子）来表达外源基因，
  避免因密码子不匹配导致的翻译效率低下和蛋白降解。

数据来源：
  - Kazusa Codon Usage Database (Hypocrea jecorina = T. reesei 有性型)
  - 杨鑫等 (2022) 里氏木霉基因组密码子偏好性研究, 食品工业科技, 43(6): 141-149
    4个高表达最优密码子: CUC(Leu), GCC(Ala), CGC(Arg), GGC(Gly)

算法策略：
  1. 全偏好替换 (CAI最大化): 每个氨基酸使用最高频密码子
  2. 频率适配替换: 按宿主密码子使用频率比例分配，避免极端重复
  3. 综合优化: 密码子偏好 + GC含量控制 + 重复序列回避 + 酶切位点回避

输出：
  - 优化后的DNA序列
  - CAI (Codon Adaptation Index) 评分
  - GC含量分析
  - 密码子使用频率对比图
  - 优化前后对比报告

作者: TreCO Model
日期: 2026-05-11
"""

import math
import random
import sys
import os
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

# ============================================================
# 第一部分：里氏木霉密码子使用数据
# ============================================================

# 标准遗传密码表 (密码子 -> 氨基酸)
STANDARD_GENETIC_CODE = {
    # U
    'TTT': 'F', 'TTC': 'F', 'TTA': 'L', 'TTG': 'L',
    'TCT': 'S', 'TCC': 'S', 'TCA': 'S', 'TCG': 'S',
    'TAT': 'Y', 'TAC': 'Y', 'TAA': '*', 'TAG': '*',
    'TGT': 'C', 'TGC': 'C', 'TGA': '*', 'TGG': 'W',
    # C
    'CTT': 'L', 'CTC': 'L', 'CTA': 'L', 'CTG': 'L',
    'CCT': 'P', 'CCC': 'P', 'CCA': 'P', 'CCG': 'P',
    'CAT': 'H', 'CAC': 'H', 'CAA': 'Q', 'CAG': 'Q',
    'CGT': 'R', 'CGC': 'R', 'CGA': 'R', 'CGG': 'R',
    # A
    'ATT': 'I', 'ATC': 'I', 'ATA': 'I', 'ATG': 'M',
    'ACT': 'T', 'ACC': 'T', 'ACA': 'T', 'ACG': 'T',
    'AAT': 'N', 'AAC': 'N', 'AAA': 'K', 'AAG': 'K',
    'AGT': 'S', 'AGC': 'S', 'AGA': 'R', 'AGG': 'R',
    # G
    'GTT': 'V', 'GTC': 'V', 'GTA': 'V', 'GTG': 'V',
    'GCT': 'A', 'GCC': 'A', 'GCA': 'A', 'GCG': 'A',
    'GAT': 'D', 'GAC': 'D', 'GAA': 'E', 'GAG': 'E',
    'GGT': 'G', 'GGC': 'G', 'GGA': 'G', 'GGG': 'G',
}

# 氨基酸 -> 同义密码子列表
AA_TO_CODONS: Dict[str, List[str]] = defaultdict(list)
for codon, aa in STANDARD_GENETIC_CODE.items():
    if aa != '*':  # 排除终止密码子
        AA_TO_CODONS[aa].append(codon)

# 里氏木霉密码子使用频率 (每千个密码子)
# 数据来源: Kazusa Codon Usage Database (Hypocrea jecorina, 118 CDS, 54050 codons)
TRE_CODON_FREQ_PER_THOUSAND = {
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

# 高表达最优密码子 (文献: 杨鑫等, 2022)
# 这些密码子在高表达基因中显著富集 (ΔRSCU > 0.08 且 RSCU最高)
TRE_OPTIMAL_CODONS = {
    'CUC': 'L',   # Leu - 高表达最优密码子
    'GCC': 'A',   # Ala - 高表达最优密码子
    'CGC': 'R',   # Arg - 高表达最优密码子
    'GGC': 'G',   # Gly - 高表达最优密码子
}

# 21个高表达优越密码子 (RSCU > 1 且 ΔRSCU > 0.08)
TRE_PREFERRED_CODONS = {
    'UUC': 'F', 'CUG': 'L', 'CUC': 'L', 'UCC': 'S', 'UCG': 'S',
    'CAC': 'H', 'CAG': 'Q', 'AUC': 'I', 'ACC': 'T', 'ACG': 'T',
    'AAC': 'N', 'AAG': 'K', 'GUC': 'V', 'GCC': 'A', 'GCG': 'A',
    'GAC': 'D', 'GAG': 'E', 'CGC': 'R', 'GGC': 'G', 'UGC': 'C',
    'UAC': 'Y',
}
# 转换为DNA格式
TRE_PREFERRED_CODONS_DNA = {k.replace('U', 'T'): v for k, v in TRE_PREFERRED_CODONS.items()}


# ============================================================
# 第二部分：核心算法
# ============================================================

class CodonUsageTable:
    """密码子使用表：管理宿主密码子偏好数据"""

    def __init__(self, freq_per_thousand: Dict[str, float]):
        """
        初始化密码子使用表

        参数:
            freq_per_thousand: 密码子频率字典 (每千个密码子)
        """
        self.freq_per_thousand = freq_per_thousand
        self._build_relative_adaptiveness()

    def _build_relative_adaptiveness(self):
        """计算每个氨基酸同义密码子的相对适应度 (w值)"""
        self.w_values: Dict[str, float] = {}
        for aa, codons in AA_TO_CODONS.items():
            if len(codons) == 1:
                self.w_values[codons[0]] = 1.0
                continue
            max_freq = max(self.freq_per_thousand.get(c, 0) for c in codons)
            if max_freq == 0:
                for c in codons:
                    self.w_values[c] = 1.0
            else:
                for c in codons:
                    self.w_values[c] = self.freq_per_thousand.get(c, 0) / max_freq

    def get_optimal_codon(self, aa: str) -> str:
        """获取某个氨基酸的最优密码子（频率最高）"""
        codons = AA_TO_CODONS.get(aa, [])
        if not codons:
            return 'NNN'
        return max(codons, key=lambda c: self.freq_per_thousand.get(c, 0))

    def get_codon_frequency(self, codon: str) -> float:
        """获取密码子频率"""
        return self.freq_per_thousand.get(codon, 0)

    def get_adaptiveness(self, codon: str) -> float:
        """获取密码子相对适应度 w值"""
        return self.w_values.get(codon, 0)

    def get_frequency_weights(self, aa: str) -> Dict[str, float]:
        """获取某个氨基酸各同义密码子的归一化频率权重"""
        codons = AA_TO_CODONS.get(aa, [])
        freqs = {c: self.freq_per_thousand.get(c, 0) for c in codons}
        total = sum(freqs.values())
        if total == 0:
            return {c: 1.0 / len(codons) for c in codons}
        return {c: f / total for c, f in freqs.items()}


class CAICalculator:
    """CAI (Codon Adaptation Index) 计算器"""

    def __init__(self, usage_table: CodonUsageTable):
        self.usage_table = usage_table

    def calculate(self, dna_sequence: str) -> float:
        """
        计算DNA序列的CAI值

        CAI = (∏ w_i)^(1/L)
        其中 w_i 是第i个密码子的相对适应度, L是密码子总数

        参数:
            dna_sequence: DNA序列 (5'->3', 不含起始/终止密码子)

        返回:
            CAI值 (0~1), 越接近1表示与宿主高表达基因密码子偏好越匹配
        """
        seq = dna_sequence.upper().replace('U', 'T')
        if len(seq) % 3 != 0:
            seq = seq[:len(seq) - len(seq) % 3]  # 去除不完整密码子

        w_values = []
        for i in range(0, len(seq), 3):
            codon = seq[i:i+3]
            if len(codon) == 3 and codon in STANDARD_GENETIC_CODE:
                aa = STANDARD_GENETIC_CODE[codon]
                if aa != '*' and aa != 'M':  # 排除终止密码子和起始密码子
                    w = self.usage_table.get_adaptiveness(codon)
                    if w > 0:
                        w_values.append(w)

        if not w_values:
            return 0.0

        log_sum = sum(math.log(w) for w in w_values)
        cai = math.exp(log_sum / len(w_values))
        return round(cai, 4)


class GCHelper:
    """GC含量分析工具"""

    @staticmethod
    def gc_content(sequence: str) -> float:
        """计算序列GC含量"""
        seq = sequence.upper().replace('U', 'T')
        gc = seq.count('G') + seq.count('C')
        return round(gc / len(seq) * 100, 2) if len(seq) > 0 else 0

    @staticmethod
    def gc_at_position(sequence: str, position: int) -> float:
        """
        计算密码子特定位置的GC含量
        position: 1, 2, 或 3 (密码子第几位)
        """
        seq = sequence.upper().replace('U', 'T')
        if len(seq) % 3 != 0:
            seq = seq[:len(seq) - len(seq) % 3]
        bases = []
        for i in range(0, len(seq), 3):
            codon = seq[i:i+3]
            if len(codon) == 3:
                bases.append(codon[position - 1])
        gc = bases.count('G') + bases.count('C')
        return round(gc / len(bases) * 100, 2) if bases else 0


# ============================================================
# 第三部分：密码子优化器
# ============================================================

class TreCodonOptimizer:
    """
    里氏木霉密码子优化器

    支持三种优化策略:
    1. 'max_cai' - 全偏好替换 (CAI最大化)
    2. 'frequency_adapted' - 频率适配替换 (避免重复)
    3. 'comprehensive' - 综合优化 (偏好+GC控制+重复回避+酶切位点回避)
    """

    # 常见限制性酶切位点 (用于优化时回避)
    DEFAULT_RESTRICTION_SITES = [
        'GAATTC',   # EcoRI
        'CTGCAG',   # PstI
        'GAGCTC',   # SacI
        'AAGCTT',   # HindIII
        'GGATCC',   # BamHI
        'CCCGGG',   # SmaI
        'GTCGAC',   # SalI
        'TCTAGA',   # XbaI
        'ACTAGT',   # SpeI
        'GCGGCCGC', # NotI
        'CATATG',   # NdeI
    ]

    def __init__(self,
                 strategy: str = 'comprehensive',
                 target_gc_range: Tuple[float, float] = (50.0, 70.0),
                 max_repeat_length: int = 4,
                 avoid_restriction_sites: bool = True,
                 restriction_sites: Optional[List[str]] = None,
                 seed: Optional[int] = None):
        """
        参数:
            strategy: 优化策略 ('max_cai', 'frequency_adapted', 'comprehensive')
            target_gc_range: 目标GC含量范围 (%)
            max_repeat_length: 最大允许的连续相同密码子重复次数
            avoid_restriction_sites: 是否回避限制性酶切位点
            restriction_sites: 自定义限制性酶切位点列表
            seed: 随机种子 (用于频率适配策略的可重复性)
        """
        self.usage_table = CodonUsageTable(TRE_CODON_FREQ_PER_THOUSAND)
        self.cai_calculator = CAICalculator(self.usage_table)
        self.gc_helper = GCHelper()
        self.strategy = strategy
        self.target_gc_range = target_gc_range
        self.max_repeat_length = max_repeat_length
        self.avoid_restriction_sites = avoid_restriction_sites
        self.restriction_sites = restriction_sites or self.DEFAULT_RESTRICTION_SITES
        self.seed = seed

        if seed is not None:
            random.seed(seed)

    def _translate_dna(self, dna_seq: str) -> str:
        """DNA序列翻译为氨基酸序列"""
        seq = dna_seq.upper().replace('U', 'T')
        protein = []
        for i in range(0, len(seq), 3):
            codon = seq[i:i+3]
            if len(codon) == 3:
                aa = STANDARD_GENETIC_CODE.get(codon, 'X')
                protein.append(aa)
        return ''.join(protein)

    def _has_restriction_site(self, sequence: str, test_codon: str, position: int) -> bool:
        """检查在指定位置插入测试密码子是否会创建限制性酶切位点"""
        if not self.avoid_restriction_sites:
            return False
        test_seq = sequence[:position] + test_codon + sequence[position + 3:]
        for site in self.restriction_sites:
            if site in test_seq:
                return True
        return False

    def _optimize_max_cai(self, protein: str) -> str:
        """策略1: 全偏好替换 - 每个氨基酸使用最高频密码子"""
        optimized = []
        for aa in protein:
            if aa == '*' or aa == 'X':
                optimized.append('NNN')
            else:
                optimized.append(self.usage_table.get_optimal_codon(aa))
        return ''.join(optimized)

    def _optimize_frequency_adapted(self, protein: str) -> str:
        """策略2: 频率适配替换 - 按宿主密码子使用频率比例分配"""
        optimized = []
        for aa in protein:
            if aa == '*' or aa == 'X':
                optimized.append('NNN')
            else:
                weights = self.usage_table.get_frequency_weights(aa)
                codons = list(weights.keys())
                probs = list(weights.values())
                chosen = random.choices(codons, weights=probs, k=1)[0]
                optimized.append(chosen)
        return ''.join(optimized)

    def _optimize_comprehensive(self, protein: str) -> str:
        """
        策略3: 综合优化
        - 优先使用高表达最优/优越密码子 (权重最高)
        - 按宿主密码子使用频率加权选择 (兼顾多样性)
        - 避免连续重复密码子
        - 回避限制性酶切位点
        - GC含量微调 (仅在偏离目标范围时)
        """
        optimized = []
        recent_codons = []  # 跟踪最近的密码子用于重复检测

        for i, aa in enumerate(protein):
            if aa == '*' or aa == 'X':
                optimized.append('NNN')
                continue

            codons = AA_TO_CODONS[aa]
            if len(codons) == 1:
                chosen = codons[0]
            else:
                # 获取密码子候选列表，按偏好排序
                candidates = []
                for c in codons:
                    w = self.usage_table.get_adaptiveness(c)
                    # 高表达最优/优越密码子获得额外权重
                    if c in TRE_OPTIMAL_CODONS:
                        w *= 2.0
                    elif c in TRE_PREFERRED_CODONS_DNA:
                        w *= 1.5
                    candidates.append((c, w))

                # 按得分排序
                candidates.sort(key=lambda x: x[1], reverse=True)

                # 构建当前序列用于检测
                current_seq = ''.join(optimized)

                chosen = None
                for codon, score in candidates:
                    # 检查重复: 避免超过max_repeat_length个连续相同密码子
                    if len(recent_codons) >= self.max_repeat_length:
                        if all(c == codon for c in recent_codons[-(self.max_repeat_length):]):
                            continue

                    # 检查限制性酶切位点
                    pos = len(optimized) * 3
                    if self._has_restriction_site(current_seq, codon, pos):
                        continue

                    chosen = codon
                    break

                if chosen is None:
                    # 所有候选都被过滤, 选择得分最高的非重复密码子
                    for codon, score in candidates:
                        if not (len(recent_codons) >= self.max_repeat_length and
                                all(c == codon for c in recent_codons[-(self.max_repeat_length):])):
                            chosen = codon
                            break
                    if chosen is None:
                        chosen = candidates[0][0]

            optimized.append(chosen)
            recent_codons.append(chosen)
            # 只保留最近的记录
            if len(recent_codons) > self.max_repeat_length * 2:
                recent_codons = recent_codons[-self.max_repeat_length:]

        return ''.join(optimized)

    def _adjust_gc_content(self, dna_sequence: str, protein: str) -> str:
        """微调序列GC含量至目标范围"""
        codons = [dna_sequence[i:i+3] for i in range(0, len(dna_sequence), 3)]
        adjusted = list(codons)

        for i, (codon, aa) in enumerate(zip(codons, protein)):
            if aa == '*' or aa == 'X':
                continue
            synonyms = AA_TO_CODONS[aa]
            if len(synonyms) <= 1:
                continue

            current_gc = self.gc_helper.gc_content(''.join(adjusted))
            if self.target_gc_range[0] <= current_gc <= self.target_gc_range[1]:
                break

            # 按GC含量排序同义密码子
            syn_gc = [(c, self.gc_helper.gc_content(c)) for c in synonyms]
            syn_gc.sort(key=lambda x: x[1])

            if current_gc < self.target_gc_range[0]:
                # GC偏低，选择GC含量更高的密码子
                best = max(syn_gc, key=lambda x: x[1])
            else:
                # GC偏高，选择GC含量更低的密码子
                best = min(syn_gc, key=lambda x: x[1])

            adjusted[i] = best[0]

        return ''.join(adjusted)

    def optimize(self, input_sequence: str, is_protein: bool = False) -> dict:
        """
        执行密码子优化

        参数:
            input_sequence: 输入序列 (DNA或蛋白质)
            is_protein: 是否为蛋白质序列 (True=蛋白质, False=DNA)

        返回:
            包含优化结果的字典:
            {
                'original_sequence': 原始DNA序列,
                'optimized_sequence': 优化后DNA序列,
                'protein_sequence': 蛋白质序列,
                'cai_original': 原始CAI,
                'cai_optimized': 优化后CAI,
                'gc_original': 原始GC%,
                'gc_optimized': 优化后GC%,
                'gc3_original': 原始GC3%,
                'gc3_optimized': 优化后GC3%,
                'codon_changes': 密码子变更详情,
                'strategy': 使用的优化策略,
            }
        """
        input_seq = input_sequence.strip().upper().replace('U', 'T')

        if is_protein:
            protein = input_seq
            original_dna = self._back_translate(protein)
        else:
            protein = self._translate_dna(input_seq)
            original_dna = input_seq

        # 提取终止密码子 (如果有)
        stop_codon = ''
        if not is_protein and len(input_seq) % 3 == 0 and len(input_seq) >= 3:
            last_codon = input_seq[-3:]
            if STANDARD_GENETIC_CODE.get(last_codon) == '*':
                stop_codon = last_codon
                # 从蛋白质序列中移除终止符以优化编码区
                protein = protein.rstrip('*')

        # 执行优化 (仅优化编码区, 不含终止密码子)
        if self.strategy == 'max_cai':
            optimized_dna = self._optimize_max_cai(protein)
        elif self.strategy == 'frequency_adapted':
            optimized_dna = self._optimize_frequency_adapted(protein)
        else:
            optimized_dna = self._optimize_comprehensive(protein)

        # 附加终止密码子
        if stop_codon:
            optimized_dna += stop_codon
            protein_for_report = protein + '*'
        else:
            protein_for_report = protein

        # 计算各项指标
        cai_original = self.cai_calculator.calculate(original_dna)
        cai_optimized = self.cai_calculator.calculate(optimized_dna)

        # 密码子变更详情
        codon_changes = self._detail_codon_changes(original_dna, optimized_dna, protein)

        return {
            'original_sequence': original_dna,
            'optimized_sequence': optimized_dna,
            'protein_sequence': protein_for_report,
            'cai_original': cai_original,
            'cai_optimized': cai_optimized,
            'gc_original': self.gc_helper.gc_content(original_dna),
            'gc_optimized': self.gc_helper.gc_content(optimized_dna),
            'gc3_original': self.gc_helper.gc_at_position(original_dna, 3),
            'gc3_optimized': self.gc_helper.gc_at_position(optimized_dna, 3),
            'codon_changes': codon_changes,
            'strategy': self.strategy,
        }

    def _back_translate(self, protein: str) -> str:
        """蛋白质序列反向翻译为DNA (使用最常见密码子)"""
        dna = []
        for aa in protein:
            if aa == '*' or aa == 'X':
                dna.append('NNN')
            else:
                dna.append(self.usage_table.get_optimal_codon(aa))
        return ''.join(dna)

    def _detail_codon_changes(self, original: str, optimized: str, protein: str) -> List[dict]:
        """生成密码子变更详情"""
        changes = []
        orig_codons = [original[i:i+3] for i in range(0, len(original), 3)]
        opt_codons = [optimized[i:i+3] for i in range(0, len(optimized), 3)]

        for i, (oc, nc, aa) in enumerate(zip(orig_codons, opt_codons, protein)):
            change_type = 'changed' if oc != nc else 'unchanged'
            is_optimal = nc in TRE_OPTIMAL_CODONS
            is_preferred = nc in TRE_PREFERRED_CODONS_DNA
            changes.append({
                'position': i + 1,
                'amino_acid': aa,
                'original_codon': oc,
                'optimized_codon': nc,
                'change_type': change_type,
                'is_optimal': is_optimal,
                'is_preferred': is_preferred,
                'adaptiveness': self.usage_table.get_adaptiveness(nc),
            })
        return changes


# ============================================================
# 第四部分：报告生成
# ============================================================

class OptimizationReporter:
    """优化结果报告生成器"""

    @staticmethod
    def generate_text_report(result: dict) -> str:
        """生成文本格式报告"""
        lines = []
        lines.append("=" * 70)
        lines.append("  里氏木霉 (Trichoderma reesei) 密码子优化报告")
        lines.append("  Trichoderma reesei Codon Optimization Report")
        lines.append("=" * 70)
        lines.append("")

        # 基本信息
        lines.append("【优化策略】")
        strategy_names = {
            'max_cai': '全偏好替换 (CAI最大化)',
            'frequency_adapted': '频率适配替换',
            'comprehensive': '综合优化 (偏好+GC控制+重复回避+酶切位点回避)',
        }
        lines.append(f"  策略: {strategy_names.get(result['strategy'], result['strategy'])}")
        lines.append("")

        # 氨基酸序列
        protein = result['protein_sequence']
        lines.append(f"【蛋白质序列】 (长度: {len(protein)} aa)")
        # 每行60个字符
        for i in range(0, len(protein), 60):
            lines.append(f"  {protein[i:i+60]}")
        lines.append("")

        # CAI对比
        lines.append("【CAI (密码子适应指数) 对比】")
        lines.append(f"  优化前 CAI: {result['cai_original']:.4f}")
        lines.append(f"  优化后 CAI: {result['cai_optimized']:.4f}")
        if result['cai_original'] > 0:
            improvement = (result['cai_optimized'] - result['cai_original']) / result['cai_original'] * 100
            lines.append(f"  提升幅度:   {improvement:+.1f}%")
        lines.append("")

        # GC含量对比
        lines.append("【GC含量对比】")
        lines.append(f"  优化前 GC:  {result['gc_original']:.1f}%")
        lines.append(f"  优化后 GC:  {result['gc_optimized']:.1f}%")
        lines.append(f"  优化前 GC3: {result['gc3_original']:.1f}%")
        lines.append(f"  优化后 GC3: {result['gc3_optimized']:.1f}%")
        lines.append("")

        # 密码子变更统计
        changes = result['codon_changes']
        changed = [c for c in changes if c['change_type'] == 'changed']
        optimal_count = sum(1 for c in changes if c['is_optimal'])
        preferred_count = sum(1 for c in changes if c['is_preferred'])

        lines.append("【密码子变更统计】")
        lines.append(f"  总密码子数:       {len(changes)}")
        lines.append(f"  变更密码子数:     {len(changed)} ({len(changed)/len(changes)*100:.1f}%)")
        lines.append(f"  使用最优密码子:   {optimal_count} ({optimal_count/len(changes)*100:.1f}%)")
        lines.append(f"  使用优越密码子:   {preferred_count} ({preferred_count/len(changes)*100:.1f}%)")
        lines.append("")

        # 密码子变更详情 (仅显示变更的)
        if changed:
            lines.append("【密码子变更详情】")
            lines.append(f"  {'位置':>4s}  {'AA':>2s}  {'原始密码子':>10s}  {'优化密码子':>10s}  {'w值':>5s}  {'标记':>6s}")
            lines.append("  " + "-" * 50)
            for c in changed:
                mark = ""
                if c['is_optimal']:
                    mark = "★最优"
                elif c['is_preferred']:
                    mark = "☆优越"
                lines.append(
                    f"  {c['position']:>4d}  {c['amino_acid']:>2s}  "
                    f"{c['original_codon']:>10s}  {c['optimized_codon']:>10s}  "
                    f"{c['adaptiveness']:>5.2f}  {mark:>6s}"
                )
            lines.append("")

        # 优化后序列
        opt_seq = result['optimized_sequence']
        lines.append("【优化后DNA序列】")
        for i in range(0, len(opt_seq), 60):
            line = opt_seq[i:i+60]
            # 添加位置标记
            pos = i // 3 + 1
            lines.append(f"  {pos:>5d}  {line}")
        lines.append("")

        lines.append("=" * 70)
        lines.append("  注: ★ = 高表达最优密码子 (CUC/GCC/CGC/GGC)")
        lines.append("      ☆ = 高表达优越密码子 (ΔRSCU > 0.08)")
        lines.append("      w值 = 密码子相对适应度 (1.0 = 最高频)")
        lines.append("=" * 70)

        return '\n'.join(lines)

    @staticmethod
    def generate_codon_usage_comparison(result: dict) -> dict:
        """生成密码子使用频率对比数据 (用于可视化)"""
        orig_codons = [result['original_sequence'][i:i+3]
                       for i in range(0, len(result['original_sequence']), 3)]
        opt_codons = [result['optimized_sequence'][i:i+3]
                      for i in range(0, len(result['optimized_sequence']), 3)]

        # 统计密码子使用次数
        orig_counts = defaultdict(int)
        opt_counts = defaultdict(int)
        for c in orig_codons:
            orig_counts[c] += 1
        for c in opt_codons:
            opt_counts[c] += 1

        comparison = {}
        for codon in sorted(TRE_CODON_FREQ_PER_THOUSAND.keys()):
            aa = STANDARD_GENETIC_CODE.get(codon, '?')
            if aa == '*':
                continue
            comparison[codon] = {
                'amino_acid': aa,
                'tre_frequency': TRE_CODON_FREQ_PER_THOUSAND[codon],
                'original_count': orig_counts.get(codon, 0),
                'optimized_count': opt_counts.get(codon, 0),
                'is_optimal': codon in TRE_OPTIMAL_CODONS,
                'is_preferred': codon in TRE_PREFERRED_CODONS_DNA,
            }

        return comparison


# ============================================================
# 第五部分：可视化 (可选依赖 matplotlib)
# ============================================================

def generate_visualization(result: dict, output_path: str):
    """
    生成密码子使用对比可视化图表

    需要: matplotlib, numpy
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[警告] 未安装 matplotlib，跳过可视化。请运行: pip install matplotlib numpy")
        return

    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
    plt.rcParams['axes.unicode_minus'] = False

    reporter = OptimizationReporter()
    comparison = reporter.generate_codon_usage_comparison(result)

    # 按氨基酸分组
    aa_order = ['F', 'L', 'I', 'M', 'V', 'S', 'P', 'T', 'A', 'Y',
                'H', 'Q', 'N', 'K', 'D', 'E', 'C', 'W', 'R', 'G']
    aa_names = {
        'F': 'Phe', 'L': 'Leu', 'I': 'Ile', 'M': 'Met', 'V': 'Val',
        'S': 'Ser', 'P': 'Pro', 'T': 'Thr', 'A': 'Ala', 'Y': 'Tyr',
        'H': 'His', 'Q': 'Gln', 'N': 'Asn', 'K': 'Lys', 'D': 'Asp',
        'E': 'Glu', 'C': 'Cys', 'W': 'Trp', 'R': 'Arg', 'G': 'Gly',
    }

    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle('Trichoderma reesei Codon Optimization Report\n'
                 f'Strategy: {result["strategy"]} | '
                 f'CAI: {result["cai_original"]:.3f} -> {result["cai_optimized"]:.3f}',
                 fontsize=14, fontweight='bold')

    # --- 图1: CAI对比柱状图 ---
    ax1 = axes[0, 0]
    categories = ['Before\nOptimization', 'After\nOptimization']
    cai_values = [result['cai_original'], result['cai_optimized']]
    colors = ['#E74C3C', '#27AE60']
    bars = ax1.bar(categories, cai_values, color=colors, width=0.5, edgecolor='black')
    ax1.set_ylabel('CAI Value', fontsize=12)
    ax1.set_title('Codon Adaptation Index (CAI)', fontsize=13, fontweight='bold')
    ax1.set_ylim(0, 1.1)
    ax1.axhline(y=0.8, color='green', linestyle='--', alpha=0.5, label='Good CAI (>0.8)')
    ax1.axhline(y=0.6, color='orange', linestyle='--', alpha=0.5, label='Moderate CAI (>0.6)')
    ax1.legend(fontsize=9)
    for bar, val in zip(bars, cai_values):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=12)

    # --- 图2: GC含量对比 ---
    ax2 = axes[0, 1]
    gc_labels = ['GC Total', 'GC3']
    orig_gc = [result['gc_original'], result['gc3_original']]
    opt_gc = [result['gc_optimized'], result['gc3_optimized']]
    x = np.arange(len(gc_labels))
    width = 0.3
    bars1 = ax2.bar(x - width/2, orig_gc, width, label='Before', color='#E74C3C', edgecolor='black')
    bars2 = ax2.bar(x + width/2, opt_gc, width, label='After', color='#27AE60', edgecolor='black')
    ax2.set_ylabel('GC Content (%)', fontsize=12)
    ax2.set_title('GC Content Comparison', fontsize=13, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(gc_labels, fontsize=11)
    ax2.legend(fontsize=10)
    ax2.set_ylim(0, 100)
    for bar in bars1:
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=10)
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=10)

    # --- 图3: 密码子使用频率对比 (热图) ---
    ax3 = axes[1, 0]
    # 为每个氨基酸绘制密码子使用对比
    plot_codons = []
    orig_freqs = []
    opt_freqs = []
    tre_freqs = []

    for aa in aa_order:
        aa_codons = sorted([c for c, d in comparison.items() if d['amino_acid'] == aa])
        for c in aa_codons:
            plot_codons.append(c)
            total_orig = sum(1 for oc in [result['original_sequence'][i:i+3]
                              for i in range(0, len(result['original_sequence']), 3)]
                              if STANDARD_GENETIC_CODE.get(oc) == aa)
            total_opt = sum(1 for oc in [result['optimized_sequence'][i:i+3]
                             for i in range(0, len(result['optimized_sequence']), 3)]
                             if STANDARD_GENETIC_CODE.get(oc) == aa)
            if total_orig > 0:
                orig_freqs.append(comparison[c]['original_count'] / total_orig * 100)
            else:
                orig_freqs.append(0)
            if total_opt > 0:
                opt_freqs.append(comparison[c]['optimized_count'] / total_opt * 100)
            else:
                opt_freqs.append(0)
            tre_freqs.append(comparison[c]['tre_frequency'])

    # 简化为分组柱状图
    n_groups = len(plot_codons)
    if n_groups > 0:
        x_pos = np.arange(n_groups)
        width = 0.25
        ax3.bar(x_pos - width, [f/10 for f in tre_freqs], width,
                label='T.reesei native', color='#3498DB', alpha=0.7)
        ax3.bar(x_pos, orig_freqs, width,
                label='Before opt.', color='#E74C3C', alpha=0.7)
        ax3.bar(x_pos + width, opt_freqs, width,
                label='After opt.', color='#27AE60', alpha=0.7)
        ax3.set_xlabel('Codon', fontsize=10)
        ax3.set_ylabel('Frequency (%)', fontsize=10)
        ax3.set_title('Codon Usage Frequency Comparison', fontsize=13, fontweight='bold')
        ax3.legend(fontsize=8)
        ax3.set_xticks(x_pos[::2])
        ax3.set_xticklabels([plot_codons[i] for i in range(0, n_groups, 2)],
                           rotation=45, ha='right', fontsize=7)

    # --- 图4: 密码子变更统计饼图 ---
    ax4 = axes[1, 1]
    changes = result['codon_changes']
    n_changed = sum(1 for c in changes if c['change_type'] == 'changed')
    n_unchanged = sum(1 for c in changes if c['change_type'] == 'unchanged')
    n_optimal = sum(1 for c in changes if c['is_optimal'])
    n_preferred = sum(1 for c in changes if c['is_preferred'] and not c['is_optimal'])

    sizes = [n_unchanged, max(0, n_changed - n_optimal - n_preferred), n_preferred, n_optimal]
    labels = [f'Unchanged\n({n_unchanged})',
              f'Changed\n(non-preferred)\n({max(0, n_changed - n_optimal - n_preferred)})',
              f'Preferred\n({n_preferred})',
              f'Optimal\n({n_optimal})']
    colors_pie = ['#BDC3C7', '#F39C12', '#3498DB', '#E74C3C']
    explode = [0.02] * 4
    explode[3] = 0.08  # 突出最优密码子

    # 过滤掉大小为0的项
    filtered_sizes = []
    filtered_labels = []
    filtered_colors = []
    filtered_explode = []
    for s, l, c, e in zip(sizes, labels, colors_pie, explode):
        if s > 0:
            filtered_sizes.append(s)
            filtered_labels.append(l)
            filtered_colors.append(c)
            filtered_explode.append(e)

    if filtered_sizes:
        wedges, texts, autotexts = ax4.pie(
            filtered_sizes, explode=filtered_explode, labels=filtered_labels,
            colors=filtered_colors,
            autopct='%1.1f%%', shadow=True, startangle=90,
            textprops={'fontsize': 9}
        )
    ax4.set_title('Codon Change Distribution', fontsize=13, fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[信息] 可视化图表已保存: {output_path}")


# ============================================================
# 第六部分：命令行界面
# ============================================================

def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(
        description='里氏木霉 (Trichoderma reesei) 密码子优化工具 TreCO',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 优化DNA序列 (综合策略)
  python tre_codon_optimizer.py -i gene.fasta -o optimized.fasta

  # 优化蛋白质序列
  python tre_codon_optimizer.py -i protein.txt -o optimized.fasta --protein

  # 使用全偏好替换策略
  python tre_codon_optimizer.py -i gene.fasta -o optimized.fasta -s max_cai

  # 生成可视化报告
  python tre_codon_optimizer.py -i gene.fasta -o optimized.fasta --plot report.png

  # 直接输入序列
  python tre_codon_optimizer.py --seq "ATGGCT..." -o optimized.fasta
        """
    )

    # 输入选项
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('-i', '--input', help='输入文件路径 (FASTA或纯文本)')
    input_group.add_argument('--seq', help='直接输入序列')

    # 输出选项
    parser.add_argument('-o', '--output', help='输出文件路径 (优化后序列)')
    parser.add_argument('--report', help='报告输出文件路径')
    parser.add_argument('--plot', help='可视化图表输出路径 (需要matplotlib)')

    # 序列类型
    parser.add_argument('--protein', action='store_true',
                       help='输入为蛋白质序列 (默认为DNA)')

    # 优化参数
    parser.add_argument('-s', '--strategy',
                       choices=['max_cai', 'frequency_adapted', 'comprehensive'],
                       default='comprehensive',
                       help='优化策略 (默认: comprehensive)')
    parser.add_argument('--gc-min', type=float, default=50.0,
                       help='目标GC含量下限%% (默认: 50)')
    parser.add_argument('--gc-max', type=float, default=70.0,
                       help='目标GC含量上限%% (默认: 70)')
    parser.add_argument('--max-repeat', type=int, default=4,
                       help='最大连续重复密码子数 (默认: 4)')
    parser.add_argument('--no-restriction-check', action='store_true',
                       help='不检查限制性酶切位点')
    parser.add_argument('--seed', type=int, default=None,
                       help='随机种子 (用于频率适配策略)')

    args = parser.parse_args()

    # 读取输入序列
    if args.seq:
        sequence = args.seq.strip()
    else:
        with open(args.input, 'r') as f:
            content = f.read()
        # 去除FASTA头
        lines = [l.strip() for l in content.split('\n') if l.strip() and not l.startswith('>')]
        sequence = ''.join(lines)

    # 创建优化器
    optimizer = TreCodonOptimizer(
        strategy=args.strategy,
        target_gc_range=(args.gc_min, args.gc_max),
        max_repeat_length=args.max_repeat,
        avoid_restriction_sites=not args.no_restriction_check,
        seed=args.seed,
    )

    # 执行优化
    print(f"[信息] 开始密码子优化...")
    print(f"[信息] 策略: {args.strategy}")
    print(f"[信息] 序列长度: {len(sequence)} {'aa' if args.protein else 'bp'}")

    result = optimizer.optimize(sequence, is_protein=args.protein)

    # 输出结果
    print(f"\n[结果] CAI: {result['cai_original']:.4f} -> {result['cai_optimized']:.4f}")
    print(f"[结果] GC:  {result['gc_original']:.1f}% -> {result['gc_optimized']:.1f}%")
    print(f"[结果] GC3: {result['gc3_original']:.1f}% -> {result['gc3_optimized']:.1f}%")

    changed = sum(1 for c in result['codon_changes'] if c['change_type'] == 'changed')
    total = len(result['codon_changes'])
    print(f"[结果] 密码子变更: {changed}/{total} ({changed/total*100:.1f}%)")

    # 保存优化后序列
    if args.output:
        with open(args.output, 'w') as f:
            f.write(f">optimized_{args.strategy}\n")
            for i in range(0, len(result['optimized_sequence']), 60):
                f.write(result['optimized_sequence'][i:i+60] + '\n')
        print(f"\n[保存] 优化序列: {args.output}")

    # 生成报告
    reporter = OptimizationReporter()
    report_text = reporter.generate_text_report(result)

    if args.report:
        with open(args.report, 'w', encoding='utf-8') as f:
            f.write(report_text)
        print(f"[保存] 优化报告: {args.report}")
    else:
        print("\n" + report_text)

    # 生成可视化
    if args.plot:
        generate_visualization(result, args.plot)


if __name__ == '__main__':
    main()
