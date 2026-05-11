# TreCO & TreLLM - 里氏木霉密码子优化系统

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

基于**统计频率**和**大语言模型(LLM)**的里氏木霉 (*Trichoderma reesei*) 密码子优化工具。

## 背景

密码子优化就像学习一门语言——如果说话时一会儿中文一会儿英语，听起来会很奇怪。同样，外源基因如果使用了宿主不熟悉的密码子，翻译效率会降低，甚至导致蛋白降解。

本项目提供两种互补的密码子优化方法：
- **TreCO**: 基于统计频率的传统方法
- **TreLLM**: 基于Transformer大语言模型的智能优化

## 特性

- 🧬 支持DNA和蛋白质序列输入
- 📊 计算CAI、GC含量、密码子偏好得分
- 🤖 LLM学习密码子上下文依赖
- 📈 可视化优化报告
- ⚡ 纯Python实现，无外部依赖（TreCO）

## 安装

```bash
# 克隆仓库
git clone https://github.com/YOUR_USERNAME/tre-codon-optimizer.git
cd tre-codon-optimizer

# TreCO (纯标准库，无需安装依赖)
python tre_codon_optimizer.py --help

# TreLLM (需要PyTorch)
pip install torch
python trellm_codon_optimizer.py --help
```

## 快速开始

### TreCO - 统计频率优化

```bash
# 优化DNA序列
python tre_codon_optimizer.py -i gene.fasta -o optimized.fasta

# 优化蛋白质序列
python tre_codon_optimizer.py -i protein.txt -o optimized.fasta --protein

# 生成可视化报告
python tre_codon_optimizer.py -i gene.fasta -o optimized.fasta --plot report.png
```

### TreLLM - 大语言模型优化

```bash
# Step 1: 准备训练数据（筛选高表达基因）
python trellm_codon_optimizer.py prepare -i cds.fasta -o high_expr_genes.fasta

# Step 2: 训练模型
python trellm_codon_optimizer.py train -i high_expr_genes.fasta --epochs 50

# Step 3: 密码子优化
python trellm_codon_optimizer.py optimize -i gene.fasta \
    --checkpoint checkpoints/best_model.pt -o optimized.fasta
```

## Python API

```python
# TreCO
from tre_codon_optimizer import TreCodonOptimizer, OptimizationReporter

optimizer = TreCodonOptimizer(strategy='comprehensive')
result = optimizer.optimize("ATGGTGAGCAAG...")  # DNA序列

print(f"优化后CAI: {result['cai_optimized']:.4f}")
print(f"优化序列: {result['optimized_sequence']}")

# 生成报告
reporter = OptimizationReporter()
print(reporter.generate_text_report(result))

# TreLLM
from trellm_codon_optimizer import CodonTransformer, LLMCodonOptimizer

model = CodonTransformer()
# 加载训练好的权重...
optimizer = LLMCodonOptimizer(model)
result = optimizer.optimize("MSKGEELFTGVVPILVELDGDVNG...")  # 蛋白质序列
```

## 数据来源

- **密码子使用频率**: [Kazusa Codon Database](https://www.kazusa.or.jp/codon/) - *Hypocrea jecorina* (T. reesei 有性型)
- **基因组CDS**: NCBI RefSeq [GCF_000167675.1](https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_000167675.1/) - T. reesei QM6a
- **高表达最优密码子**: 杨鑫等 (2022) 里氏木霉基因组密码子偏好性研究, 食品工业科技, 43(6): 141-149

## 优化策略

### TreCO 三种策略

| 策略 | 说明 | 适用场景 |
|------|------|---------|
| `max_cai` | 全偏好替换，CAI最大化 | 追求最高表达效率 |
| `frequency_adapted` | 按频率比例分配 | 避免重复序列 |
| `comprehensive` | 综合：偏好+重复回避+酶切位点回避 | 推荐，平衡多因素 |

### TreLLM 优势

相比传统频率统计，LLM能学习：
- 密码子上下文依赖（相邻密码子协同效应）
- 局部mRNA二级结构偏好
- 更深层的序列组成规律

## 评估结果

### TreLLM (EGFP基因)

| 指标 | 优化前 | 优化后 |
|------|--------|--------|
| CAI | 0.8792 | **0.9744** |
| GC3 | 96.7% | 98.3% |
| 偏好得分 | - | 0.94 |

### 测试集 (50个基因)

- **CAI提升率**: 94% (47/50)
- **平均CAI**: 0.74 → 0.93

## 项目结构

```
tre-codon-optimizer/
├── tre_codon_optimizer.py      # 统计频率优化器
├── trellm_codon_optimizer.py   # LLM优化器
├── trellm_best_model.pt        # 预训练模型权重
├── README.md                   # 本文件
├── LICENSE
└── examples/
    └── egfp_optimization/      # EGFP优化示例
```

## 引用

如果您在研究中使用了本工具，请引用：

```bibtex
@software{tre_codon_optimizer,
  title = {TreCO \& TreLLM: Trichoderma reesei Codon Optimization System},
  year = {2026},
  url = {https://github.com/YOUR_USERNAME/tre-codon-optimizer}
}
```

## 许可证

MIT License - 详见 [LICENSE](LICENSE)

## 贡献

欢迎提交 Issue 和 Pull Request！
