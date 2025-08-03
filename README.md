# MedicalQA - 医疗问答RAG系统

基于RAG（检索增强生成）的医疗问答系统，支持LoRA微调训练。

## 功能特点

- **RAG检索系统**: 基于向量数据库的文档检索
- **LoRA微调**: 支持大语言模型的参数高效微调
- **评估系统**: 完整的检索效果评估框架
- **数据处理**: 自动化的训练数据增强

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 构建RAG系统
```bash
python RAG_build.py
```

### 3. 开始训练
```bash
# 完整训练流程
python train.py \
  --base_model "pretrained-model/DeepSeek-LLM-7B-Chat" \
  --dataset_path "resources/dataset/HuatuoGPT_sft_data_v1/HuatuoGPT_sft_data_v1.jsonl" \
  --embedding_model "./pretrained-model/bge-base-zh-v1.5"

# 跳过RAG增强
python train.py --skip_enhancement
```

## 项目结构

```
MedicalQA/
├── RAG_build.py          # RAG系统构建和评估
├── RAG_tool.py           # RAG工具函数
├── train.py              # 主训练脚本
├── train_tool.py         # LoRA训练工具
├── resources/            # 资源文件
├── pretrained-model/     # 预训练模型
└── requirements.txt      # 依赖包列表
```

## 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--base_model` | `pretrained-model/DeepSeek-LLM-7B-Chat` | 基础模型路径 |
| `--dataset_path` | `resources/dataset/HuatuoGPT_sft_data_v1/HuatuoGPT_sft_data_v1.jsonl` | 数据集路径 |
| `--embedding_model` | `./pretrained-model/bge-base-zh-v1.5` | 嵌入模型路径 |
| `--skip_enhancement` | `False` | 跳过RAG增强步骤 |

## 环境要求

- Python 3.8+
- CUDA 11.8+ (推荐)
- 显存 16GB+ (推荐)

## 故障排除

### 显存不足
```bash
# 使用更小的模型
python train.py --base_model "Qwen/Qwen2-1.5B-Instruct"

# 跳过RAG增强
python train.py --skip_enhancement
```

### 依赖冲突
```bash
pip install -r requirements.txt
```

---

**注意**: 本项目仅用于研究和学习目的，请勿用于商业用途。医疗建议请咨询专业医生。 