#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LoRA微调训练主流程
基于RAG增强的问答模型训练
"""

import os
import json
import argparse
from typing import List, Dict
from train_tool import LoRATrainer, RAGEnhancedTrainer, load_dataset_from_json, create_sample_dataset

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
def setup_environment():
    """设置训练环境"""
    print("设置训练环境...")
    
    # 创建输出目录
    os.makedirs("./lora_output", exist_ok=True)
    os.makedirs("./enhanced_data", exist_ok=True)
    os.makedirs("./logs", exist_ok=True)
    
    print("环境设置完成")

def load_original_dataset(dataset_path: str) -> List[Dict]:
    """
    加载原始数据集
    
    Args:
        dataset_path: 数据集路径
        
    Returns:
        原始数据集列表
    """
    print(f"加载原始数据集: {dataset_path}")
    
    if os.path.exists(dataset_path):
        dataset = load_dataset_from_json(dataset_path)
        print(f"加载了 {len(dataset)} 条原始数据")
    else:
        print("数据集文件不存在，使用示例数据")
        dataset = create_sample_dataset()
    
    return dataset

def generate_enhanced_data(original_dataset: List[Dict], 
                          embedding_model_path: str,
                          rag_db_path: str = "rag_db") -> List[Dict]:
    """
    生成RAG增强的训练数据
    
    Args:
        original_dataset: 原始数据集
        embedding_model_path: 嵌入模型路径
        rag_db_path: RAG数据库路径
        
    Returns:
        增强的训练数据
    """
    print("生成RAG增强数据...")
    
    # 初始化RAG增强训练器
    rag_trainer = RAGEnhancedTrainer(embedding_model_path, rag_db_path)
    
    # 加载RAG系统
    rag_trainer.load_rag_system()
    # 保存增强数据集
    enhanced_data_path = "./enhanced_data/enhanced_dataset.json"
    # 如果增强数据存在，则直接从文件中加载
    if os.path.exists(enhanced_data_path):
        with open(enhanced_data_path, "r", encoding="utf-8") as f:
            enhanced_data = json.load(f)
    else:
        # 生成增强数据
        enhanced_data = rag_trainer.generate_training_data(original_dataset)
        rag_trainer.save_enhanced_dataset(enhanced_data, enhanced_data_path)

    return enhanced_data

def train_lora_model(enhanced_data: List[Dict], 
                    base_model_name: str,
                    output_dir: str = "./lora_output"):
    """
    训练LoRA模型
    
    Args:
        enhanced_data: 增强的训练数据
        base_model_name: 基础模型名称
        output_dir: 输出目录
    """
    print("开始LoRA训练...")
    
    # 初始化LoRA训练器
    lora_trainer = LoRATrainer(base_model_name)
    
    # 加载模型和分词器
    lora_trainer.load_model_and_tokenizer()
    
    # 设置LoRA配置
    lora_trainer.setup_lora()
    
    # 准备训练数据集
    train_dataset = lora_trainer.prepare_dataset(enhanced_data)
    
    # 开始训练
    lora_trainer.train(train_dataset, output_dir)
    
    print("LoRA训练完成")

def main():
    """主训练流程"""
    parser = argparse.ArgumentParser(description="LoRA微调训练")
    parser.add_argument("--base_model", type=str, default="pretrained-model/DeepSeek-LLM-7B-Chat",
                       help="基础模型名称")
    parser.add_argument("--dataset_path", type=str, default="resources/dataset/HuatuoGPT_sft_data_v1/HuatuoGPT_sft_data_v1.jsonl",
                       help="原始数据集路径")
    parser.add_argument("--embedding_model", type=str, default="./pretrained-model/bge-base-zh-v1.5",
                       help="嵌入模型路径")
    parser.add_argument("--rag_db_path", type=str, default="rag_db_1",
                       help="RAG数据库路径")
    parser.add_argument("--output_dir", type=str, default="./lora_output",
                       help="输出目录")
    parser.add_argument("--skip_enhancement", action="store_true",
                       help="跳过RAG增强步骤")
    
    args = parser.parse_args()
    
    print("开始LoRA微调训练流程")
    print(f"配置信息:")
    print(f"  基础模型: {args.base_model}")
    print(f"  数据集路径: {args.dataset_path}")
    print(f"  嵌入模型: {args.embedding_model}")
    print(f"  输出目录: {args.output_dir}")
    
    # 步骤1: 设置环境
    setup_environment()
    
    # 步骤2: 加载原始数据集
    original_dataset = load_original_dataset(args.dataset_path)
    
    # 步骤3: 生成RAG增强数据
    if not args.skip_enhancement:
        enhanced_data = generate_enhanced_data(
            original_dataset[:100000],
            args.embedding_model, 
            args.rag_db_path
        )
    else:
        print("跳过RAG增强步骤")
        # 将原始数据转换为增强格式
        enhanced_data = []
        for item in original_dataset:
            enhanced_item = {
                "query": item.get("query", ""),
                "context": "",  # 空上下文
                "answer": item.get("answer", ""),
                "original_answer": item.get("answer", "")
            }
            enhanced_data.append(enhanced_item)
    
    # 步骤4: 训练LoRA模型
    train_lora_model(enhanced_data[:20000], args.base_model, args.output_dir)
    
    print("训练流程完成！")
    print(f" 模型已保存到: {args.output_dir}")

if __name__ == "__main__":
    main() 