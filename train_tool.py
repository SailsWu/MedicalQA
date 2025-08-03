import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer,DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model
from peft.utils import TaskType
from datasets import Dataset
import json
import os
from typing import List, Dict, Any
from RAG_tool import SentenceTransformerWrapper
from langchain_community.vectorstores import FAISS
# from transformers import BitsAndBytesConfig
class LoRATrainer:
    """LoRA微调训练器"""
    
    def __init__(self, base_model_name: str, lora_config: Dict = None):
        """
        初始化LoRA训练器
        
        Args:
            base_model_name: 基础模型名称
            lora_config: LoRA配置参数
        """
        self.base_model_name = base_model_name
        self.tokenizer = None
        self.model = None
        self.lora_config = lora_config or self._get_default_lora_config()
        
    def _get_default_lora_config(self) -> Dict:
        """获取默认LoRA配置"""
        return {
            "r": 8,  # LoRA秩
            "lora_alpha": 32,  # LoRA alpha参数
            "target_modules": ["q_proj", "v_proj"],  # 目标模块
            "lora_dropout": 0.1,  # LoRA dropout
            "bias": "none",  # 偏置类型
            "task_type": TaskType.CAUSAL_LM  # 任务类型
        }
    
    def load_model_and_tokenizer(self):
        """加载模型和分词器"""
        print(f"加载模型: {self.base_model_name}")
        
        # 加载分词器
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_name,
            trust_remote_code=True,
            padding_side="right"
        )
        
        # 设置pad_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 加载基础模型
        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            device_map={"":0}
        )
        
        print("基础模型和分词器加载完成")
        print(f"模型类型: {type(self.model)}")
        print(f"模型设备: {next(self.model.parameters()).device}")
    
    def setup_lora(self):
        """设置LoRA配置"""
        print("配置LoRA...")
        
        lora_config = LoraConfig(
            r=self.lora_config["r"],
            lora_alpha=self.lora_config["lora_alpha"],
            target_modules=self.lora_config["target_modules"],
            lora_dropout=self.lora_config["lora_dropout"],
            bias=self.lora_config["bias"],
            task_type=self.lora_config["task_type"]
        )
        
        # 应用LoRA配置到模型
        self.model = get_peft_model(self.model, lora_config)
        
        # 确保模型处于训练模式
        self.model.train()
        
        # 打印可训练参数信息
        self.model.print_trainable_parameters()
        
        # 验证LoRA参数是否正确添加
        lora_params = 0
        total_params = 0
        for name, param in self.model.named_parameters():
            total_params += param.numel()
            if "lora" in name:
                lora_params += param.numel()
                print(f"LoRA参数: {name}, 形状: {param.shape}, 可训练: {param.requires_grad}")
        
        print(f"LoRA参数总数: {lora_params}")
        print(f"总参数数: {total_params}")
        print("LoRA配置完成")
    
    def prepare_dataset(self, data: List[Dict]) -> Dataset:
        """
        准备训练数据集
        
        Args:
            data: 训练数据列表，每个元素包含query, context, answer
            
        Returns:
            Dataset 含 input_ids 和 labels（已掩码 prompt）
        """
        print("准备训练数据集...")

        def build_messages(example):
            # 1 条样本就是 1 轮对话
            messages = [
                {"role": "user", "content": f"问题：{example['query']}\n\n背景信息：{example['context']}"},
                {"role": "assistant", "content": example["answer"]}
            ]
            return {"messages": messages}

        # 先把原始数据变成对话列表
        raw = [build_messages(item) for item in data]

        # 2. 让 tokenizer 自动应用模板并生成 input_ids + labels
        def manual_chat_template(messages):
            parts = []
            for m in messages:
                role, text = m["role"], m["content"]
                parts.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
            return "".join(parts)

        def tokenize_and_mask(ex):
            text = manual_chat_template(ex["messages"])
            enc = self.tokenizer(text, truncation=True, max_length=512)
            labels = enc["input_ids"][:]  # 右移 & mask 自己处理
            return {"input_ids": enc["input_ids"], "labels": labels}

        dataset = Dataset.from_list(raw)
        dataset = dataset.map(tokenize_and_mask, remove_columns=["messages"])
        print(f"数据集准备完成，共 {len(dataset)} 条数据")
        return dataset
    
    def tokenize_function(self, examples):
        """分词函数"""
        return self.tokenizer(
            examples["text"],
            truncation=True,
            padding=True,
            max_length=2048,
            return_tensors="pt"
        )
    
    def train(self, train_dataset: Dataset, output_dir: str = "./lora_output"):
        """
        开始训练
        
        Args:
            train_dataset: 训练数据集
            output_dir: 输出目录
        """
        print("开始LoRA训练...")
        
        # 设置训练参数 - 修复梯度问题
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=3,
            per_device_train_batch_size=2,  # 最小批次大小
            gradient_accumulation_steps=8,  # 增加梯度累积
            warmup_steps=25,                 # 减少预热步数
            learning_rate=2e-4,
            fp16=True,                       # 使用混合精度
            bf16=False,                      # 禁用bf16
            gradient_checkpointing=False,    # 暂时禁用梯度检查点
            logging_steps=5,                 # 减少日志频率
            save_steps=1000,                 # 减少保存频率
            evaluation_strategy="no",
            save_strategy="steps",
            load_best_model_at_end=False,
            report_to=None,
            remove_unused_columns=False,
            dataloader_pin_memory=False,     # 禁用内存固定
            max_grad_norm=1.0,              # 梯度裁剪
            optim="adamw_torch",            # 使用AdamW优化器
            lr_scheduler_type="cosine",      # 余弦学习率调度
            weight_decay=0.01,              # 权重衰减
            ddp_find_unused_parameters=False, # 禁用未使用参数查找
            dataloader_num_workers=0,       # 禁用多进程数据加载
            dataloader_drop_last=True,      # 丢弃不完整的批次
        )
        self.model.train()
        collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            model=self.model,
            padding=True,
            max_length=512,
            return_tensors="pt"
        )
        # 创建训练器
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=collator,
        )
        print("训练前")
        print("Trainable params:", sum(p.numel() for p in self.model.parameters() if p.requires_grad))
        # 开始训练
        trainer.train()
        
        # 保存模型
        trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)
        
        print(f"训练完成！模型已保存到 {output_dir}")
    
    def _data_collator(self, features):
        """数据整理函数 - 激进显存优化"""
        batch = self.tokenizer(
            [f["text"] for f in features],
            padding=True,
            truncation=True,
            max_length=512,   # 进一步减少最大长度
            return_tensors="pt"
        )
        
        # 确保输入数据在正确的设备上
        device = next(self.model.parameters()).device
        for key in batch:
            batch[key] = batch[key].to(device)
        
        # 设置labels
        batch["labels"] = batch["input_ids"].clone()
        
        # 确保labels需要梯度
        batch["labels"].requires_grad_(False)  # labels不需要梯度
        
        return batch

class RAGEnhancedTrainer:
    """RAG增强的训练数据生成器"""
    
    def __init__(self, embedding_model_path: str, rag_db_path: str = "rag_db"):
        """
        初始化RAG增强训练器
        
        Args:
            embedding_model_path: 嵌入模型路径
            rag_db_path: RAG数据库路径
        """
        self.embedding_model_path = embedding_model_path
        self.rag_db_path = rag_db_path
        self.embedding_model = None
        self.vectorstore = None
        
    def load_rag_system(self):
        """加载RAG系统"""
        print("加载RAG系统...")
        
        # 加载嵌入模型
        self.embedding_model = SentenceTransformerWrapper(self.embedding_model_path)
        
        # 加载向量数据库
        self.vectorstore = FAISS.load_local(self.rag_db_path, self.embedding_model)
        self.retriever = self.vectorstore.as_retriever()
        
        print(" RAG系统加载完成")
    
    def generate_training_data(self, original_dataset: List[Dict]) -> List[Dict]:
        """
        基于原始数据集生成增强的训练数据
        
        Args:
            original_dataset: 原始数据集
            
        Returns:
            增强的训练数据
        """
        print("生成增强训练数据...")
        
        enhanced_data = []
        
        for item in original_dataset:
            data = item.get("data")
            query = data[0]
            answer = data[1]
            # query = item.get("query", "")
            
            # 使用RAG检索相关文档
            docs = self.retriever.get_relevant_documents(query)
            context = "\n".join([doc.page_content for doc in docs[:3]])  # 取前3个文档
            
            # 构建增强的训练样本
            enhanced_item = {
                "query": query,
                "context": context,
                "answer": answer,
                "original_answer": answer  # 保留原始答案
            }
            
            enhanced_data.append(enhanced_item)
        
        print(f"生成 {len(enhanced_data)} 条增强训练数据")
        return enhanced_data
    
    def save_enhanced_dataset(self, enhanced_data: List[Dict], output_path: str):
        """保存增强数据集"""
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(enhanced_data, f, ensure_ascii=False, indent=2)
        print(f"增强数据集已保存到 {output_path}")

def load_dataset_from_json(file_path: str) -> List[Dict]:
    """从JSON文件加载数据集"""
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def create_sample_dataset() -> List[Dict]:
    """创建示例数据集"""
    return [
        {
            "query": "高血压患者应该注意什么？",
            "answer": "高血压患者应该注意控制饮食，减少盐分摄入，定期监测血压，保持适量运动，避免吸烟饮酒。"
        },
        {
            "query": "糖尿病的早期症状有哪些？",
            "answer": "糖尿病的早期症状包括多饮、多尿、多食、体重下降、疲劳、视力模糊等。"
        },
        {
            "query": "心脏病发作时应该怎么办？",
            "answer": "心脏病发作时应该立即停止活动，保持安静，服用硝酸甘油，及时拨打急救电话。"
        }
    ]
