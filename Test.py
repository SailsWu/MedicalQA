import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from bert_score import score
import os
import json
def getModel():
    # tokenizer = AutoTokenizer.from_pretrained("./lora_output",trust_remote_code=True)
    # model = AutoModelForCausalLM.from_pretrained("./lora_output",trust_remote_code=True,torch_dtype=torch.bfloat16,device_map="auto")
    # model.generation_config = GenerationConfig.from_pretrained("./lora_output",trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained("./pretrained-model/DeepSeek-LLM-7B-Chat", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained("./pretrained-model/DeepSeek-LLM-7B-Chat", trust_remote_code=True, torch_dtype=torch.bfloat16,
                                                 device_map="auto")
    model.generation_config = GenerationConfig.from_pretrained("./pretrained-model/DeepSeek-LLM-7B-Chat", trust_remote_code=True)
    model.generation_config.pad_token_id = model.generation_config.eos_token_id
    model.eval()
    return tokenizer,model

if __name__ == '__main__':
    questions = [] #问题
    preds = [] #预测
    refs = [] #参考
    enhanced_data_path = "./enhanced_data/enhanced_dataset.json"
    # 如果增强数据存在，则直接从文件中加载
    if os.path.exists(enhanced_data_path):
        with open(enhanced_data_path, "r", encoding="utf-8") as f:
            enhanced_data = json.load(f)
    part_enhanced_data = enhanced_data[:20]
    questions = [item['query'] for item in part_enhanced_data]
    refs = [item['original_answer'] for item in part_enhanced_data]
    tokenizer,model=getModel()
    for question in questions:
        messages = [
            {"role": "user", "content": question},
        ]
        prompt = f"User: {messages[0]['content']}\n\nAssistant:"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
        new_text = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )
        preds.append(new_text)
    P, R, F1 = score(
        preds,
        refs,
        model_type="./pretrained-model/bert-base-chinese",
        num_layers=12,
        lang="zh",
        rescale_with_baseline=True)
    # print(f"lora deepseek-7b without distill:")
    print(f"DeepSeek-LLM-7B-Chat:")
    print(f"Precision: {P.mean():.4f}, Recall: {R.mean():.4f}, F1: {F1.mean():.4f}")