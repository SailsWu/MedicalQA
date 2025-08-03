import os
from openai import OpenAI
from dotenv import load_dotenv
import json
from train_tool import load_dataset_from_json


def getClient():
    api_key = os.getenv('DeepSeek-R1_API_KEY')
    base_url = os.getenv('DeepSeek-R1_Base_url')
    client = OpenAI(api_key=api_key, base_url=base_url)
    return client
def getResponse(client, example):
    model = os.getenv('DeepSeek-R1_Model')
    completion = client.chat.completions.create(
        model = model,
        messages=[
            {
                "role": "system",
                "content": (
            "你是一位专业的医疗健康助手，擅长解答各类健康相关问题。"
            "以下是用户的问题和一段可供参考的背景信息。请结合你的知识进行专业、简洁的回答，"
            "如果背景信息不够，请自由发挥，不必拘泥于背景内容。"
        )
            },
            {"role": "user", "content": f"背景信息：{example['context']}"},
            {"role": "user", "content": f"问题：{example['query']}"},
            {"role": "assistant", "content": example["answer"]}
        ]
    )
#     获得思考过程
    reasoning_content = completion.choices[0].message.reasoning_content
#     获得答案
    answer = completion.choices[0].message.content
    return {"reasoning_content": reasoning_content, "answer": answer}


if __name__ == '__main__':
    load_dotenv()
    client = getClient()
    enhanced_data_path = "./enhanced_data/enhanced_dataset.json"
    output_path = "./enhanced_data/enhanced_dataset_deepseek_R1.jsonl"
    enhanced_dataset_deepseek_R1 = []
    # 如果增强数据存在，则直接从文件中加载
    if os.path.exists(enhanced_data_path):
        with open(enhanced_data_path, "r", encoding="utf-8") as f:
            enhanced_data = json.load(f)
    start_index = 0
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                start_index += 1  # 仅计数，也可解析出真实索引
    for data in enhanced_data[:20000]:
        response = getResponse(client, data)
        sample = {
            "query": data["query"],
            "context": data["context"],
            "answer": response["answer"],
            "reasoning_content": response["reasoning_content"],
            "original_answer": data["original_answer"]
        }
        enhanced_dataset_deepseek_R1.append(sample)
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        start_index = start_index + 1
        print(start_index)
    # with open(output_path, "w", encoding="utf-8") as f:
    #     json.dump(enhanced_dataset_deepseek_R1, f, ensure_ascii=False, indent=2)
    print(f"蒸馏数据已经保存到{output_path}")