from RAG_tool import *
from langchain_community.vectorstores import FAISS
import numpy as np
from typing import List, Dict, Tuple
import json

def rag_build(embeddingWrapper):
    """构建RAG数据库"""
    results = extract_text_from_pdf("resources/1.pdf")
    # with open("resources/1.json", "w") as f:
    #     json.dump(results, f,ensure_ascii=False, indent=4)
    # for result in results:
    #     print(result)
    vectorstore = FAISS.from_documents(results, embeddingWrapper)
    vectorstore.save_local("rag_db_1")  # 持久化

def load_retriever(embeddingWrapper):
    """评估rag"""
    # 加载数据库
    vectorstore = FAISS.load_local("rag_db_1", embeddingWrapper)
    retriever = vectorstore.as_retriever()
    return retriever

def evaluate_retrieval_quality(retriever, test_queries: List[Dict]) -> Dict:
    """
    评估检索质量
    
    Args:
        retriever: 检索器
        test_queries: 测试查询列表，每个查询包含：
            - query: 查询文本
            - expected_keywords: 期望包含的关键词列表
            - expected_topics: 期望涉及的主题列表
    
    Returns:
        评估结果字典
    """
    results = {
        'total_queries': len(test_queries),
        'keyword_precision': [],
        'keyword_recall': [],
        'topic_relevance': [],
        'overall_scores': []
    }
    
    for i, test_case in enumerate(test_queries):
        query = test_case['query']
        expected_keywords = test_case['expected_keywords']
        expected_topics = test_case['expected_topics']
        
        print(f"\n评估查询 {i+1}: {query}")
        
        # 执行检索
        docs = retriever.get_relevant_documents(query)
        
        # 如果检索结果超过5个，只取前5个
        docs = docs[:5]
        
        # 分析检索结果
        retrieved_text = " ".join([doc.page_content for doc in docs])
        
        # 计算关键词匹配
        keyword_matches = sum(1 for keyword in expected_keywords if keyword in retrieved_text)
        keyword_precision = keyword_matches / len(expected_keywords) if expected_keywords else 0
        keyword_recall = keyword_matches / len(expected_keywords) if expected_keywords else 0
        
        # 计算主题相关性（基于关键词匹配）
        topic_matches = sum(1 for topic in expected_topics if any(topic_keyword in retrieved_text for topic_keyword in topic.split()))
        topic_relevance = topic_matches / len(expected_topics) if expected_topics else 0
        
        # 计算综合分数
        overall_score = (keyword_precision + keyword_recall + topic_relevance) / 3
        
        results['keyword_precision'].append(keyword_precision)
        results['keyword_recall'].append(keyword_recall)
        results['topic_relevance'].append(topic_relevance)
        results['overall_scores'].append(overall_score)
        
        print(f"  关键词精确率: {keyword_precision:.3f}")
        print(f"  关键词召回率: {keyword_recall:.3f}")
        print(f"  主题相关性: {topic_relevance:.3f}")
        print(f"  综合分数: {overall_score:.3f}")
        print(f"  检索到 {len(docs)} 个文档")
        
        # 显示前3个文档片段
        for j, doc in enumerate(docs[:3]):
            print(f"    文档 {j+1}: {doc.page_content[:100]}...")
    
    # 计算平均指标
    avg_precision = np.mean(results['keyword_precision'])
    avg_recall = np.mean(results['keyword_recall'])
    avg_topic_relevance = np.mean(results['topic_relevance'])
    avg_overall = np.mean(results['overall_scores'])
    
    # 计算F1分数
    f1_scores = []
    for p, r in zip(results['keyword_precision'], results['keyword_recall']):
        f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
        f1_scores.append(f1)
    avg_f1 = np.mean(f1_scores)
    
    print(f"\n📊 总体评估结果:")
    print(f"  平均关键词精确率: {avg_precision:.3f}")
    print(f"  平均关键词召回率: {avg_recall:.3f}")
    print(f"  平均F1分数: {avg_f1:.3f}")
    print(f"  平均主题相关性: {avg_topic_relevance:.3f}")
    print(f"  平均综合分数: {avg_overall:.3f}")
    
    results['average_metrics'] = {
        'precision': avg_precision,
        'recall': avg_recall,
        'f1': avg_f1,
        'topic_relevance': avg_topic_relevance,
        'overall': avg_overall
    }
    
    return results

def create_test_queries() -> List[Dict]:
    """创建测试查询"""
    return [
        {
            'query': '高血压吃什么药？',
            'expected_keywords': ['高血压', '药物', '治疗', '降压'],
            'expected_topics': ['心血管疾病', '药物治疗']
        },
        {
            'query': '肺结核是癌症吗？',
            'expected_keywords': ['肺结核', '癌症', '传染病', '肺部'],
            'expected_topics': ['呼吸系统疾病', '传染病学']
        },
        {
            'query': '儿童发烧如何处理？',
            'expected_keywords': ['儿童', '发烧', '处理', '体温'],
            'expected_topics': ['儿科', '发热处理']
        },
        {
            'query': '糖尿病患者的饮食注意事项',
            'expected_keywords': ['糖尿病', '饮食', '注意事项', '血糖'],
            'expected_topics': ['内分泌疾病', '营养学']
        },
        {
            'query': '心脏病发作的急救措施',
            'expected_keywords': ['心脏病', '发作', '急救', '胸痛'],
            'expected_topics': ['心血管疾病', '急救医学']
        }
    ]

if __name__ == "__main__":
    # 嵌入模型初始化 - 使用本地模型
    embeddingWrapper = SentenceTransformerWrapper("./pretrained-model/bge-base-zh-v1.5")
    
    # 构建数据库
    # print("🏗️ 构建RAG数据库...")
    # rag_build(embeddingWrapper)
    
    # 评估
    print("加载检索器...")
    retriever = load_retriever(embeddingWrapper)
    
    # 创建测试查询
    test_queries = create_test_queries()
    
    # 执行评估
    print("开始评估检索效果...")
    evaluation_results = evaluate_retrieval_quality(retriever, test_queries)
    
    # 保存评估结果
    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(evaluation_results, f, ensure_ascii=False, indent=2)
    
    print(f"\n评估完成！结果已保存到 evaluation_results.json")
