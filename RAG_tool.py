from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.base import Embeddings
from sentence_transformers import SentenceTransformer
import numpy as np

def extract_text_from_pdf(pdf_path, max_len=1000):
    """构建PDF文档加载+分片"""
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()  # 得到的是 Document 对象
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", "。"]
    )
    split_docs = text_splitter.split_documents(documents)
    return split_docs

# 自定义 SentenceTransformer 适配 Langchain Embeddings 接口
class SentenceTransformerWrapper(Embeddings):
    def __init__(self, model_name):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings

    def embed_query(self, text):
        embedding = self.model.encode([text], normalize_embeddings=True)[0]
        return embedding