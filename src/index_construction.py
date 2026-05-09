import logging
from typing import List
from pathlib import Path
import os
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

class IndexConstructionModule:
    """
    索引构造模块
    """
    def __init__(self, model_name: str = "text-embedding-v4", index_save_path: str = "./vector_index"):
        """
        初始化索引构造模块

        Args:
            model_name (str): 模型名称
            index_save_path (str): 索引保存路径
        """
        self.model_name = model_name
        self.index_save_path = index_save_path
        self.embeddings = None
        self.vectorstore = None
        self.setup_embeddings()
    def setup_embeddings(self):
        """初始化嵌入模型"""
        logger.info(f"开始初始化嵌入模型，模型名称：{self.model_name}")
        self.embeddings = DashScopeEmbeddings(
            model=self.model_name,
            dashscope_api_key=os.getenv("OPENAI_API_KEY"),
            
        )
        logger.info("嵌入模型初始化完成")

    def build_vector_index(self, chunks: List[Document]):
        """
        构建向量索引

        Args:
            chunks (List[Document]): 文档列表

        Returns:
            FAISS: 向量索引对象
        """
        logger.info(f"开始构建向量索引，文档数量：{len(chunks)}")

        if not chunks:
            raise ValueError("文档列表不能为空")
        
        self.vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=self.embeddings
        )

        logger.info(f"向量索引构建完成, 包含{len(chunks)}个文档")
        return self.vectorstore
    
    def add_documents(self, new_chunks: List[Document]):
        """
        向向量索引中添加文档

        Args:
            new_chunks (List[Document]): 文档列表
        """
        if not self.vectorstore:
            raise ValueError("向量索引未构建")
        
        logger.info(f"正在添加{len(new_chunks)}个文档到向量索引")
        self.vectorstore.add_documents(new_chunks)
        logger.info("新文档添加完成")

    def save_index(self):
        """
        保存向量索引到指定路径
        """
        if not self.vectorstore:
            raise ValueError("向量索引未构建")
        
        Path(self.index_save_path).mkdir(parents=True, exist_ok=True)

        self.vectorstore.save_local(self.index_save_path)
        logger.info("向量索引保存完成")

    def load_index(self):
        """
        从指定路径加载向量索引

        Returns:
            加载的向量存储对象，如果加载失败返回None
        """
        if not self.embeddings:
            self.setup_embeddings()

        if not Path(self.index_save_path).exists():
            logger.error(f"索引路径不存在：{self.index_save_path}")
            return None
        
        try:
            self.vectorstore = FAISS.load_local(
                self.index_save_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            logger.info(f"向量索引已从{self.index_save_path}加载")
            return self.vectorstore
        except Exception as e:
            logger.error(f"加载向量索引失败：{e}")
            return None
        
    def similarity_search(self, query: str, k: int = 3):
        """
        对查询进行相似度搜索

        Args:
            query (str): 查询问题
            k (int, optional): 返回的相似文档数量。默认值为3

        Returns:
            List[Document]: 相似文档列表
        """
        if not self.vectorstore:
            raise ValueError("向量索引未构建")
        
        return self.vectorstore.similarity_search(query, k=k)

