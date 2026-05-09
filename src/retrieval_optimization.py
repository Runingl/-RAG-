import logging
from typing import List, Dict, Any

from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

class RetrievalOptimizationModule:
    """
    检索优化模块
    """
    def __init__(self, vectorstore: FAISS, chunks: List[Document]):
        """
        初始化检索优化模块

        Args:
            vectorstore (FAISS): 向量存储对象
            chunk (List[Document]): 文档块列表
        """
        self.vectorstore = vectorstore
        self.chunks = chunks
        self.setup_retriever()

    def setup_retriever(self):
        """初始化检索器"""
        logger.info("开始初始化检索器")

        self.vector_retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

        self.bm25_retriever = BM25Retriever.from_documents(
            self.chunks,
            k=5
        )

        logger.info("检索器初始化完成")

    def hybrid_search(self, query: str, top_k: int = 3) -> List[Document]:
        """
        混合检索

        Args:
            query (str): 查询问题
            top_k (int, optional): 返回的文档数量。默认值为3。
            
        Returns:
            List[Document]: 相关文档列表
        """
        vector_docs = self.vector_retriever.invoke(query)
        bm25_docs = self.bm25_retriever.invoke(query)

        reranked_docs = self._rrf_rerank(vector_docs, bm25_docs)
        return reranked_docs[:top_k]
    
    def metadata_filtered_search(self, query:str, filter: Dict[str, Any], top_k: int = 5) -> List[Document]:
        """
        元数据过滤检索

        Args:
            query (str): 查询问题
            filter (Dict[str, Any]): 过滤条件字典，键为元数据字段，值为过滤值
            top_k (int, optional): 返回的文档数量。默认值为5。
            
        Returns:
            List[Document]: 过滤后的相关文档列表
        """
        docs = self.hybrid_search(query, top_k*3)

        filtered_docs = []
        for doc in docs:
            match = True
            for key, value in filter.items():
                if key in doc.metadata:
                    if isinstance(value, list):
                        if doc.metadata[key] not in value:
                            match = False
                            break
                    else:
                        if doc.metadata[key] != value:
                            match = False
                            break
                else:
                    match = False
                    break
        
            if match:
                filtered_docs.append(doc)
                if len(filtered_docs) >= top_k:
                    break
    
        return filtered_docs
    
    def _rrf_rerank(self, vector_docs: List[Document], bm25_docs: List[Document], k: int = 60) -> List[Document]:
        """
        RRF重排序

        Args:
            vector_docs (List[Document]): 向量检索结果
            bm25_docs (List[Document]): BM25检索结果
            k (int, optional): 重排序参数。默认值为60。
            
        Returns:
            List[Document]: 重排序后的文档列表
        """

        doc_scores = {}
        doc_objects = {}

        for rank, doc in enumerate(vector_docs):
            doc_id = hash(doc.page_content)
            doc_objects[doc_id] = doc

            rrf_score = 1.0 / (k + rank + 1)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score

            logger.info(f"BM25检索 - 文档{rank+1}，RRF分数：{rrf_score:.4f}")

        for rank, doc in enumerate(bm25_docs):
            doc_id = hash(doc.page_content)
            doc_objects[doc_id] = doc

            rrf_score = 1.0 / (k + rank + 1)
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score

            logger.debug(f"BM25检索 - 文档{rank+1}，RRF分数：{rrf_score:.4f}")

        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        reranked_docs = []
        for doc_id, final_score in sorted_docs:
            if doc_id in doc_objects:
                doc = doc_objects[doc_id]
                doc.metadata["rrf_score"] = final_score
                reranked_docs.append(doc)
                logger.debug(f"最终排序 - 文档：{doc.page_content[:50]}，最终RRF分数：{final_score:.4f}")
        
        logger.info(f"RRF重排序完成：向量检索{len(vector_docs)}个文档，BM25检索{len(bm25_docs)}个文档, 合并后{len(reranked_docs)}个文档")
        return reranked_docs
