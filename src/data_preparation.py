import logging
import hashlib
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import uuid
import json

logger = logging.getLogger(__name__)


class DataPreparationModule:
    """数据准备类"""
    def __init__(self, data_path: str):
        """
        初始化数据准备模块
        :param data_path: 数据文件路径
        """
        self.data_path = data_path
        self.documents: List[Document] = []
        self.chunks: List[Document] = []
        self.parent_child_map: Dict[str, List[str]] = {}

    def load_documents(self) -> List[Document]:
        """
        加载文档
        Returns:文档列表
        """
        logger.info(f"开始加载文档，路径：{self.data_path}")

        try:
            with open(self.data_path, "r", encoding="utf-8") as f:
                data_list = json.load(f)
        except FileNotFoundError:
            logger.error(f"文件未找到: {self.data_path}")
            raise
        except json.JSONDecodeError:
            logger.error(f"JSON解析错误: {self.data_path}")
            raise

        for item in data_list:
            id = item.get("id", str(uuid.uuid4()))
            title = item.get("title", "")
            content = item.get("description", "") 
            url = item.get("url", "")

            parent_id = hashlib.md5(f"{id}_{title}".encode("utf-8")).hexdigest()

            full_content = f"标题：{title}\n内容：{content}"

            doc = Document(
                page_content=full_content,
                metadata={
                    "source": self.data_path,
                    "id": id,
                    "parent_id": parent_id,
                    "doc_type":"parent",
                    "title": title,
                    "url": url,
                    "content_length": len(full_content)
                }
            )

            self.documents.append(doc)

        logger.info(f"加载完成，共{len(self.documents)}个文档")
        return self.documents

    def chunk_documents(self, chunk_size: int = 1024, chunk_overlap: int = 128) -> List[Document]:
        """
        文本切块
        生成chunk_id /parent_id / 父子映射
        """
        logger.info(f"开始分块文档，文档数量：{len(self.documents)}")
        if not self.documents:
            logger.warning("没有可分块的文档")
            return []

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", "。"," "]
        )

        chunks = text_splitter.split_documents(self.documents)
        final_chunks = []

        for i, chunk in enumerate(chunks):
            parent_id = chunk.metadata["parent_id"]
            chunk_id = str(uuid.uuid4())

            chunk.metadata.update({
                "chunk_id": chunk_id,
                "doc_type":"child",
                "chunk_index": i,
                "chunk_size": len(chunk.page_content)
            })

            final_chunks.append(chunk)

            if parent_id not in self.parent_child_map:
                self.parent_child_map[parent_id] = []
            self.parent_child_map[parent_id].append(chunk_id)

        self.chunks = final_chunks
        logger.info(f"分块完成，共{len(self.chunks)}个分块")
        return final_chunks

    def get_parent_document(self, chunks: List[Document]) -> List[Document]:
        """
        获取分块的父文档
        """
        parent_ids = {c.metadata["parent_id"] for c in chunks}
        parent_docs = [doc for doc in self.documents if doc.metadata["parent_id"] in parent_ids]
        return list(parent_docs)

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取数据统计信息
        """
        total_chunks = len(self.chunks)
        avg_chunk_size = 0
        if total_chunks > 0:
            avg_chunk_size = sum(c.metadata["chunk_size"] for c in self.chunks) / total_chunks
            
        return {
            "total_documents": len(self.documents),
            "total_chunks": total_chunks,
            "parent_child_map": self.parent_child_map,
            "avg_chunk_size": avg_chunk_size
        }

    def filter_documents(self, keyword: str) -> List[Document]:
        """
        过滤分块的文档
        """
        keyword = keyword.lower()
        return [doc for doc in self.documents if keyword in doc.metadata["title"].lower()]

    def export_metadata(self, export_path: str = "data/wiki_data.jsonl"):
        """
        导出元数据
        """
        metadata_list = [
            {
                "title": d.metadata["title"],
                "wiki_id": d.metadata["id"],
                "url": d.metadata["url"],
                "content_length": d.metadata["content_length"]
            }
            for d in self.documents
        ]
        try:
            with open(export_path, "w", encoding="utf-8") as f:
                json.dump(metadata_list, f, ensure_ascii=False, indent=2)
        except IOError as e:
            logger.error(f"导出元数据失败: {e}")
            raise
            
        logger.info(f"元数据导出完成，路径：{export_path}")


# if __name__ == "__main__":
#     dp = DataPreparationModule(data_path="data/wiki_data.json")
#     dp.load_documents()
#     dp.chunk_documents()
#     print(dp.get_statistics())
#     docs = dp.filter_documents("language")
#     print(f"搜索到{len(docs)}个文档")

#     dp.export_metadata()
