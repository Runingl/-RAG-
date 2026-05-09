from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class RAGConfig:
    """RAG系统配置参数"""

    #路径配置
    data_path: str = "data/wiki_data.json"
    index_save_path: str = "./vector_index"

    #模型配置
    
    embedding_model: str = "text-embedding-v4"
    llm_model: str = "qwen-flash"
    
    #检索配置
    top_k: int = 3

    #生成配置
    temperature: float = 0.1
    max_tokens: int = 2048

    def _post_init__(self):
        """
        后置初始化，检查配置参数是否有效
        """
        pass

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "RAGConfig":
        """从字典创建配置对象"""
        return cls(**config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """将配置对象转换为字典"""
        return {
            "data_path": self.data_path,
            "index_save_path": self.index_save_path,
            "embedding_model": self.embedding_model,
            "llm_model": self.llm_model,
            "top_k": self.top_k,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
    
#默认配置实例
DEFAULT_CONFIG = RAGConfig()
