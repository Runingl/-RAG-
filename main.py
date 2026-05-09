import os
import sys
import logging
from pathlib import Path
from typing import List, Generator, Union

sys.path.append(str(Path(__file__).parent))

from dotenv import load_dotenv
from config import DEFAULT_CONFIG, RAGConfig
from src import (
    DataPreparationModule,
    IndexConstructionModule,
    RetrievalOptimizationModule,
    GenerationIntegrationModule
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


class WikiBaikeRAGSystem:
    """
    维基百科RAG系统完整实现
    """
    def __init__(self, config: RAGConfig = None):
        """
        初始化RAG系统

        Args:
            config (RAGConfig): 配置参数
        """
        self.config = config or DEFAULT_CONFIG
        self.data_module: DataPreparationModule = None
        self.index_module: IndexConstructionModule = None
        self.retrieval_module: RetrievalOptimizationModule = None
        self.generation_module: GenerationIntegrationModule = None
        self.chunks: List = None

        if not Path(self.config.data_path).exists():
            logger.warning(f"数据路径不存在：{self.config.data_path}，可以后续构建知识库")
        
        if not os.getenv("OPENAI_API_KEY"):
            logger.warning("OPENAI_API_KEY环境变量未设置")

    def initialize_system(self):
        """初始化所有模块"""
        print("=" * 50)
        print("开始初始化维基百科RAG系统...")
        print("=" * 50)

        print("\n[1/4] 初始化数据准备模块...")
        self.data_module = DataPreparationModule(self.config.data_path)
        print("    ✓ 数据准备模块初始化完成")

        print("\n[2/4] 初始化向量索引模块...")
        self.index_module = IndexConstructionModule(
            model_name=self.config.embedding_model,
            index_save_path=self.config.index_save_path
        )
        print("    ✓ 向量索引模块初始化完成")

        print("\n[3/4] 初始化生成集成模块...")
        self.generation_module = GenerationIntegrationModule(
            model_name=self.config.llm_model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        )
        print("    ✓ 生成集成模块初始化完成")
        
        print("\n[4/4] 尝试加载已有向量索引...")
        vectorstore = self.index_module.load_index()
        
        if vectorstore and Path(self.config.data_path).exists():
            print("    ✓ 已成功加载向量索引")
            print("    ✓ 加载数据和构建检索优化模块...")
            self.data_module.load_documents()
            chunks = self.data_module.chunk_documents()
            self.chunks = chunks
            self.retrieval_module = RetrievalOptimizationModule(vectorstore, chunks)
            print("    ✓ 检索优化模块初始化完成")
        else:
            print("    提示：未找到已构建的索引或数据文件")
            print("          请调用 build_knowledge_base() 构建知识库")

        print("\n" + "=" * 50)
        print("系统初始化完成！")
        print("=" * 50)

    def build_knowledge_base(self, force_rebuild: bool = False):
        """
        完整构建知识库流程

        Args:
            force_rebuild (bool): 是否强制重新构建，即使索引已存在
        """
        print("=" * 50)
        print("开始构建维基百科知识库...")
        print("=" * 50)

        print("\n[步骤 1] 加载维基百科资料...")
        documents = self.data_module.load_documents()
        print(f"    ✓ 成功加载 {len(documents)} 个文档")

        print("\n[步骤 2] 文本分块处理...")
        chunks = self.data_module.chunk_documents()
        self.chunks = chunks
        print(f"    ✓ 成功生成 {len(chunks)} 个文本块")

        if not force_rebuild:
            existing_vectorstore = self.index_module.load_index()
            if existing_vectorstore:
                print("\n[步骤 3] 发现现有索引，尝试复用...")
                self.retrieval_module = RetrievalOptimizationModule(existing_vectorstore, chunks)
                print("    ✓ 索引复用成功")
                
                stats = self.data_module.get_statistics()
                print("\n知识库构建完成！数据统计：")
                print(f"  - 总文档数：{stats['total_documents']}")
                print(f"  - 总分块数：{stats['total_chunks']}")
                print(f"  - 平均分块大小：{stats['avg_chunk_size']:.2f}")
                return

        print("\n[步骤 3] 构建向量索引...")
        vectorstore = self.index_module.build_vector_index(chunks)
        print("    ✓ 向量索引构建完成")

        print("\n[步骤 4] 保存向量索引到磁盘...")
        self.index_module.save_index()
        print("    ✓ 向量索引保存成功")

        print("\n[步骤 5] 初始化检索优化模块...")
        self.retrieval_module = RetrievalOptimizationModule(vectorstore, chunks)
        print("    ✓ 检索优化模块初始化完成")

        stats = self.data_module.get_statistics()
        print("\n" + "=" * 50)
        print("知识库构建完成！数据统计：")
        print(f"  - 总文档数：{stats['total_documents']}")
        print(f"  - 总分块数：{stats['total_chunks']}")
        print(f"  - 平均分块大小：{stats['avg_chunk_size']:.2f}")
        print("=" * 50)

    def ask_question(
        self, 
        question: str, 
        stream: bool = False
    ) -> Union[str, Generator[str, None, None]]:
        """
        完整问答流程：查询重写 → 路由 → 检索 → 生成

        Args:
            question (str): 用户原始问题
            stream (bool): 是否返回流式生成器

        Returns:
            Union[str, Generator[str, None, None]]: 回答结果
        """
        if not all([self.retrieval_module, self.generation_module]):
            raise ValueError("系统未完全初始化，请先初始化并构建知识库")
        
        print(f"\n[用户问题] {question}")
        
        print("\n[查询重写] 优化用户查询...")
        rewritten_query = self.generation_module.query_rewrite(question)
        if rewritten_query != question:
            print(f"  重写后: {rewritten_query}")
        
        print("\n[查询路由] 判断回答类型...")
        route = self.generation_module.query_router(rewritten_query)
        print(f"  选择的类型: {route}")

        print("\n[语义检索] 混合检索获取相关文档...")
        retrieved_docs = self.retrieval_module.hybrid_search(
            rewritten_query, 
            top_k=self.config.top_k
        )
        print(f"  检索到 {len(retrieved_docs)} 个相关文档")
        
        for i, doc in enumerate(retrieved_docs):
            title = doc.metadata.get('title', '未知')
            print(f"    文档{i+1}: {title}")

        if route == "list":
            print("\n[生成] 列表类型回答...")
            result = self.generation_module.generate_list_answer(rewritten_query, retrieved_docs)
            return result
        elif route == "detail":
            print("\n[生成] 结构化详细回答（流式）...")
            return self.generation_module.generate_step_by_step_answer_stream(rewritten_query, retrieved_docs)
        else:
            print("\n[生成] 基础问答（流式）...")
            return self.generation_module.generate_basic_answer(rewritten_query, retrieved_docs)

    def interactive_mode(self):
        """交互式问答模式"""
        print("\n" + "=" * 50)
        print("进入交互式问答模式")
        print("输入 'exit' 或 'quit' 退出")
        print("=" * 50)
        
        while True:
            try:
                user_input = input("\n请输入问题 > ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ["exit", "quit", "q"]:
                    print("\n退出交互式模式")
                    break
                
                result = self.ask_question(user_input, stream=True)
                
                if hasattr(result, '__iter__') and not isinstance(result, str):
                    print("\n回答: ", end="", flush=True)
                    full_response = ""
                    for chunk in result:
                        print(chunk, end="", flush=True)
                        full_response += chunk
                    print()
                else:
                    print(f"\n回答: {result}")
                    
            except KeyboardInterrupt:
                print("\n\n检测到中断信号，退出...")
                break
            except Exception as e:
                logger.error(f"问答过程出错: {e}", exc_info=True)
                print(f"抱歉，处理您的问题时出错了：{e}")


def main():
    """主函数"""
    rag_system = WikiBaikeRAGSystem()
    rag_system.initialize_system()
    
    if not rag_system.retrieval_module:
        print("\n提示：尚未构建知识库，现在开始构建...")
        try:
            rag_system.build_knowledge_base()
        except Exception as e:
            logger.error(f"构建知识库失败: {e}")
            print(f"错误：{e}")
            return
    
    rag_system.interactive_mode()


if __name__ == "__main__":
    main()
