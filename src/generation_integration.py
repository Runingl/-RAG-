import os
import logging
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)

class GenerationIntegrationModule:
    """
    生成集成模块
    """
    def __init__(self, model_name: str = "qwen-plus", temperature: float = 0.1, max_tokens: int = 2048):
        """
        初始化生成集成模块

        Args:
            model_name (str): 模型名称
            temperature (float): 温度参数
            max_tokens (int): 最大令牌数
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.llm = None
        self.setup_llm()

    def setup_llm(self):
        """初始化大模型"""
        logger.info(f"开始初始化大模型，模型名称：{self.model_name}")

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.error("未配置OpenAI API密钥")
            raise ValueError("OPENAI_API_KEY环境变量未设置")
        
        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            max_completion_tokens=self.max_tokens,
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL")
        )

        logger.info("大模型初始化完成")

    def generate_basic_answer(self, query: str, context_docs: List[Document]):
        """
        生成基础回答

        Args:
            query (str): 查询问题
            context_docs (List[Document]): 相关百科资料

        Returns:
            str: 基础回答
        """
        context = self._build_context(context_docs)

        prompt = ChatPromptTemplate.from_template("""
你是一位专业的百科知识助手。请严格依据提供的维基百科资料回答用户问题。

用户问题: {question}

相关百科资料:
{context}

要求：
1. 只基于给出的资料作答，不编造信息
2. 回答条理清晰、通俗易懂
3. 若无相关内容，如实说明暂无相关百科信息

回答:""")

        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        for chunk in chain.stream(query):
            yield chunk

    def generate_step_by_step_answer(self, query: str, context_docs: List[Document]):
        """
        生成结构化百科详细讲解回答

        Args:
            query: 用户查询
            context_docs: 上下文维基百科文档列表

        Returns:
            结构化分模块百科讲解
        """
        context = self._build_context(context_docs)

        prompt = ChatPromptTemplate.from_template("""
你是专业的百科知识讲解助手，请根据维基百科资料，为用户做结构化、条理清晰的详细讲解。

用户问题: {question}

相关百科资料:
{context}

请根据内容灵活组织结构，优先参考以下模块：

## 📌 概念简介
[简明定义、核心含义、基本概述]

## 📖 主要背景
[起源、发展历史、由来背景]

## 🔎 核心特征 / 组成分类
[特点、分类、构成、关键要素]

## 🌐 相关影响与应用
[作用、价值、应用领域、相关关联内容]

注意：
- 没有对应内容的模块可以直接省略，不要编造
- 语言通俗易懂，逻辑清晰，条理分明
- 严格仅基于提供的百科资料，不扩充外部未知信息

回答:""")

        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        response = chain.invoke({"question": query})
        return response

    def query_rewrite(self, query: str) -> str:
        """
        重写查询问题

        Args:
            query (str): 查询问题
            context_docs (List[Document]): 上下文文档列表

        Returns:
            str: 重写后的查询问题
        """
        prompt = ChatPromptTemplate.from_template("""你是智能查询分析助手，请分析用户查询，判断是否需要重写，优化维基百科知识检索效果。

原始查询: {query}

分类规则：
1. 无需重写（直接保留原句）：
   - 明确具体概念：如"什么是印欧语系"、"人工智能的定义"
   - 明确询问背景/历史/特点：如"汉语的起源"、"太阳系有哪些行星"
   - 具体专业名词释义、常识询问

2. 需要重写（口语化、过于宽泛、表意模糊）：
   - 宽泛模糊：如"介绍一下历史"、"讲讲地理知识"
   - 口语随意：如"给我科普下这个"、"了解下相关知识"
   - 范围过大无指向：如"有名的语言有哪些"

重写原则：
- 保留用户原意
- 补充规范百科术语
- 聚焦具体概念、名词、知识点
- 简洁正式，适合知识库检索

示例：
- "科普下语言学" → "语言学基本概念与分支科普"
- "介绍一下历史" → "世界历史重要发展阶段概述"
- "什么是印欧语系" → "什么是印欧语系"（保留原句）
- "讲讲人工智能" → "人工智能定义、发展与应用概述"

请只输出最终优化后的查询，无需额外解释:""")

        chain = (
            {"query": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        response = chain.invoke(query).strip()

        # 记录重写结果
        if response != query:
            logger.info(f"查询已重写: '{query}' → '{response}'")
        else:
            logger.info(f"查询无需重写: '{query}'")

        return response
  
    def query_router(self, query: str) -> str:
        """
        查询路由

        Args:
            query (str): 查询问题

        Returns:
            str: 路由结果
        """
        prompt = ChatPromptTemplate.from_template("""
根据用户问题，将其分类为以下三种类型之一，只返回对应单词：

1. 'list' : 需要列表/推荐/列举类
   示例：推荐几种语系、列举常见编程语言、有哪些经典哲学流派

2. 'detail' : 需要详细概念讲解、背景、原理、历史
   示例：什么是相对论、汉语的发展历史、人工智能有哪些核心技术

3. 'general' : 普通简单常识问答、简单释义
   示例：地球是什么形状、一年有多少天

只允许返回：list、detail、general

用户问题: {query}
分类结果:""")
        
        chain = (
            {"query": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        result = chain.invoke({"query": query}).strip().lower()

        if result in ["list", "detail", "general"]:
            return result
        else:
            return "general"

    def generate_list_answer(self, query: str, context_docs: List[Document]) -> str:
        """
        生成列表回答

        Args:
            query (str): 查询问题
            context (str): 相关百科资料

        Returns:
            str: 列表回答
        """
        if not context_docs:
            return "没有相关文档"
        
        title_names = []
        for doc in context_docs:
            title = doc.metadata.get('title', '未知词条')
            if title not in title_names:
                title_names.append(title)

        if len(title_names) == 1:
            return f"为您找到相关词条：{title_names[0]}"
        elif len(title_names) <= 3:
            return f"为您找到相关词条：\n" + "\n".join([f"{i+1}. {name}" for i, name in enumerate(title_names)])
        else:
            return f"为您找到相关词条：\n" + "\n".join([f"{i+1}. {name}" for i, name in enumerate(title_names[:3])]) + f"\n\n还有其他 {len(title_names)-3} 条相关百科词条可供查阅。"

    def generate_step_by_step_answer_stream(self, query: str, context_docs: List[Document]):
        """
        生成分步回答流

        Args:
            query (str): 查询问题
            context_docs (List[Document]): 相关百科资料

        Returns:
            str: 分步回答流
        """
        context = self._build_context(context_docs)

        prompt = ChatPromptTemplate.from_template("""
你是专业的百科知识讲解助手，请根据维基百科资料，为用户做结构化、条理清晰的详细讲解。

用户问题: {question}

相关百科资料:
{context}

请根据内容灵活组织结构，优先参考以下模块：

## 📌 概念简介
## 📖 主要背景
## 🔎 核心特征 / 组成分类
## 🌐 相关影响与应用

没有对应内容的模块可省略，严格基于资料作答，不编造。

回答:""")

        chain = (
            {"question": RunnablePassthrough(), "context": lambda _: context}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        for chunk in chain.stream(query):
            yield chunk

    def _build_context(self, docs: List[Document], max_length: int = 2000) -> str:
        """
        构建上下文字符串
        """
        if not docs:
            return "暂无相关百科资料。"
        
        context_parts = []
        current_length = 0

        for i, doc in enumerate(docs, 1):
            metadata_info = f"【百科词条 {i} 】"
            if 'title' in doc.metadata:
                metadata_info += f"词条名称：{doc.metadata['title']}"
            if 'url' in doc.metadata:
                metadata_info += f" 来源链接：{doc.metadata['url']}"
            
            doc_text = f"{metadata_info}\n{doc.page_content}\n"

            if current_length + len(doc_text) > max_length:
                break

            context_parts.append(doc_text)
            current_length += len(doc_text)

        return "\n" + "*" * 50 + "\n".join(context_parts)
        
        
